! Copyright (c) 2026, The Neko Authors
! All rights reserved.
!
! Redistribution and use in source and binary forms, with or without
! modification, are permitted provided that the following conditions
! are met:
!
!   * Redistributions of source code must retain the above copyright
!     notice, this list of conditions and the following disclaimer.
!
!   * Redistributions in binary form must reproduce the above
!     copyright notice, this list of conditions and the following
!     disclaimer in the documentation and/or other materials provided
!     with the distribution.
!
!   * Neither the name of the authors nor the names of its
!     contributors may be used to endorse or promote products derived
!     from this software without specific prior written permission.
!
! THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
! "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
! LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
! FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
! COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
! INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
! BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
! LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
! CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
! LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
! ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
! POSSIBILITY OF SUCH DAMAGE.
!
!> Coupled p-multigrid preconditioner of the solid tangent.
!! @details One V-cycle acts on the three displacement components
!! together. Every level applies the full tangent \f$ c_m \rho B + K_T(H) \f$
!! at its own polynomial order, linearised about the current displacement
!! interpolated to that level, and smooths with Chebyshev iterations
!! accelerated by the diagonal. The coarsest level has two solvers, chosen
!! by `coarse_grid.type`.
!!
!! `modes`: the lowest modes of the tangent are removed exactly by a
!! Galerkin projection on a small set of vectors, and Chebyshev iterations
!! treat the rest. The vectors follow the lowest eigenvectors of the pencil
!! (tangent, mass) of the coarsest level by block preconditioned steepest
!! descent with a Rayleigh-Ritz step, one sweep per Newton solve.
!!
!! `amg`: Chebyshev iterations before and after the correction of an
!! aggregation multigrid whose unknowns are the rigid body modes of the
!! aggregates, see solid_amg.
!!
!! All field operations go through field_math and the solid operators, so
!! the same code runs on the CPU and on a device. The small dense problems
!! of the coarsest level are solved on the host with LAPACK.
module solid_pmg
  use num_types, only : rp, dp
  use json_module, only : json_file
  use json_utils, only : json_get, json_get_or_default
  use mesh, only : mesh_t
  use space, only : space_t, GLL
  use dofmap, only : dofmap_t
  use gather_scatter, only : gs_t, GS_OP_ADD
  use coefs, only : coef_t
  use field, only : field_t
  use zero_dirichlet, only : zero_dirichlet_t
  use bc_list, only : bc_list_t
  use vector_bc_projector, only : segregated_vector_bc_projector_t
  use interpolation, only : interpolator_t
  use math, only : vlsc3, glmin, glmax, pi
  use comm, only : NEKO_COMM, MPI_REAL_PRECISION
  use mpi_f08, only : MPI_Allreduce, MPI_IN_PLACE, MPI_SUM, &
       MPI_DOUBLE_PRECISION
  use field_math, only : field_rzero, field_copy, field_cmult, field_add2, &
       field_sub2, field_add2s2, field_col3, field_addcol3s2, field_invcol1
  use utils, only : neko_error
  use logger, only : neko_log, LOG_SIZE
  use neko_config, only : NEKO_BCKND_DEVICE
  use device, only : device_map, device_unmap, device_alloc, device_free, &
       device_memcpy, HOST_TO_DEVICE
  use device_math, only : device_rzero, device_vlsc3, device_glsc3_many, &
       device_add2s2_many
  use, intrinsic :: iso_c_binding, only : c_ptr, c_null_ptr, c_associated, &
       c_loc, c_sizeof, c_size_t
  use solid_material, only : solid_material_t
  use solid_operators, only : solid_internal_force, solid_cheby_start, &
       solid_cheby_step
  use solid_operators_device, only : device_solid_internal_force, &
       device_solid_cheby_start, device_solid_cheby_step
  use ax_solid, only : ax_solid_t
  use solid_amg, only : solid_amg_t
  implicit none
  private

  !> One level of the hierarchy. Level 0 borrows the space, the
  !! coefficients, the boundary projector and the tangent of the solid,
  !! the coarser levels own theirs.
  type :: solid_pmg_lvl_t
     integer :: n = 0
     type(space_t), pointer :: Xh => null()
     type(dofmap_t), pointer :: dm => null()
     type(gs_t), pointer :: gs => null()
     type(coef_t), pointer :: coef => null()
     type(segregated_vector_bc_projector_t), pointer :: bc_projector => null()
     type(ax_solid_t), pointer :: tangent => null()
     type(zero_dirichlet_t) :: bc_fixed(3)
     type(bc_list_t) :: bclst(3)
     !> Displacement gradient of the linearisation state on this level.
     real(kind=rp), pointer :: H(:, :, :, :, :, :) => null()
     real(kind=rp), pointer :: H_flat(:) => null()
     type(c_ptr) :: H_d = c_null_ptr
     !> Displacement interpolated to this level.
     type(field_t) :: u(3)
     !> Correction, running residual, operator work field, Chebyshev
     !! direction and a second work field.
     type(field_t) :: z(3), r(3), w(3), d(3), t(3)
     !> Diagonal of the linear elastic stiffness, diagonal of the viscous
     !! term per unit coefficient (with a viscosity only), inverse diagonal
     !! of the tangent, assembled mass matrix and local mass matrix.
     type(field_t) :: kdiag(3), vdiag(3), dinv(3), bass, bloc
     !> Inverse multiplicity, the weight that counts every node once.
     type(field_t) :: mult
     !> Vector of the power iteration.
     type(field_t) :: ev(3)
     logical :: ev_set = .false.
     !> Centre and half width of the Chebyshev interval.
     real(kind=rp) :: tha = 0.0_rp
     real(kind=rp) :: dlt = 0.0_rp
  end type solid_pmg_lvl_t

  !> A set of vector fields on the coarsest level.
  type :: solid_pmg_vecset_t
     !> First index is the displacement component, second the vector.
     type(field_t), allocatable :: f(:, :)
     !> Device: the device pointers of the fields, (vector, component), and
     !! the same lists on the device, one per component. They let one
     !! kernel treat all vectors of the set.
     type(c_ptr), allocatable :: f_d(:, :)
     type(c_ptr) :: f_d_d(3) = c_null_ptr
   contains
     procedure, pass(this) :: init => solid_pmg_vecset_init
     procedure, pass(this) :: free => solid_pmg_vecset_free
  end type solid_pmg_vecset_t

  !> Coupled p-multigrid preconditioner of the solid tangent.
  type, public :: solid_pmg_t
     integer :: nlvls = 0
     type(solid_pmg_lvl_t), allocatable :: lvl(:)
     !> intrp(l) maps between level l - 1 and level l, intrp_u(l) from
     !! level 0 to the nodes of level l.
     type(interpolator_t), allocatable :: intrp(:), intrp_u(:)
     type(mesh_t), pointer :: msh => null()
     type(solid_material_t), pointer :: mat => null()
     !> Chebyshev iterations of the smoother before and after the coarse
     !! correction, and of the coarsest level.
     integer :: smoother_its = 2
     integer :: coarse_its = 8
     !> Ratio of the upper to the lower end of the Chebyshev interval.
     real(kind=rp) :: smoother_ratio = 10.0_rp
     real(kind=rp) :: coarse_ratio = 30.0_rp
     !> Power iterations for the largest eigenvalue: from scratch and
     !! restarted from the last vector.
     integer :: power_its = 100
     integer :: power_its_refresh = 10
     !> Number of deflated vectors of the coarsest level, tracking sweeps
     !! when they are first built and per Newton solve.
     integer :: n_modes = 24
     integer :: initial_sweeps = 20
     integer :: tracking_sweeps = 1
     logical :: coarse_set = .false.
     !> Solver of the coarsest level: 'modes' or 'amg'.
     character(len=:), allocatable :: coarse_type
     !> Aggregation multigrid with rigid body modes below the coarsest
     !! level, and the number of its corrections per cycle.
     type(solid_amg_t) :: amg
     integer :: amg_cycles = 2
     !> Deflated vectors Z and tangent times Z, first index is the
     !! displacement component, second the vector. W, AW and the two
     !! scratch sets belong to the tracking sweep.
     type(solid_pmg_vecset_t) :: zm, azm
     type(solid_pmg_vecset_t) :: wm, awm
     type(solid_pmg_vecset_t) :: zt
     !> Cholesky factor of Z^T A Z.
     real(kind=dp), allocatable :: E(:, :)
     !> Device: coefficients of a projection.
     type(c_ptr) :: y_d = c_null_ptr
   contains
     procedure, pass(this) :: init => solid_pmg_init
     procedure, pass(this) :: free => solid_pmg_free
     procedure, pass(this) :: set_mass => solid_pmg_set_mass
     procedure, pass(this) :: update => solid_pmg_update
     procedure, pass(this) :: solve => solid_pmg_solve
     procedure, pass(this), private :: apply => solid_pmg_apply
     procedure, pass(this), private :: dot => solid_pmg_dot
     procedure, pass(this), private :: cheby => solid_pmg_cheby
     procedure, pass(this), private :: power => solid_pmg_power
     procedure, pass(this), private :: coarse_solve => solid_pmg_coarse_solve
     procedure, pass(this), private :: modes_init => solid_pmg_modes_init
     procedure, pass(this), private :: modes_apply => solid_pmg_modes_apply
     procedure, pass(this), private :: modes_sweep => solid_pmg_modes_sweep
     procedure, pass(this), private :: modes_factor => solid_pmg_modes_factor
     procedure, pass(this), private :: modes_combine => solid_pmg_modes_combine
     procedure, pass(this), private :: modes_project => solid_pmg_modes_project
     procedure, pass(this), private :: set_dot => solid_pmg_set_dot
     procedure, pass(this), private :: set_axpy => solid_pmg_set_axpy
  end type solid_pmg_t

  interface
     subroutine dsyev(jobz, uplo, n, a, lda, w, work, lwork, info)
       import dp
       character :: jobz, uplo
       integer :: n, lda, lwork, info
       real(kind=dp) :: a(lda, *), w(*), work(*)
     end subroutine dsyev
     subroutine dpotrf(uplo, n, a, lda, info)
       import dp
       character :: uplo
       integer :: n, lda, info
       real(kind=dp) :: a(lda, *)
     end subroutine dpotrf
     subroutine dpotrs(uplo, n, nrhs, a, lda, b, ldb, info)
       import dp
       character :: uplo
       integer :: n, nrhs, lda, ldb, info
       real(kind=dp) :: a(lda, *), b(ldb, *)
     end subroutine dpotrs
  end interface

contains

  !> Build the hierarchy.
  !! @param params The `solver.preconditioner` block of the solid.
  !! @param msh, Xh, dm, gs, coef The discretisation of the solid.
  !! @param bc_fixed The fixed-displacement condition of each component.
  !! @param bc_projector The boundary projector of the solid.
  !! @param tangent The tangent operator of the solid.
  !! @param mat The material.
  subroutine solid_pmg_init(this, params, msh, Xh, dm, gs, coef, bc_fixed, &
       bc_projector, tangent, mat)
    class(solid_pmg_t), intent(inout), target :: this
    type(json_file), intent(inout) :: params
    type(mesh_t), intent(inout), target :: msh
    type(space_t), intent(inout), target :: Xh
    type(dofmap_t), intent(inout), target :: dm
    type(gs_t), intent(inout), target :: gs
    type(coef_t), intent(inout), target :: coef
    type(zero_dirichlet_t), intent(inout) :: bc_fixed(3)
    type(segregated_vector_bc_projector_t), intent(inout), target :: &
         bc_projector
    type(ax_solid_t), intent(inout), target :: tangent
    type(solid_material_t), intent(inout), target :: mat
    integer, allocatable :: sched(:)
    integer :: l, c, lx, amg_its, amg_aggregates
    real(kind=rp) :: dummy, amg_ratio
    character(len=LOG_SIZE) :: log_buf

    call this%free()

    call json_get(params, 'pcoarsening_schedule', sched)
    call json_get_or_default(params, 'smoother_iterations', &
         this%smoother_its, 2)
    call json_get_or_default(params, 'smoother_eigenvalue_ratio', &
         this%smoother_ratio, 10.0_rp)
    call json_get(params, 'coarse_grid.type', this%coarse_type)
    select case (this%coarse_type)
    case ('modes')
       call json_get_or_default(params, 'coarse_grid.iterations', &
            this%coarse_its, 8)
       call json_get_or_default(params, 'coarse_grid.eigenvalue_ratio', &
            this%coarse_ratio, 30.0_rp)
       call json_get_or_default(params, 'coarse_grid.modes', this%n_modes, 24)
       call json_get_or_default(params, 'coarse_grid.initial_sweeps', &
            this%initial_sweeps, 20)
       call json_get_or_default(params, 'coarse_grid.tracking_sweeps', &
            this%tracking_sweeps, 1)
    case ('amg')
       ! The coarsest level is a smoother here, with the interval of one
       call json_get_or_default(params, 'coarse_grid.iterations', &
            this%coarse_its, 2)
       call json_get_or_default(params, 'coarse_grid.eigenvalue_ratio', &
            this%coarse_ratio, 10.0_rp)
       call json_get_or_default(params, 'coarse_grid.amg.aggregates', &
            amg_aggregates, 64)
       call json_get_or_default(params, &
            'coarse_grid.amg.smoother_iterations', amg_its, 2)
       call json_get_or_default(params, &
            'coarse_grid.amg.eigenvalue_ratio', amg_ratio, 10.0_rp)
       call json_get_or_default(params, 'coarse_grid.amg.cycles', &
            this%amg_cycles, 2)
    case default
       call neko_error('solid_pmg: coarse_grid.type must be modes or amg')
    end select

    if (size(sched) .lt. 1) then
       call neko_error('solid_pmg: pcoarsening_schedule is empty')
    end if
    lx = Xh%lx
    do l = 1, size(sched)
       if (sched(l) + 1 .ge. lx .or. sched(l) .lt. 1) then
          call neko_error('solid_pmg: pcoarsening_schedule must decrease ' // &
               'from below the polynomial order of the solid')
       end if
       lx = sched(l) + 1
    end do
    if (this%smoother_its .lt. 1 .or. this%coarse_its .lt. 1) then
       call neko_error('solid_pmg: smoother and coarse iterations must ' // &
            'be at least 1')
    end if
    if (this%coarse_type .eq. 'modes' .and. this%n_modes .lt. 1) then
       call neko_error('solid_pmg: coarse_grid.modes must be at least 1')
    end if

    this%msh => msh
    this%mat => mat
    this%nlvls = size(sched) + 1
    allocate(this%lvl(0:this%nlvls - 1))

    this%lvl(0)%Xh => Xh
    this%lvl(0)%dm => dm
    this%lvl(0)%gs => gs
    this%lvl(0)%coef => coef
    this%lvl(0)%bc_projector => bc_projector
    this%lvl(0)%tangent => tangent

    do l = 1, this%nlvls - 1
       associate (lv => this%lvl(l))
         allocate(lv%Xh, lv%dm, lv%gs, lv%coef, lv%bc_projector, lv%tangent)
         call lv%Xh%init(GLL, sched(l) + 1, sched(l) + 1, sched(l) + 1)
         call lv%dm%init(msh, lv%Xh)
         call lv%gs%init(lv%dm)
         call lv%coef%init(lv%gs)

         do c = 1, 3
            call lv%bc_fixed(c)%init_from_components(lv%coef)
            call lv%bc_fixed(c)%mark_facets(bc_fixed(c)%marked_facet)
            call lv%bc_fixed(c)%finalize()
            call lv%bclst(c)%init()
            call lv%bclst(c)%append(lv%bc_fixed(c))
         end do
         call lv%bc_projector%init(lv%coef)
         call lv%bc_projector%mark_bc_list_component(lv%bclst(1), 'x')
         call lv%bc_projector%mark_bc_list_component(lv%bclst(2), 'y')
         call lv%bc_projector%mark_bc_list_component(lv%bclst(3), 'z')
         call lv%bc_projector%finalize(.true.)

         allocate(lv%H_flat(9 * lv%dm%size()))
         lv%H_flat = 0.0_rp
         lv%H(1:3, 1:3, 1:lv%Xh%lx, 1:lv%Xh%lx, 1:lv%Xh%lx, 1:msh%nelv) => &
              lv%H_flat
         if (NEKO_BCKND_DEVICE .eq. 1) then
            call device_map(lv%H_flat, lv%H_d, 9 * lv%dm%size())
            call device_rzero(lv%H_d, 9 * lv%dm%size())
         end if
         lv%tangent%H => lv%H
         lv%tangent%H_d = lv%H_d
         lv%tangent%mat => mat
       end associate
    end do

    do l = 0, this%nlvls - 1
       associate (lv => this%lvl(l))
         lv%n = lv%dm%size()
         do c = 1, 3
            call lv%u(c)%init(lv%dm, 'solid_pmg_u')
            call lv%z(c)%init(lv%dm, 'solid_pmg_z')
            call lv%r(c)%init(lv%dm, 'solid_pmg_r')
            call lv%w(c)%init(lv%dm, 'solid_pmg_w')
            call lv%d(c)%init(lv%dm, 'solid_pmg_d')
            call lv%t(c)%init(lv%dm, 'solid_pmg_t')
            call lv%kdiag(c)%init(lv%dm, 'solid_pmg_kdiag')
            call lv%dinv(c)%init(lv%dm, 'solid_pmg_dinv')
            call lv%ev(c)%init(lv%dm, 'solid_pmg_ev')
         end do
         call lv%bass%init(lv%dm, 'solid_pmg_bass')
         call lv%bloc%init(lv%dm, 'solid_pmg_bloc')
         call lv%mult%init(lv%dm, 'solid_pmg_mult')
         lv%mult%x = lv%coef%mult
         call lv%mult%copy_from(HOST_TO_DEVICE, .false.)

         lv%bloc%x = lv%coef%B
         lv%bass%x = lv%coef%B
         call lv%bloc%copy_from(HOST_TO_DEVICE, .false.)
         call lv%bass%copy_from(HOST_TO_DEVICE, .true.)
         call lv%gs%op(lv%bass, GS_OP_ADD)

         call stiffness_diagonal(lv%kdiag, lv%coef, mat%lambda, mat%mu)
         do c = 1, 3
            call lv%kdiag(c)%copy_from(HOST_TO_DEVICE, c .eq. 3)
            call lv%gs%op(lv%kdiag(c), GS_OP_ADD)
         end do
         ! Diagonal of the viscous term per unit coefficient
         if (mat%visc .gt. 0.0_rp) then
            do c = 1, 3
               call lv%vdiag(c)%init(lv%dm, 'solid_pmg_vdiag')
            end do
            call stiffness_diagonal(lv%vdiag, lv%coef, 0.0_rp, 1.0_rp)
            do c = 1, 3
               call lv%vdiag(c)%copy_from(HOST_TO_DEVICE, c .eq. 3)
               call lv%gs%op(lv%vdiag(c), GS_OP_ADD)
            end do
         end if
       end associate
    end do

    allocate(this%intrp(this%nlvls - 1), this%intrp_u(this%nlvls - 1))
    do l = 1, this%nlvls - 1
       call this%intrp(l)%init(this%lvl(l - 1)%Xh, this%lvl(l)%Xh)
       call this%intrp_u(l)%init(this%lvl(l)%Xh, this%lvl(0)%Xh)
    end do

    ! Mode set of the coarsest level
    if (this%coarse_type .eq. 'modes') then
       associate (lv => this%lvl(this%nlvls - 1), k => this%n_modes)
         call this%zm%init(lv%dm, k)
         call this%azm%init(lv%dm, k)
         call this%wm%init(lv%dm, k)
         call this%awm%init(lv%dm, k)
         call this%zt%init(lv%dm, k)
         allocate(this%E(k, k))
         if (NEKO_BCKND_DEVICE .eq. 1) then
            call device_alloc(this%y_d, int(c_sizeof(dummy) * k, c_size_t))
         end if
       end associate
    end if

    write(log_buf, '(A,I0,A,*(1X,I0))') 'Coupled pmg     : levels ', &
         this%nlvls, '   orders', Xh%lx - 1, sched
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,F6.1)') '  smoother      : Chebyshev its: ', &
         this%smoother_its, '   eig. ratio: ', this%smoother_ratio
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,F6.1)') '  coarse grid   : Chebyshev its: ', &
         this%coarse_its, '   eig. ratio: ', this%coarse_ratio
    call neko_log%message(log_buf)
    if (this%coarse_type .eq. 'modes') then
       write(log_buf, '(A,I0,A,I0,A,I0)') '  coarse modes  : ', &
            this%n_modes, '   initial sweeps: ', this%initial_sweeps, &
            '   tracking: ', this%tracking_sweeps
       call neko_log%message(log_buf)
    else
       associate (lv => this%lvl(this%nlvls - 1))
         call this%amg%init(msh, lv%Xh, lv%dm, lv%gs, lv%coef, &
              lv%bc_projector, lv%tangent, lv%mult, amg_its, amg_ratio, &
              this%amg_cycles, amg_aggregates)
       end associate
    end if
  end subroutine solid_pmg_init

  !> Diagonal of the linear elastic stiffness, element-local.
  !! @details For the basis function of node n and component a,
  !! \f$ \int \mu |\nabla \phi_n|^2 + (\lambda + \mu) (\partial_a \phi_n)^2 \f$
  !! with GLL quadrature. The gradient of a nodal basis function is non-zero
  !! only on the three grid lines through its node. Runs on the host, once.
  subroutine stiffness_diagonal(kdiag, coef, lambda, mu)
    type(field_t), intent(inout) :: kdiag(3)
    type(coef_t), intent(in) :: coef
    real(kind=rp), intent(in) :: lambda, mu
    real(kind=rp) :: g(3), s
    integer :: e, i, j, k, l, c, lx

    lx = coef%Xh%lx
    associate (D => coef%Xh%dx, w3 => coef%Xh%w3)
      do e = 1, coef%msh%nelv
         do k = 1, lx
            do j = 1, lx
               do i = 1, lx
                  do c = 1, 3
                     kdiag(c)%x(i, j, k, e) = 0.0_rp
                  end do
                  ! The node itself, where all three directions contribute
                  g(1) = D(i, i) * coef%drdx(i, j, k, e) + &
                       D(j, j) * coef%dsdx(i, j, k, e) + &
                       D(k, k) * coef%dtdx(i, j, k, e)
                  g(2) = D(i, i) * coef%drdy(i, j, k, e) + &
                       D(j, j) * coef%dsdy(i, j, k, e) + &
                       D(k, k) * coef%dtdy(i, j, k, e)
                  g(3) = D(i, i) * coef%drdz(i, j, k, e) + &
                       D(j, j) * coef%dsdz(i, j, k, e) + &
                       D(k, k) * coef%dtdz(i, j, k, e)
                  s = w3(i, j, k) * coef%jacinv(i, j, k, e)
                  call add_point(i, j, k)
                  do l = 1, lx
                     if (l .ne. i) then
                        g(1) = D(l, i) * coef%drdx(l, j, k, e)
                        g(2) = D(l, i) * coef%drdy(l, j, k, e)
                        g(3) = D(l, i) * coef%drdz(l, j, k, e)
                        s = w3(l, j, k) * coef%jacinv(l, j, k, e)
                        call add_point(i, j, k)
                     end if
                     if (l .ne. j) then
                        g(1) = D(l, j) * coef%dsdx(i, l, k, e)
                        g(2) = D(l, j) * coef%dsdy(i, l, k, e)
                        g(3) = D(l, j) * coef%dsdz(i, l, k, e)
                        s = w3(i, l, k) * coef%jacinv(i, l, k, e)
                        call add_point(i, j, k)
                     end if
                     if (l .ne. k) then
                        g(1) = D(l, k) * coef%dtdx(i, j, l, e)
                        g(2) = D(l, k) * coef%dtdy(i, j, l, e)
                        g(3) = D(l, k) * coef%dtdz(i, j, l, e)
                        s = w3(i, j, l) * coef%jacinv(i, j, l, e)
                        call add_point(i, j, k)
                     end if
                  end do
               end do
            end do
         end do
      end do
    end associate

  contains

    !> Add the contribution of one quadrature point with gradient g and
    !! weight s to the diagonal of node (i, j, k).
    subroutine add_point(i, j, k)
      integer, intent(in) :: i, j, k
      real(kind=rp) :: g2
      integer :: c

      g2 = g(1)**2 + g(2)**2 + g(3)**2
      do c = 1, 3
         kdiag(c)%x(i, j, k, e) = kdiag(c)%x(i, j, k, e) + &
              s * (mu * g2 + (lambda + mu) * g(c)**2)
      end do
    end subroutine add_point
  end subroutine stiffness_diagonal

  !> Set the coefficients of the mass term and of the viscous term of the
  !! tangent.
  !! @param c0 Coefficient of the mass term.
  !! @param visc_coef Coefficient of the viscous term.
  subroutine solid_pmg_set_mass(this, c0, visc_coef)
    class(solid_pmg_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: c0, visc_coef
    integer :: l, c

    do l = 0, this%nlvls - 1
       associate (lv => this%lvl(l))
         if (l .gt. 0) then
            lv%tangent%mass_coef = c0
            lv%tangent%visc_coef = visc_coef
         end if
         do c = 1, 3
            call field_copy(lv%dinv(c), lv%kdiag(c), lv%n)
            if (this%mat%visc .gt. 0.0_rp) then
               call field_add2s2(lv%dinv(c), lv%vdiag(c), visc_coef, lv%n)
            end if
            call field_add2s2(lv%dinv(c), lv%bass, c0 * this%mat%rho, lv%n)
            call field_invcol1(lv%dinv(c), lv%n)
         end do
       end associate
    end do
  end subroutine solid_pmg_set_mass

  !> Bring the preconditioner in line with a new linearisation state: the
  !! displacement gradient of the coarse levels and the solver of the
  !! coarsest level. With `track` the largest eigenvalues are estimated
  !! again and the mode set takes its tracking sweeps.
  !! @param dx, dy, dz The displacement of the linearisation state.
  !! @param track Start of a Newton solve.
  subroutine solid_pmg_update(this, dx, dy, dz, track)
    class(solid_pmg_t), intent(inout), target :: this
    type(field_t), intent(inout) :: dx, dy, dz
    logical, intent(in) :: track
    integer :: l, s

    do l = 1, this%nlvls - 1
       associate (lv => this%lvl(l))
         call this%intrp_u(l)%map(lv%u(1)%x, dx%x, this%msh%nelv, lv%Xh)
         call this%intrp_u(l)%map(lv%u(2)%x, dy%x, this%msh%nelv, lv%Xh)
         call this%intrp_u(l)%map(lv%u(3)%x, dz%x, this%msh%nelv, lv%Xh)
         ! The internal force routine leaves the displacement gradient in
         ! H, the force itself is not used
         if (NEKO_BCKND_DEVICE .eq. 1) then
            call device_solid_internal_force(lv%w(1)%x_d, lv%w(2)%x_d, &
                 lv%w(3)%x_d, lv%H_d, lv%u(1)%x_d, lv%u(2)%x_d, &
                 lv%u(3)%x_d, this%mat, lv%coef)
         else
            call solid_internal_force(lv%w(1)%x, lv%w(2)%x, lv%w(3)%x, &
                 lv%H, lv%u(1)%x, lv%u(2)%x, lv%u(3)%x, this%mat, lv%coef)
         end if
       end associate
    end do

    if (track .or. .not. this%coarse_set) then
       do l = 0, this%nlvls - 1
          call this%power(l)
       end do
    end if

    if (this%coarse_type .eq. 'amg') then
       call this%amg%update(this%lvl(this%nlvls - 1)%u)
       this%coarse_set = .true.
       return
    end if

    if (.not. this%coarse_set) then
       call this%modes_init()
       call this%modes_apply()
       do s = 1, this%initial_sweeps
          call this%modes_sweep()
       end do
       this%coarse_set = .true.
    else
       call this%modes_apply()
       if (track) then
          do s = 1, this%tracking_sweeps
             call this%modes_sweep()
          end do
       end if
    end if
    call this%modes_factor()
  end subroutine solid_pmg_update

  !> Apply the preconditioner: one V-cycle.
  !! @param z The preconditioned residual.
  !! @param r The residual.
  subroutine solid_pmg_solve(this, z, r)
    class(solid_pmg_t), intent(inout), target :: this
    type(field_t), intent(inout) :: z(3)
    type(field_t), intent(in) :: r(3)
    integer :: l, c

    do c = 1, 3
       call field_copy(this%lvl(0)%r(c), r(c), this%lvl(0)%n)
    end do

    ! Down: smooth from a zero guess, the smoother leaves the residual in r
    do l = 0, this%nlvls - 2
       associate (lv => this%lvl(l), lc => this%lvl(l + 1))
         do c = 1, 3
            call field_rzero(lv%z(c), lv%n)
         end do
         call this%cheby(l, this%smoother_its, .true.)

         ! Restriction, the transpose of the interpolation
         do c = 1, 3
            call field_col3(lv%t(c), lv%r(c), lv%mult, lv%n)
            call this%intrp(l + 1)%map(lc%r(c)%x, lv%t(c)%x, &
                 this%msh%nelv, lc%Xh)
         end do
         call lc%gs%op(lc%r(1)%x, lc%r(2)%x, lc%r(3)%x, lc%n, GS_OP_ADD)
         call lc%bc_projector%apply(lc%r(1)%x, lc%r(2)%x, lc%r(3)%x, lc%n)
       end associate
    end do

    call this%coarse_solve()

    ! Up: add the interpolated correction, update the residual, smooth
    do l = this%nlvls - 2, 0, -1
       associate (lv => this%lvl(l), lc => this%lvl(l + 1))
         do c = 1, 3
            call this%intrp(l + 1)%map(lv%t(c)%x, lc%z(c)%x, &
                 this%msh%nelv, lv%Xh)
            call field_add2(lv%z(c), lv%t(c), lv%n)
         end do
         call this%apply(l, lv%w, lv%t)
         do c = 1, 3
            call field_sub2(lv%r(c), lv%w(c), lv%n)
         end do
         call this%cheby(l, this%smoother_its, .false.)
       end associate
    end do

    do c = 1, 3
       call field_copy(z(c), this%lvl(0)%z(c), this%lvl(0)%n)
    end do
  end subroutine solid_pmg_solve

  !> Assembled tangent of a level applied to a vector field, with the
  !! fixed-displacement conditions.
  subroutine solid_pmg_apply(this, l, au, u)
    class(solid_pmg_t), intent(inout), target :: this
    integer, intent(in) :: l
    type(field_t), intent(inout) :: au(3)
    type(field_t), intent(inout) :: u(3)
    integer :: c

    associate (lv => this%lvl(l))
      call lv%tangent%compute_vector(au(1)%x, au(2)%x, au(3)%x, &
           u(1)%x, u(2)%x, u(3)%x, lv%coef, this%msh, lv%Xh)
      call lv%gs%op(au(1)%x, au(2)%x, au(3)%x, lv%n, GS_OP_ADD)
      call lv%bc_projector%apply(au(1)%x, au(2)%x, au(3)%x, lv%n)
    end associate
  end subroutine solid_pmg_apply

  !> Sum over the components and the local nodes of a * b * weight.
  function solid_pmg_dot(this, l, a, b, weight) result(res)
    class(solid_pmg_t), intent(inout), target :: this
    integer, intent(in) :: l
    type(field_t), intent(in) :: a(3), b(3)
    type(field_t), intent(in) :: weight
    real(kind=rp) :: res
    integer :: c

    ! Local sums of the three components, then one global sum
    res = 0.0_rp
    associate (lv => this%lvl(l))
      do c = 1, 3
         if (NEKO_BCKND_DEVICE .eq. 1) then
            res = res + device_vlsc3(a(c)%x_d, b(c)%x_d, weight%x_d, lv%n)
         else
            res = res + vlsc3(a(c)%x, b(c)%x, weight%x, lv%n)
         end if
      end do
    end associate
    call MPI_Allreduce(MPI_IN_PLACE, res, 1, MPI_REAL_PRECISION, MPI_SUM, &
         NEKO_COMM)
  end function solid_pmg_dot

  !> Chebyshev iterations on a level, accelerated by the diagonal.
  !! @details On entry z is the current iterate and r its residual. On
  !! exit z is the new iterate; r is its residual if `residual` is set,
  !! otherwise the last update of r is skipped and r is not valid.
  subroutine solid_pmg_cheby(this, l, its, residual)
    class(solid_pmg_t), intent(inout), target :: this
    integer, intent(in) :: l, its
    logical, intent(in) :: residual
    real(kind=rp) :: sig, rho, rho_new
    integer :: i, c

    associate (lv => this%lvl(l))
      sig = lv%tha / lv%dlt
      rho = 1.0_rp / sig
      ! d = D^-1 r / theta, z = z + d
      if (NEKO_BCKND_DEVICE .eq. 1) then
         call device_solid_cheby_start(lv%z(1)%x_d, lv%z(2)%x_d, &
              lv%z(3)%x_d, lv%d(1)%x_d, lv%d(2)%x_d, lv%d(3)%x_d, &
              lv%r(1)%x_d, lv%r(2)%x_d, lv%r(3)%x_d, lv%dinv(1)%x_d, &
              lv%dinv(2)%x_d, lv%dinv(3)%x_d, 1.0_rp / lv%tha, lv%n)
      else
         call solid_cheby_start(lv%z(1)%x, lv%z(2)%x, lv%z(3)%x, &
              lv%d(1)%x, lv%d(2)%x, lv%d(3)%x, lv%r(1)%x, lv%r(2)%x, &
              lv%r(3)%x, lv%dinv(1)%x, lv%dinv(2)%x, lv%dinv(3)%x, &
              1.0_rp / lv%tha, lv%n)
      end if
      do i = 1, its - 1
         call this%apply(l, lv%w, lv%d)
         ! r = r - w, d = a d + b D^-1 r, z = z + d
         rho_new = 1.0_rp / (2.0_rp * sig - rho)
         if (NEKO_BCKND_DEVICE .eq. 1) then
            call device_solid_cheby_step(lv%z(1)%x_d, lv%z(2)%x_d, &
                 lv%z(3)%x_d, lv%d(1)%x_d, lv%d(2)%x_d, lv%d(3)%x_d, &
                 lv%r(1)%x_d, lv%r(2)%x_d, lv%r(3)%x_d, lv%w(1)%x_d, &
                 lv%w(2)%x_d, lv%w(3)%x_d, lv%dinv(1)%x_d, lv%dinv(2)%x_d, &
                 lv%dinv(3)%x_d, rho_new * rho, 2.0_rp * rho_new / lv%dlt, &
                 lv%n)
         else
            call solid_cheby_step(lv%z(1)%x, lv%z(2)%x, lv%z(3)%x, &
                 lv%d(1)%x, lv%d(2)%x, lv%d(3)%x, lv%r(1)%x, lv%r(2)%x, &
                 lv%r(3)%x, lv%w(1)%x, lv%w(2)%x, lv%w(3)%x, lv%dinv(1)%x, &
                 lv%dinv(2)%x, lv%dinv(3)%x, rho_new * rho, &
                 2.0_rp * rho_new / lv%dlt, lv%n)
         end if
         rho = rho_new
      end do
      if (residual) then
         call this%apply(l, lv%w, lv%d)
         do c = 1, 3
            call field_sub2(lv%r(c), lv%w(c), lv%n)
         end do
      end if
    end associate
  end subroutine solid_pmg_cheby

  !> Power iteration for the largest eigenvalue of the diagonally scaled
  !! tangent of a level, which sets the Chebyshev interval. Restarts from
  !! the vector of the last call.
  subroutine solid_pmg_power(this, l)
    class(solid_pmg_t), intent(inout), target :: this
    integer, intent(in) :: l
    real(kind=rp) :: nrm, lam, ratio, rn
    integer :: i, c, its, m
    integer, allocatable :: fixed_seed(:), saved_seed(:)
    integer :: rnd_n
    character(len=LOG_SIZE) :: log_buf

    associate (lv => this%lvl(l))
      if (lv%ev_set) then
         its = this%power_its_refresh
      else
         its = this%power_its
         call random_seed(size = rnd_n)
         allocate(saved_seed(rnd_n), fixed_seed(rnd_n))
         fixed_seed = 3901
         call random_seed(get = saved_seed)
         call random_seed(put = fixed_seed)
         do c = 1, 3
            do m = 1, lv%n
               call random_number(rn)
               lv%ev(c)%x(m, 1, 1, 1) = rn + 10.0_rp
            end do
            call lv%ev(c)%copy_from(HOST_TO_DEVICE, c .eq. 3)
            call lv%gs%op(lv%ev(c), GS_OP_ADD)
         end do
         call random_seed(put = saved_seed)
         call lv%bc_projector%apply(lv%ev(1)%x, lv%ev(2)%x, lv%ev(3)%x, lv%n)
      end if

      do i = 1, its + 1
         call this%apply(l, lv%w, lv%ev)
         do c = 1, 3
            call field_col3(lv%t(c), lv%dinv(c), lv%w(c), lv%n)
         end do
         if (i .eq. its + 1) exit
         nrm = sqrt(this%dot(l, lv%t, lv%t, lv%mult))
         do c = 1, 3
            call field_copy(lv%ev(c), lv%t(c), lv%n)
            call field_cmult(lv%ev(c), 1.0_rp / nrm, lv%n)
         end do
      end do
      lam = this%dot(l, lv%ev, lv%t, lv%mult) / &
           this%dot(l, lv%ev, lv%ev, lv%mult)
      if (.not. lam .gt. 0.0_rp) then
         call neko_error('solid_pmg: eigenvalue estimate is not positive')
      end if

      ratio = this%smoother_ratio
      if (l .eq. this%nlvls - 1) ratio = this%coarse_ratio
      lv%tha = 0.5_rp * lam * (1.1_rp + 1.0_rp / ratio)
      lv%dlt = 0.5_rp * lam * (1.1_rp - 1.0_rp / ratio)

      if (.not. lv%ev_set) then
         write(log_buf, '(A,I0,A,ES12.5)') 'solid_pmg: level ', l, &
              ' largest eigenvalue ', lam
         call neko_log%message(log_buf)
      end if
      lv%ev_set = .true.
    end associate
  end subroutine solid_pmg_power

  !> Solve on the coarsest level. With the mode set: projection on the
  !! set, Chebyshev iterations, projection again. With the aggregation
  !! multigrid: Chebyshev iterations, its corrections, Chebyshev iterations.
  subroutine solid_pmg_coarse_solve(this)
    class(solid_pmg_t), intent(inout), target :: this
    integer :: c, l, i

    l = this%nlvls - 1
    associate (lv => this%lvl(l))
      do c = 1, 3
         call field_rzero(lv%z(c), lv%n)
      end do
      if (this%coarse_type .eq. 'modes') then
         call this%modes_project()
         call this%cheby(l, this%coarse_its, .true.)
         call this%modes_project()
      else
         call this%cheby(l, this%coarse_its, .true.)
         do i = 1, this%amg_cycles
            call this%amg%solve(lv%t, lv%r)
            do c = 1, 3
               call field_add2(lv%z(c), lv%t(c), lv%n)
            end do
            call this%apply(l, lv%w, lv%t)
            do c = 1, 3
               call field_sub2(lv%r(c), lv%w(c), lv%n)
            end do
         end do
         call this%cheby(l, this%coarse_its, .false.)
      end if
    end associate
  end subroutine solid_pmg_coarse_solve

  !> h(j) = sum over the components and the local nodes of
  !! v * set(j) * weight, for all vectors of a set.
  subroutine solid_pmg_set_dot(this, h, v, set, weight)
    class(solid_pmg_t), intent(inout), target :: this
    real(kind=dp), intent(out) :: h(this%n_modes)
    type(field_t), intent(in) :: v(3)
    type(solid_pmg_vecset_t), intent(in) :: set
    type(field_t), intent(in) :: weight
    real(kind=rp) :: hc(this%n_modes)
    integer :: j, c, n

    n = this%lvl(this%nlvls - 1)%n
    h = 0.0_dp
    do c = 1, 3
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_glsc3_many(hc, v(c)%x_d, set%f_d_d(c), weight%x_d, &
               this%n_modes, n)
          h = h + real(hc, dp)
       else
          do j = 1, this%n_modes
             h(j) = h(j) + real(vlsc3(v(c)%x, set%f(c, j)%x, weight%x, n), dp)
          end do
       end if
    end do
    ! On the host the sums above are local: one global sum for all modes
    if (NEKO_BCKND_DEVICE .ne. 1) then
       call MPI_Allreduce(MPI_IN_PLACE, h, this%n_modes, &
            MPI_DOUBLE_PRECISION, MPI_SUM, NEKO_COMM)
    end if
  end subroutine solid_pmg_set_dot

  !> y = y + sum_j a(j) set(j).
  subroutine solid_pmg_set_axpy(this, y, set, a)
    class(solid_pmg_t), intent(inout), target :: this
    type(field_t), intent(inout) :: y(3)
    type(solid_pmg_vecset_t), intent(inout) :: set
    real(kind=dp), intent(in) :: a(this%n_modes)
    real(kind=rp) :: ar(this%n_modes)
    integer :: j, c, n

    n = this%lvl(this%nlvls - 1)%n
    ar = real(a, rp)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(ar, this%y_d, this%n_modes, HOST_TO_DEVICE, &
            sync = .true.)
       do c = 1, 3
          call device_add2s2_many(y(c)%x_d, set%f_d_d(c), this%y_d, &
               this%n_modes, n)
       end do
    else
       do j = 1, this%n_modes
          do c = 1, 3
             call field_add2s2(y(c), set%f(c, j), ar(j), n)
          end do
       end do
    end if
  end subroutine solid_pmg_set_axpy

  !> Galerkin correction on the mode set: z = z + Z E^-1 Z^T r, with the
  !! residual r updated through A Z.
  subroutine solid_pmg_modes_project(this)
    class(solid_pmg_t), intent(inout), target :: this
    real(kind=dp) :: y(this%n_modes)
    integer :: info

    associate (lv => this%lvl(this%nlvls - 1), k => this%n_modes)
      call this%set_dot(y, lv%r, this%zm, lv%mult)
      call dpotrs('U', k, 1, this%E, k, y, k, info)
      if (info .ne. 0) call neko_error('solid_pmg: dpotrs failed')
      call this%set_axpy(lv%z, this%zm, y)
      y = -y
      call this%set_axpy(lv%r, this%azm, y)
    end associate
  end subroutine solid_pmg_modes_project

  !> Starting vectors of the mode set: one displacement component times a
  !! product of cosines of the coordinates, lowest physical wave numbers
  !! first, made orthonormal in the mass matrix.
  subroutine solid_pmg_modes_init(this)
    class(solid_pmg_t), intent(inout), target :: this
    real(kind=rp) :: x0(3), ext(3), wn, wn_best, wn_last
    real(kind=dp), allocatable :: G(:, :), Cm(:, :)
    integer :: j, c, l, a(3), b(3), nmax, q, i1, i2, i3, i, k2
    logical :: found

    l = this%nlvls - 1
    associate (lv => this%lvl(l), k => this%n_modes)
      x0(1) = glmin(lv%dm%x%x, lv%n)
      x0(2) = glmin(lv%dm%y%x, lv%n)
      x0(3) = glmin(lv%dm%z%x, lv%n)
      ext(1) = glmax(lv%dm%x%x, lv%n) - x0(1)
      ext(2) = glmax(lv%dm%y%x, lv%n) - x0(2)
      ext(3) = glmax(lv%dm%z%x, lv%n) - x0(3)

      nmax = k
      wn_last = -1.0_rp
      a = 0
      do q = 0, (k - 1) / 3
         ! Next wave vector in increasing order of physical wave number;
         ! ties are taken in the order of the loops
         found = .false.
         wn_best = huge(1.0_rp)
         do i3 = 0, nmax
            do i2 = 0, nmax
               do i1 = 0, nmax
                  wn = (i1 / ext(1))**2 + (i2 / ext(2))**2 + (i3 / ext(3))**2
                  if (wn .lt. wn_best .and. (wn .gt. wn_last .or. &
                       (wn .eq. wn_last .and. after(i1, i2, i3, a)))) then
                     wn_best = wn
                     b = [i1, i2, i3]
                     found = .true.
                  end if
               end do
            end do
         end do
         if (.not. found) call neko_error('solid_pmg: no wave vector left')
         a = b
         wn_last = wn_best
         do c = 1, 3
            j = 3 * q + c
            if (j .gt. k) exit
            do i = 1, 3
               call field_rzero(this%zm%f(i, j), lv%n)
            end do
            this%zm%f(c, j)%x = &
                 cos(pi * a(1) * (lv%dm%x%x - x0(1)) / ext(1)) * &
                 cos(pi * a(2) * (lv%dm%y%x - x0(2)) / ext(2)) * &
                 cos(pi * a(3) * (lv%dm%z%x - x0(3)) / ext(3))
            call this%zm%f(c, j)%copy_from(HOST_TO_DEVICE, .true.)
            call lv%bc_projector%apply(this%zm%f(1, j)%x, this%zm%f(2, j)%x, &
                 this%zm%f(3, j)%x, lv%n)
         end do
      end do

      ! Orthonormal in the mass matrix; fails if the vectors are dependent
      ! on this mesh
      allocate(G(k, k), Cm(k, k))
      do i = 1, k
         call this%set_dot(G(:, i), this%zm%f(:, i), this%zm, lv%bloc)
      end do
      call orthonormal_basis(G, k, Cm, k2)
      if (k2 .lt. k) then
         call neko_error('solid_pmg: the starting vectors of the mode ' // &
              'set are linearly dependent on the coarsest level, reduce ' // &
              'coarse_grid.modes')
      end if
      call this%modes_combine(this%zt, this%zm, Cm)
      do j = 1, k
         do c = 1, 3
            call field_copy(this%zm%f(c, j), this%zt%f(c, j), lv%n)
         end do
      end do
    end associate

  contains

    !> Order of the wave vectors with the same wave number.
    pure function after(i1, i2, i3, a) result(res)
      integer, intent(in) :: i1, i2, i3, a(3)
      logical :: res

      res = i3 .gt. a(3) .or. (i3 .eq. a(3) .and. (i2 .gt. a(2) .or. &
           (i2 .eq. a(2) .and. i1 .gt. a(1))))
    end function after
  end subroutine solid_pmg_modes_init

  !> AZ = A Z for the current tangent.
  subroutine solid_pmg_modes_apply(this)
    class(solid_pmg_t), intent(inout), target :: this
    integer :: j

    do j = 1, this%n_modes
       call this%apply(this%nlvls - 1, this%azm%f(:, j), this%zm%f(:, j))
    end do
  end subroutine solid_pmg_modes_apply

  !> Cholesky factor of E = Z^T A Z.
  subroutine solid_pmg_modes_factor(this)
    class(solid_pmg_t), intent(inout), target :: this
    integer :: i, info

    associate (lv => this%lvl(this%nlvls - 1), k => this%n_modes)
      do i = 1, k
         call this%set_dot(this%E(:, i), this%zm%f(:, i), this%azm, lv%mult)
      end do
      call dpotrf('U', k, this%E, k, info)
      if (info .ne. 0) then
         call neko_error('solid_pmg: the tangent is not positive definite ' // &
              'on the mode set')
      end if
    end associate
  end subroutine solid_pmg_modes_factor

  !> out_j = sum_i C(i, j) in_i + C(k + i, j) in2_i for all vectors j of
  !! the set `out`.
  subroutine solid_pmg_modes_combine(this, out, in, C, in2)
    class(solid_pmg_t), intent(inout), target :: this
    type(solid_pmg_vecset_t), intent(inout) :: out, in
    real(kind=dp), intent(in) :: C(:, :)
    type(solid_pmg_vecset_t), intent(inout), optional :: in2
    integer :: j, c_, n

    n = this%lvl(this%nlvls - 1)%n
    associate (k => this%n_modes)
      do j = 1, k
         do c_ = 1, 3
            call field_rzero(out%f(c_, j), n)
         end do
         call this%set_axpy(out%f(:, j), in, C(1:k, j))
         if (present(in2)) then
            call this%set_axpy(out%f(:, j), in2, C(k + 1:2 * k, j))
         end if
      end do
    end associate
  end subroutine solid_pmg_modes_combine

  !> One sweep of block preconditioned steepest descent on the pencil
  !! (tangent, mass) of the coarsest level: Rayleigh-Ritz on the span of
  !! the vectors Z and their preconditioned residuals W.
  !! @details Needs AZ on entry and leaves Z orthonormal in the mass
  !! matrix, with AZ consistent.
  subroutine solid_pmg_modes_sweep(this)
    class(solid_pmg_t), intent(inout), target :: this
    real(kind=dp), allocatable :: GA(:, :), GM(:, :), T(:, :), C(:, :)
    real(kind=dp), allocatable :: R(:, :), theta(:), work(:)
    real(kind=dp) :: h(this%n_modes)
    real(kind=rp) :: th, nrm
    integer :: j, c_, l, k2, q, info, lwork

    l = this%nlvls - 1
    associate (lv => this%lvl(l), k => this%n_modes)
      k2 = 2 * k
      allocate(GA(k2, k2), GM(k2, k2), T(k2, k2), C(k2, k), theta(k2))

      do j = 1, k
         ! Residual of the eigenvalue problem, preconditioned by the
         ! Chebyshev iterations of this level
         th = this%dot(l, this%zm%f(:, j), this%azm%f(:, j), lv%mult) / &
              this%dot(l, this%zm%f(:, j), this%zm%f(:, j), lv%bloc)
         do c_ = 1, 3
            call field_copy(lv%r(c_), this%azm%f(c_, j), lv%n)
            call field_addcol3s2(lv%r(c_), lv%bass, this%zm%f(c_, j), -th, lv%n)
            call field_rzero(lv%z(c_), lv%n)
         end do
         call lv%bc_projector%apply(lv%r(1)%x, lv%r(2)%x, lv%r(3)%x, lv%n)
         call this%cheby(l, this%coarse_its, .false.)

         ! Orthogonal to Z in the mass matrix, unit length
         do c_ = 1, 3
            call field_copy(this%wm%f(c_, j), lv%z(c_), lv%n)
         end do
         call this%set_dot(h, this%wm%f(:, j), this%zm, lv%bloc)
         h = -h
         call this%set_axpy(this%wm%f(:, j), this%zm, h)
         nrm = sqrt(this%dot(l, this%wm%f(:, j), this%wm%f(:, j), lv%bloc))
         if (nrm .gt. 0.0_rp) then
            do c_ = 1, 3
               call field_cmult(this%wm%f(c_, j), 1.0_rp / nrm, lv%n)
            end do
         end if
         call this%apply(l, this%awm%f(:, j), this%wm%f(:, j))
      end do

      ! Gram matrices of S = [Z, W], column by column
      do j = 1, k
         call this%set_dot(GA(1:k, j), this%azm%f(:, j), this%zm, lv%mult)
         call this%set_dot(GM(1:k, j), this%zm%f(:, j), this%zm, lv%bloc)
         call this%set_dot(GA(1:k, k + j), this%awm%f(:, j), this%zm, lv%mult)
         call this%set_dot(GM(1:k, k + j), this%wm%f(:, j), this%zm, lv%bloc)
         call this%set_dot(GA(k + 1:k2, k + j), this%awm%f(:, j), this%wm, &
              lv%mult)
         call this%set_dot(GM(k + 1:k2, k + j), this%wm%f(:, j), this%wm, &
              lv%bloc)
         GA(k + j, 1:k) = GA(1:k, k + j)
         GM(k + j, 1:k) = GM(1:k, k + j)
      end do

      ! Rayleigh-Ritz in a basis that is orthonormal in the mass matrix;
      ! directions of W that are dependent are left out
      call orthonormal_basis(GM, k2, T, q)
      if (q .lt. k) call neko_error('solid_pmg: mode set lost rank')
      allocate(R(q, q))
      R = matmul(transpose(T(:, 1:q)), matmul(GA, T(:, 1:q)))
      lwork = max(1, 34 * q)
      allocate(work(lwork))
      call dsyev('V', 'U', q, R, q, theta, work, lwork, info)
      if (info .ne. 0) call neko_error('solid_pmg: dsyev failed')
      C = matmul(T(:, 1:q), R(:, 1:k))

      call this%modes_combine(this%zt, this%zm, C, in2 = this%wm)
      ! The new vectors, averaged over the copies of every node and with
      ! the fixed-displacement conditions, so that round-off cannot build
      ! up a discontinuous part over many sweeps
      do j = 1, k
         do c_ = 1, 3
            call field_col3(this%zm%f(c_, j), this%zt%f(c_, j), lv%mult, lv%n)
            call lv%gs%op(this%zm%f(c_, j), GS_OP_ADD)
         end do
         call lv%bc_projector%apply(this%zm%f(1, j)%x, this%zm%f(2, j)%x, &
              this%zm%f(3, j)%x, lv%n)
      end do
      ! A Z from the operator, not from the combination of A Z and A W:
      ! for the lowest modes that combination is a small difference of
      ! large vectors and would not be consistent with Z to round-off
      call this%modes_apply()
    end associate
  end subroutine solid_pmg_modes_sweep

  !> Columns T(:, 1:q) with T^T G T = I for a symmetric positive
  !! semi-definite Gram matrix G; q is its numerical rank.
  subroutine orthonormal_basis(G, n, T, q)
    integer, intent(in) :: n
    real(kind=dp), intent(in) :: G(n, n)
    real(kind=dp), intent(inout) :: T(:, :)
    integer, intent(out) :: q
    real(kind=dp) :: V(n, n), lam(n), work(34 * n)
    integer :: info, i

    V = G
    call dsyev('V', 'U', n, V, n, lam, work, 34 * n, info)
    if (info .ne. 0) call neko_error('solid_pmg: dsyev failed')
    ! Eigenvalues ascend; keep those above round-off of the largest
    q = 0
    do i = n, 1, -1
       if (lam(i) .le. 1.0e-10_dp * lam(n)) exit
       q = q + 1
       T(1:n, q) = V(:, i) / sqrt(lam(i))
    end do
  end subroutine orthonormal_basis

  !> Allocate a set of k vector fields.
  subroutine solid_pmg_vecset_init(this, dm, k)
    class(solid_pmg_vecset_t), intent(inout), target :: this
    type(dofmap_t), intent(in), target :: dm
    integer, intent(in) :: k
    integer(c_size_t) :: ptr_size
    type(c_ptr) :: ptr
    integer :: c, j

    call this%free()
    allocate(this%f(3, k))
    do j = 1, k
       do c = 1, 3
          call this%f(c, j)%init(dm, 'solid_pmg_vecset')
       end do
    end do

    if (NEKO_BCKND_DEVICE .eq. 1) then
       allocate(this%f_d(k, 3))
       ptr_size = c_sizeof(c_null_ptr) * k
       do c = 1, 3
          do j = 1, k
             this%f_d(j, c) = this%f(c, j)%x_d
          end do
          call device_alloc(this%f_d_d(c), ptr_size)
          ptr = c_loc(this%f_d(1, c))
          call device_memcpy(ptr, this%f_d_d(c), ptr_size, HOST_TO_DEVICE, &
               sync = .true.)
       end do
    end if
  end subroutine solid_pmg_vecset_init

  !> Free a set of vector fields.
  subroutine solid_pmg_vecset_free(this)
    class(solid_pmg_vecset_t), intent(inout) :: this
    integer :: c, j

    if (allocated(this%f)) then
       do j = 1, size(this%f, 2)
          do c = 1, 3
             call this%f(c, j)%free()
          end do
       end do
       deallocate(this%f)
    end if
    do c = 1, 3
       if (c_associated(this%f_d_d(c))) call device_free(this%f_d_d(c))
    end do
    if (allocated(this%f_d)) deallocate(this%f_d)
  end subroutine solid_pmg_vecset_free

  !> Free the hierarchy.
  subroutine solid_pmg_free(this)
    class(solid_pmg_t), intent(inout) :: this
    integer :: l, c, j

    call this%amg%free()
    call this%zm%free()
    call this%azm%free()
    call this%wm%free()
    call this%awm%free()
    call this%zt%free()
    if (allocated(this%E)) deallocate(this%E)
    if (c_associated(this%y_d)) call device_free(this%y_d)

    if (allocated(this%intrp)) then
       do l = 1, size(this%intrp)
          call this%intrp(l)%free()
          call this%intrp_u(l)%free()
       end do
       deallocate(this%intrp, this%intrp_u)
    end if

    if (allocated(this%lvl)) then
       do l = 0, this%nlvls - 1
          associate (lv => this%lvl(l))
            do c = 1, 3
               call lv%u(c)%free()
               call lv%z(c)%free()
               call lv%r(c)%free()
               call lv%w(c)%free()
               call lv%d(c)%free()
               call lv%t(c)%free()
               call lv%kdiag(c)%free()
               call lv%vdiag(c)%free()
               call lv%dinv(c)%free()
               call lv%ev(c)%free()
            end do
            call lv%bass%free()
            call lv%mult%free()
            call lv%bloc%free()
            if (l .gt. 0) then
               if (c_associated(lv%H_d)) then
                  call device_unmap(lv%H_flat, lv%H_d)
               end if
               deallocate(lv%H_flat)
               call lv%bc_projector%free()
               do c = 1, 3
                  call lv%bclst(c)%free()
                  call lv%bc_fixed(c)%free()
               end do
               call lv%coef%free()
               call lv%gs%free()
               call lv%dm%free()
               call lv%Xh%free()
               deallocate(lv%bc_projector, lv%tangent, lv%coef, lv%gs, &
                    lv%dm, lv%Xh)
            end if
          end associate
       end do
       deallocate(this%lvl)
    end if

    nullify(this%msh)
    nullify(this%mat)
    this%nlvls = 0
    this%coarse_set = .false.
  end subroutine solid_pmg_free

end module solid_pmg
