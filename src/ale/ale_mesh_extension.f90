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
!
!> Extension of an interface velocity field to the mesh velocity.
!! @details Two equations are available, both with w given on the moving
!! boundary and w = 0 on the fixed boundaries:
!!
!! - `laplace`: one equation per velocity component,
!!   \f$ -\nabla \cdot (k \nabla w_i) = 0 \f$.
!! - `elasticity`: the three components together,
!!   \f$ -\nabla \cdot [ k (\nabla w + \nabla w^T) ] = 0 \f$, i.e.
!!   linear elasticity with Poisson ratio zero. A rigid rotation has no
!!   stress, so the mesh next to a rotating part of the boundary can rotate
!!   with it. The operator is the full-stress Helmholtz operator of Neko
!!   and the solver is the coupled conjugate gradient method.
!!
!! k is the mesh stiffness of the ALE manager, computed once on the
!! undeformed mesh and carried by the nodes. `ale.extension.geometry`
!! selects the mesh the derivatives are taken on:
!!
!! - `current`: the mesh the time step starts from. `update_geometry`
!!   copies that geometry into the coefficients of the extension, which
!!   then stay fixed until the next call, so the extension is linear in the
!!   boundary velocity during the sub-iterations of a step. The mesh
!!   follows large rotations of the boundary better, but its position
!!   depends on the history of the motion: under waves travelling along
!!   the boundary the nodes drift.
!! - `undeformed`: the mesh of the mesh file. The operator never changes,
!!   so the mesh displacement is the extension of the boundary
!!   displacement and no drift can build up.
!!
!! - `explicit`: no solve. Every node follows the rigid motion of the
!!   nearest node of the moving boundary, blended to zero towards the
!!   fixed boundaries, see ale_explicit_extension. The stiffness, the
!!   solver settings and `update_geometry` play no part.
module ale_mesh_extension
  use num_types, only : rp
  use json_module, only : json_file
  use json_utils, only : json_get, json_get_or_default
  use field, only : field_t
  use coefs, only : coef_t
  use gather_scatter, only : gs_t, GS_OP_ADD
  use ax_product, only : ax_t, ax_helm_allocator
  use krylov, only : ksp_t, ksp_monitor_t, krylov_solver_factory, &
       krylov_solver_allocator
  use precon, only : pc_t, precon_factory
  use vector_bc_projector, only : segregated_vector_bc_projector_t
  use projection, only : projection_t
  use ale_manager, only : ale_manager_t, compute_stiffness_ale
  use ale_explicit_extension, only : ale_explicit_extension_t
  use field_math, only : field_rzero, field_add2, field_copy, field_cmult, &
       field_add2s2
  use utils, only : neko_error
  use math, only : glsc3, copy
  use comm, only : NEKO_COMM, MPI_REAL_PRECISION
  use mpi_f08, only : MPI_Allreduce, MPI_SUM, MPI_IN_PLACE
  use neko_config, only : NEKO_BCKND_DEVICE, NEKO_BCKND_CUDA, NEKO_BCKND_HIP
  use device, only : glb_cmd_queue, device_alloc, device_free, device_memcpy, &
       HOST_TO_DEVICE
  use device_math, only : device_masked_copy_0, device_glsc3, device_copy, &
       device_cmult, device_glsc3_many, device_add2s2_many
  use, intrinsic :: iso_c_binding, only : c_ptr, c_null_ptr, c_associated, &
       c_sizeof, c_size_t, c_loc
  use device_zero_dirichlet, only : device_zero_dirichlet_apply_scalar
  use profiler, only : profiler_start_region, profiler_end_region
  implicit none
  private

  !> The equations of the extension.
  integer, parameter, public :: ALE_EXT_LAPLACE = 1, ALE_EXT_ELASTICITY = 2, &
       ALE_EXT_EXPLICIT = 3

  type, public :: ale_mesh_extension_t
     !> ALE_EXT_LAPLACE, ALE_EXT_ELASTICITY or ALE_EXT_EXPLICIT.
     integer :: equation = ALE_EXT_LAPLACE
     !> The extension without a solve (`explicit`).
     type(ale_explicit_extension_t) :: explicit
     !> Derivatives on the mesh the time step starts from (.true.) or on
     !! the undeformed mesh (.false.).
     logical :: current_geometry = .true.
     !> Coefficients of the mesh at the last `update_geometry`, or of the
     !! undeformed mesh, with h1 = stiffness.
     type(coef_t) :: coef
     !> The Helmholtz operator for `laplace`, the full-stress Helmholtz
     !! operator for `elasticity`.
     class(ax_t), allocatable :: Ax
     !> The solver, the coupled one for `elasticity`.
     class(ksp_t), allocatable :: ksp
     !> Preconditioner of \f$ -\nabla_0 \cdot (k \nabla_0) \f$. The
     !! elasticity solve applies it to each component.
     class(pc_t), allocatable :: pc
     !> Projector that zeroes the moving and the fixed boundary nodes.
     type(segregated_vector_bc_projector_t) :: bc_projector
     !> Right-hand side and correction of one component (`laplace`).
     type(field_t) :: rhs, corr
     !> Spaces of previous corrections, one per velocity component
     !! (`laplace`). `update_geometry` makes each basis orthonormal in the
     !! new operator.
     type(projection_t) :: proj(3)
     !> Size of each projection space, 0 for no projection.
     integer :: proj_size
     !> Number of solves of one extension, and their results for the log:
     !! one per component for `laplace`, one for `elasticity`. A solve that
     !! the projection made unnecessary has zero iterations.
     integer :: n_mon = 3
     type(ksp_monitor_t) :: last_mon(3)
     !> Right-hand side and correction, one field per component
     !! (`elasticity`).
     type(field_t) :: el_rhs(3)
     type(field_t) :: el_corr(3)
     !> Space of previous corrections of all components together and the
     !! operator applied to them, (component, vector), orthonormal in the
     !! operator, and the part of the correction that lies in the space
     !! (`elasticity`).
     type(field_t), allocatable :: proj_x(:, :), proj_b(:, :)
     type(field_t) :: proj_xbar(3)
     integer :: proj_m = 0
     !> Device pointers of proj_x and proj_b, (vector, component), their
     !! copies on the device, one array per component, and the coefficients
     !! of a combination of the vectors on the device (`elasticity`).
     type(c_ptr), allocatable :: proj_x_d(:, :), proj_b_d(:, :)
     type(c_ptr) :: proj_x_d_d(3) = c_null_ptr
     type(c_ptr) :: proj_b_d_d(3) = c_null_ptr
     type(c_ptr) :: proj_alpha_d = c_null_ptr
   contains
     procedure, pass(this) :: init => ale_mesh_extension_init
     procedure, pass(this) :: update_geometry => &
          ale_mesh_extension_update_geometry
     procedure, pass(this) :: solve => ale_mesh_extension_solve
     procedure, pass(this) :: free => ale_mesh_extension_free
     procedure, pass(this), private :: set_boundary_values => &
          ale_mesh_extension_set_boundary_values
     procedure, pass(this), private :: solve_laplace => &
          ale_mesh_extension_solve_laplace
     procedure, pass(this), private :: solve_elasticity => &
          ale_mesh_extension_solve_elasticity
     procedure, pass(this), private :: elasticity_proj_add => &
          ale_mesh_extension_elasticity_proj_add
     procedure, pass(this), private :: elasticity_proj_orthonormalize => &
          ale_mesh_extension_elasticity_proj_orthonormalize
     procedure, pass(this), private :: dot => ale_mesh_extension_dot
     procedure, pass(this), private :: proj_dots => &
          ale_mesh_extension_proj_dots
     procedure, pass(this), private :: proj_axpy => &
          ale_mesh_extension_proj_axpy
  end type ale_mesh_extension_t

contains

  !> Constructor. Must be called before the mesh has moved.
  !! @param ale The ALE manager, for the stiffness and the boundary marks.
  !! @param gs_h Gather-scatter of the fluid mesh.
  !! @param params The fluid parameters, i.e. `case.fluid`.
  subroutine ale_mesh_extension_init(this, ale, gs_h, params)
    class(ale_mesh_extension_t), intent(inout), target :: this
    type(ale_manager_t), intent(inout), target :: ale
    type(gs_t), intent(inout), target :: gs_h
    type(json_file), intent(inout) :: params
    type(json_file) :: solver_params, precon_params
    character(len=:), allocatable :: precon_type, equation, solver_type
    character(len=:), allocatable :: geometry, blend
    integer :: i, j, n
    integer(c_size_t) :: ptr_size
    type(c_ptr) :: ptr
    real(kind=rp) :: dummy
    logical :: rotation

    if (NEKO_BCKND_DEVICE .eq. 1 .and. NEKO_BCKND_CUDA .eq. 0 .and. &
         NEKO_BCKND_HIP .eq. 0) then
       call neko_error("ale_mesh_extension: the device backend must be " // &
            "CUDA or HIP")
    end if

    call json_get_or_default(params, 'ale.extension.type', equation, &
         'laplace')
    select case (trim(equation))
    case ('laplace')
       this%equation = ALE_EXT_LAPLACE
       this%n_mon = 3
    case ('elasticity')
       this%equation = ALE_EXT_ELASTICITY
       this%n_mon = 1
    case ('explicit')
       this%equation = ALE_EXT_EXPLICIT
       this%n_mon = 0
    case default
       call neko_error("ale_mesh_extension: ale.extension.type must be " // &
            "laplace, elasticity or explicit, got " // trim(equation))
    end select

    if (this%equation .eq. ALE_EXT_EXPLICIT) then
       call json_get_or_default(params, 'ale.extension.rotation', rotation, &
            .true.)
       call json_get(params, 'ale.extension.blend', blend)
       call this%explicit%init(gs_h, ale%bc_moving, ale%bc_fixed, rotation, &
            blend)
       return
    end if

    call json_get_or_default(params, 'ale.extension.geometry', geometry, &
         'current')
    select case (trim(geometry))
    case ('current')
       this%current_geometry = .true.
    case ('undeformed')
       this%current_geometry = .false.
    case default
       call neko_error("ale_mesh_extension: ale.extension.geometry must " // &
            "be current or undeformed, got " // trim(geometry))
    end select

    ! Own copy of the geometry, with the mesh stiffness of the undeformed
    ! mesh in h1
    call this%coef%init(gs_h)
    call compute_stiffness_ale(this%coef, ale%config)
    n = this%coef%dof%size()

    call this%bc_projector%init(this%coef)
    call this%bc_projector%mark_bc(ale%bc_fixed)
    call this%bc_projector%mark_bc(ale%bc_moving)
    call this%bc_projector%finalize(.true.)

    call json_get(params, 'ale.solver', solver_params)
    call json_get(params, 'ale.solver.type', solver_type)
    call json_get(params, 'ale.solver.preconditioner.type', precon_type)
    call json_get(params, 'ale.solver.preconditioner', precon_params)
    call precon_factory(this%pc, precon_type, this%coef, ale%bc_list, &
         precon_params)
    call json_get(params, 'ale.solver.projection_space_size', &
         this%proj_size)
    if (this%proj_size .lt. 0) then
       call neko_error("ale_mesh_extension: " // &
            "ale.solver.projection_space_size must not be negative")
    end if

    if (this%equation .eq. ALE_EXT_LAPLACE) then
       call ax_helm_allocator(this%Ax, type_name = "standard")
       call krylov_solver_factory(this%ksp, n, solver_params)
       do i = 1, 3
          call this%proj(i)%init(n, this%proj_size)
       end do
       call this%rhs%init(this%coef%dof, 'ale_ext_rhs')
       call this%corr%init(this%coef%dof, 'ale_ext_corr')
    else
       ! The coupled form of the solver in `ale.solver`, which the ALE
       ! manager uses for its own scalar solves
       if (trim(solver_type) .ne. 'cg') then
          call neko_error("ale_mesh_extension: the elasticity extension " // &
               "needs ale.solver.type cg, got " // trim(solver_type))
       end if
       call ax_helm_allocator(this%Ax, type_name = "full")
       call krylov_solver_allocator(this%ksp, 'coupled_cg')
       call this%ksp%init_from_json(n, solver_params)
       allocate(this%proj_x(3, this%proj_size))
       allocate(this%proj_b(3, this%proj_size))
       do i = 1, 3
          call this%el_rhs(i)%init(this%coef%dof, 'ale_ext_rhs')
          call this%el_corr(i)%init(this%coef%dof, 'ale_ext_corr')
          call this%proj_xbar(i)%init(this%coef%dof, 'ale_ext_xbar')
          do j = 1, this%proj_size
             call this%proj_x(i, j)%init(this%coef%dof, 'ale_ext_proj_x')
             call this%proj_b(i, j)%init(this%coef%dof, 'ale_ext_proj_b')
          end do
       end do
       this%proj_m = 0
       if (NEKO_BCKND_DEVICE .eq. 1 .and. this%proj_size .gt. 0) then
          allocate(this%proj_x_d(this%proj_size, 3))
          allocate(this%proj_b_d(this%proj_size, 3))
          ptr_size = c_sizeof(c_null_ptr) * this%proj_size
          do i = 1, 3
             do j = 1, this%proj_size
                this%proj_x_d(j, i) = this%proj_x(i, j)%x_d
                this%proj_b_d(j, i) = this%proj_b(i, j)%x_d
             end do
             call device_alloc(this%proj_x_d_d(i), ptr_size)
             ptr = c_loc(this%proj_x_d(1, i))
             call device_memcpy(ptr, this%proj_x_d_d(i), ptr_size, &
                  HOST_TO_DEVICE, sync = .true.)
             call device_alloc(this%proj_b_d_d(i), ptr_size)
             ptr = c_loc(this%proj_b_d(1, i))
             call device_memcpy(ptr, this%proj_b_d_d(i), ptr_size, &
                  HOST_TO_DEVICE, sync = .true.)
          end do
          call device_alloc(this%proj_alpha_d, &
               int(c_sizeof(dummy) * this%proj_size, c_size_t))
       end if
    end if
    call this%ksp%set_pc(this%pc)
  end subroutine ale_mesh_extension_init

  !> Take the geometry of the operator from the current mesh coordinates.
  !! Call it at the start of a time step, before the mesh is moved. The
  !! preconditioner and the spaces of previous corrections follow the new
  !! operator. Does nothing if the operator is the one of the undeformed
  !! mesh.
  subroutine ale_mesh_extension_update_geometry(this)
    class(ale_mesh_extension_t), intent(inout) :: this
    integer :: i, c, n, m_old

    if (this%equation .eq. ALE_EXT_EXPLICIT) return
    if (.not. this%current_geometry) return

    n = this%coef%dof%size()
    call this%coef%recompute_metrics()
    call this%pc%update()

    if (this%equation .eq. ALE_EXT_LAPLACE) then
       do i = 1, 3
          call this%proj(i)%reortho_basis(this%Ax, this%coef, &
               this%coef%gs_h, this%bc_projector%x, n)
       end do
    else
       m_old = this%proj_m
       this%proj_m = 0
       do i = 1, m_old
          if (i .ne. this%proj_m + 1) then
             do c = 1, 3
                call field_copy(this%proj_x(c, this%proj_m + 1), &
                     this%proj_x(c, i), n)
             end do
          end if
          call this%elasticity_proj_orthonormalize()
       end do
    end if
  end subroutine ale_mesh_extension_update_geometry

  !> Extend the interface velocity into the domain.
  !! @param wx, wy, wz Mesh velocity. On entry the previous solution, used
  !! as the starting point; on exit the new extension.
  !! @param vgx, vgy, vgz Interface velocity, read on the moving boundary.
  !! @param ale The ALE manager, for the boundary masks.
  subroutine ale_mesh_extension_solve(this, wx, wy, wz, vgx, vgy, vgz, ale)
    class(ale_mesh_extension_t), intent(inout) :: this
    type(field_t), intent(inout) :: wx, wy, wz
    type(field_t), intent(in) :: vgx, vgy, vgz
    type(ale_manager_t), intent(in) :: ale

    call profiler_start_region('ALE mesh extension')

    if (this%equation .eq. ALE_EXT_EXPLICIT) then
       call this%explicit%compute(wx, wy, wz, vgx, vgy, vgz)
       call this%set_boundary_values(wx, wy, wz, vgx, vgy, vgz, ale)
    else
       ! Lift: the previous solution with the new boundary values
       call this%set_boundary_values(wx, wy, wz, vgx, vgy, vgz, ale)
       if (this%equation .eq. ALE_EXT_LAPLACE) then
          call this%solve_laplace(wx, 1)
          call this%solve_laplace(wy, 2)
          call this%solve_laplace(wz, 3)
       else
          call this%solve_elasticity(wx, wy, wz)
       end if
    end if

    call profiler_end_region('ALE mesh extension')
  end subroutine ale_mesh_extension_solve

  !> Set the mesh velocity on the boundaries: the interface velocity on the
  !! moving boundary, zero on the fixed boundaries. Fixed nodes are set
  !! last, so a node shared with a fixed boundary does not move.
  subroutine ale_mesh_extension_set_boundary_values(this, wx, wy, wz, &
       vgx, vgy, vgz, ale)
    class(ale_mesh_extension_t), intent(inout) :: this
    type(field_t), intent(inout) :: wx, wy, wz
    type(field_t), intent(in) :: vgx, vgy, vgz
    type(ale_manager_t), intent(in) :: ale
    integer :: i, k, n

    if (NEKO_BCKND_DEVICE .eq. 1) then
       n = wx%dof%size()
       associate (mov => ale%bc_moving, fix => ale%bc_fixed)
         call device_masked_copy_0(wx%x_d, vgx%x_d, mov%msk_d, n, mov%msk(0))
         call device_masked_copy_0(wy%x_d, vgy%x_d, mov%msk_d, n, mov%msk(0))
         call device_masked_copy_0(wz%x_d, vgz%x_d, mov%msk_d, n, mov%msk(0))
         if (fix%msk(0) .gt. 0) then
            call device_zero_dirichlet_apply_scalar(fix%msk_d, wx%x_d, &
                 size(fix%msk), glb_cmd_queue)
            call device_zero_dirichlet_apply_scalar(fix%msk_d, wy%x_d, &
                 size(fix%msk), glb_cmd_queue)
            call device_zero_dirichlet_apply_scalar(fix%msk_d, wz%x_d, &
                 size(fix%msk), glb_cmd_queue)
         end if
       end associate
    else
       do i = 1, ale%bc_moving%msk(0)
          k = ale%bc_moving%msk(i)
          wx%x(k, 1, 1, 1) = vgx%x(k, 1, 1, 1)
          wy%x(k, 1, 1, 1) = vgy%x(k, 1, 1, 1)
          wz%x(k, 1, 1, 1) = vgz%x(k, 1, 1, 1)
       end do
       do i = 1, ale%bc_fixed%msk(0)
          k = ale%bc_fixed%msk(i)
          wx%x(k, 1, 1, 1) = 0.0_rp
          wy%x(k, 1, 1, 1) = 0.0_rp
          wz%x(k, 1, 1, 1) = 0.0_rp
       end do
    end if
  end subroutine ale_mesh_extension_set_boundary_values

  !> Laplace correction of one lifted component.
  !! @param w The lifted mesh velocity component, corrected on exit.
  !! @param comp Index of the component, 1 to 3, selects the projection space.
  subroutine ale_mesh_extension_solve_laplace(this, w, comp)
    class(ale_mesh_extension_t), intent(inout) :: this
    type(field_t), intent(inout) :: w
    integer, intent(in) :: comp
    type(ksp_monitor_t) :: mon(1)
    character(len=6), parameter :: mon_name(3) = &
         ['Mesh-X', 'Mesh-Y', 'Mesh-Z']
    integer :: n
    real(kind=rp) :: rnorm

    n = this%coef%dof%size()

    ! A corr = -A w_lift with zero correction on all boundaries
    call this%Ax%compute(this%rhs%x, w%x, this%coef, &
         this%coef%msh, this%coef%Xh)
    call field_cmult(this%rhs, -1.0_rp, n)
    call this%coef%gs_h%op(this%rhs, GS_OP_ADD)
    call this%bc_projector%x%apply(this%rhs%x, n)

    ! Remove the part of the correction that lies in the space of the
    ! previous corrections. What is left is solved for only if it is above
    ! the solver tolerance; a negligible rest is neither solved for nor
    ! added to the space, which keeps the space free of noise.
    call this%proj(comp)%project_on(this%rhs%x, this%coef, n)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       rnorm = sqrt(device_glsc3(this%rhs%x_d, this%coef%mult_d, &
            this%rhs%x_d, n) / this%coef%volume)
    else
       rnorm = sqrt(glsc3(this%rhs%x, this%coef%mult, this%rhs%x, n) / &
            this%coef%volume)
    end if

    call field_rzero(this%corr)
    if (rnorm .gt. this%ksp%abs_tol) then
       mon(1) = this%ksp%solve(this%Ax, this%corr, this%rhs%x, n, &
            this%coef, this%bc_projector%x, this%coef%gs_h)
       this%last_mon(comp) = mon(1)
       if (this%proj_size .gt. 0) then
          call this%proj(comp)%project_back(this%corr%x, this%Ax, &
               this%coef, this%bc_projector%x, this%coef%gs_h, n)
       end if
    else
       this%last_mon(comp)%iter = 0
       this%last_mon(comp)%res_start = rnorm
       this%last_mon(comp)%res_final = rnorm
       if (this%proj(comp)%m .gt. 0) then
          if (NEKO_BCKND_DEVICE .eq. 1) then
             call device_copy(this%corr%x_d, this%proj(comp)%xbar_d, n)
          else
             call copy(this%corr%x, this%proj(comp)%xbar, n)
          end if
       end if
    end if
    this%last_mon(comp)%name = mon_name(comp)
    call field_add2(w, this%corr, n)
  end subroutine ale_mesh_extension_solve_laplace

  !> Elasticity correction of the lifted mesh velocity.
  !! @param wx, wy, wz The lifted mesh velocity, corrected on exit.
  subroutine ale_mesh_extension_solve_elasticity(this, wx, wy, wz)
    class(ale_mesh_extension_t), intent(inout) :: this
    type(field_t), intent(inout) :: wx, wy, wz
    type(ksp_monitor_t) :: mon(3)
    real(kind=rp) :: alpha(this%proj_size), rnorm
    integer :: c, n

    n = this%coef%dof%size()
    associate (r => this%el_rhs, x => this%el_corr, xbar => this%proj_xbar)

      ! A corr = -A w_lift with zero correction on all boundaries
      call this%Ax%compute_vector(r(1)%x, r(2)%x, r(3)%x, wx%x, wy%x, &
           wz%x, this%coef, this%coef%msh, this%coef%Xh)
      do c = 1, 3
         call field_cmult(r(c), -1.0_rp, n)
         call this%coef%gs_h%op(r(c), GS_OP_ADD)
      end do
      call this%bc_projector%apply(r(1)%x, r(2)%x, r(3)%x, n)

      ! Remove the part of the correction that lies in the space of the
      ! previous corrections, as in the Laplace solve
      do c = 1, 3
         call field_rzero(xbar(c), n)
      end do
      ! The vectors are orthonormal in the operator, so all coefficients
      ! come from the right-hand side as it is
      if (this%proj_m .gt. 0) then
         call this%proj_dots(alpha, this%proj_x, this%proj_x_d_d, r, &
              this%proj_m)
         call this%proj_axpy(xbar, this%proj_x, this%proj_x_d_d, alpha, &
              this%proj_m)
         alpha(1:this%proj_m) = -alpha(1:this%proj_m)
         call this%proj_axpy(r, this%proj_b, this%proj_b_d_d, alpha, &
              this%proj_m)
      end if
      rnorm = sqrt(this%dot(r, r) / this%coef%volume)

      if (rnorm .gt. this%ksp%abs_tol) then
         mon = this%ksp%solve_coupled(this%Ax, x(1), x(2), x(3), r(1)%x, &
              r(2)%x, r(3)%x, n, this%coef, this%bc_projector, &
              this%coef%gs_h)
         this%last_mon(1) = mon(1)
         if (this%proj_size .gt. 0) call this%elasticity_proj_add()
         do c = 1, 3
            call field_add2(xbar(c), x(c), n)
         end do
      else
         this%last_mon(1)%iter = 0
         this%last_mon(1)%res_start = rnorm
         this%last_mon(1)%res_final = rnorm
      end if
      this%last_mon(1)%name = 'Mesh'

      call field_add2(wx, xbar(1), n)
      call field_add2(wy, xbar(2), n)
      call field_add2(wz, xbar(3), n)
    end associate
  end subroutine ale_mesh_extension_solve_elasticity

  !> Inner product of two vector fields, each node counted once.
  function ale_mesh_extension_dot(this, a, b) result(res)
    class(ale_mesh_extension_t), intent(in) :: this
    type(field_t), intent(in) :: a(3), b(3)
    real(kind=rp) :: res
    integer :: i, n, ierr

    n = this%coef%dof%size()
    if (NEKO_BCKND_DEVICE .eq. 1) then
       res = device_glsc3(a(1)%x_d, this%coef%mult_d, b(1)%x_d, n) + &
            device_glsc3(a(2)%x_d, this%coef%mult_d, b(2)%x_d, n) + &
            device_glsc3(a(3)%x_d, this%coef%mult_d, b(3)%x_d, n)
       return
    end if

    res = 0.0_rp
    do i = 1, n
       res = res + this%coef%mult(i, 1, 1, 1) * &
            (a(1)%x(i, 1, 1, 1) * b(1)%x(i, 1, 1, 1) + &
            a(2)%x(i, 1, 1, 1) * b(2)%x(i, 1, 1, 1) + &
            a(3)%x(i, 1, 1, 1) * b(3)%x(i, 1, 1, 1))
    end do
    call MPI_Allreduce(MPI_IN_PLACE, res, 1, MPI_REAL_PRECISION, MPI_SUM, &
         NEKO_COMM, ierr)
  end function ale_mesh_extension_dot

  !> Inner products of a vector field with the first m vectors of a set,
  !! each node counted once, with one global sum on the host.
  !! @param h The m inner products.
  !! @param set proj_x or proj_b.
  !! @param set_d_d The device pointer arrays of the set.
  !! @param v The vector field.
  !! @param m Number of vectors of the set to use.
  subroutine ale_mesh_extension_proj_dots(this, h, set, set_d_d, v, m)
    class(ale_mesh_extension_t), intent(in) :: this
    real(kind=rp), intent(out) :: h(:)
    type(field_t), intent(in) :: set(:, :)
    type(c_ptr), intent(in) :: set_d_d(3)
    type(field_t), intent(in) :: v(3)
    integer, intent(in) :: m
    real(kind=rp) :: hc(m)
    integer :: i, j, c, n, ierr

    n = this%coef%dof%size()
    h(1:m) = 0.0_rp
    if (NEKO_BCKND_DEVICE .eq. 1) then
       do c = 1, 3
          call device_glsc3_many(hc, v(c)%x_d, set_d_d(c), &
               this%coef%mult_d, m, n)
          h(1:m) = h(1:m) + hc
       end do
       return
    end if

    do j = 1, m
       do i = 1, n
          h(j) = h(j) + this%coef%mult(i, 1, 1, 1) * &
               (set(1, j)%x(i, 1, 1, 1) * v(1)%x(i, 1, 1, 1) + &
               set(2, j)%x(i, 1, 1, 1) * v(2)%x(i, 1, 1, 1) + &
               set(3, j)%x(i, 1, 1, 1) * v(3)%x(i, 1, 1, 1))
       end do
    end do
    call MPI_Allreduce(MPI_IN_PLACE, h, m, MPI_REAL_PRECISION, MPI_SUM, &
         NEKO_COMM, ierr)
  end subroutine ale_mesh_extension_proj_dots

  !> y = y + sum_j a(j) set(j) over the first m vectors of a set.
  !! @param y The vector field to update.
  !! @param set proj_x or proj_b.
  !! @param set_d_d The device pointer arrays of the set.
  !! @param a The m coefficients.
  !! @param m Number of vectors of the set to use.
  subroutine ale_mesh_extension_proj_axpy(this, y, set, set_d_d, a, m)
    class(ale_mesh_extension_t), intent(inout) :: this
    type(field_t), intent(inout) :: y(3)
    type(field_t), intent(inout) :: set(:, :)
    type(c_ptr), intent(in) :: set_d_d(3)
    real(kind=rp), intent(in) :: a(:)
    integer, intent(in) :: m
    real(kind=rp) :: ar(m)
    integer :: j, c, n

    n = this%coef%dof%size()
    if (NEKO_BCKND_DEVICE .eq. 1) then
       ar = a(1:m)
       call device_memcpy(ar, this%proj_alpha_d, m, HOST_TO_DEVICE, &
            sync = .true.)
       do c = 1, 3
          call device_add2s2_many(y(c)%x_d, set_d_d(c), this%proj_alpha_d, &
               m, n)
       end do
       return
    end if

    do j = 1, m
       do c = 1, 3
          call field_add2s2(y(c), set(c, j), a(j), n)
       end do
    end do
  end subroutine ale_mesh_extension_proj_axpy

  !> Add the correction in el_corr to the space of previous corrections. A
  !! full space is emptied first.
  subroutine ale_mesh_extension_elasticity_proj_add(this)
    class(ale_mesh_extension_t), intent(inout) :: this
    integer :: c, n

    n = this%coef%dof%size()
    if (this%proj_m .eq. this%proj_size) this%proj_m = 0
    do c = 1, 3
       call field_copy(this%proj_x(c, this%proj_m + 1), this%el_corr(c), n)
    end do
    call this%elasticity_proj_orthonormalize()
  end subroutine ale_mesh_extension_elasticity_proj_add

  !> Make the vector in slot proj_m + 1 of the space orthonormal, in the
  !! operator, to the proj_m vectors before it and count it in. A vector
  !! that depends on them is left out.
  subroutine ale_mesh_extension_elasticity_proj_orthonormalize(this)
    class(ale_mesh_extension_t), intent(inout) :: this
    real(kind=rp), parameter :: dep_tol = 1.0e-10_rp
    real(kind=rp) :: alpha(this%proj_size), s, s0
    integer :: m, c, n

    n = this%coef%dof%size()
    m = this%proj_m + 1
    associate (px => this%proj_x, pb => this%proj_b)
      call this%Ax%compute_vector(pb(1, m)%x, pb(2, m)%x, pb(3, m)%x, &
           px(1, m)%x, px(2, m)%x, px(3, m)%x, this%coef, &
           this%coef%msh, this%coef%Xh)
      do c = 1, 3
         call this%coef%gs_h%op(pb(c, m), GS_OP_ADD)
      end do
      call this%bc_projector%apply(pb(1, m)%x, pb(2, m)%x, pb(3, m)%x, n)

      ! All inner products of the new vector in one sum; the last one is
      ! its own squared norm in the operator
      call this%proj_dots(alpha, pb, this%proj_b_d_d, px(:, m), m)
      s0 = alpha(m)
      if (m .gt. 1) then
         alpha(1:m - 1) = -alpha(1:m - 1)
         call this%proj_axpy(px(:, m), px, this%proj_x_d_d, alpha, m - 1)
         call this%proj_axpy(pb(:, m), pb, this%proj_b_d_d, alpha, m - 1)
      end if
      s = this%dot(px(:, m), pb(:, m))
      if (s .gt. dep_tol * s0) then
         do c = 1, 3
            if (NEKO_BCKND_DEVICE .eq. 1) then
               call device_cmult(px(c, m)%x_d, 1.0_rp / sqrt(s), n)
               call device_cmult(pb(c, m)%x_d, 1.0_rp / sqrt(s), n)
            else
               px(c, m)%x = px(c, m)%x / sqrt(s)
               pb(c, m)%x = pb(c, m)%x / sqrt(s)
            end if
         end do
         this%proj_m = m
      end if
    end associate
  end subroutine ale_mesh_extension_elasticity_proj_orthonormalize

  !> Destructor.
  subroutine ale_mesh_extension_free(this)
    class(ale_mesh_extension_t), intent(inout) :: this
    integer :: i, j

    do i = 1, 3
       call this%proj(i)%free()
    end do
    if (allocated(this%ksp)) then
       call this%ksp%free()
       deallocate(this%ksp)
    end if
    if (allocated(this%pc)) then
       call this%pc%free()
       deallocate(this%pc)
    end if
    if (allocated(this%Ax)) then
       call this%Ax%free()
       deallocate(this%Ax)
    end if
    call this%explicit%free()
    call this%bc_projector%free()
    call this%rhs%free()
    call this%corr%free()
    call this%coef%free()
    do i = 1, 3
       call this%el_rhs(i)%free()
       call this%el_corr(i)%free()
       call this%proj_xbar(i)%free()
    end do
    if (allocated(this%proj_x)) then
       do j = 1, size(this%proj_x, 2)
          do i = 1, 3
             call this%proj_x(i, j)%free()
             call this%proj_b(i, j)%free()
          end do
       end do
       deallocate(this%proj_x)
       deallocate(this%proj_b)
    end if
    do i = 1, 3
       if (c_associated(this%proj_x_d_d(i))) then
          call device_free(this%proj_x_d_d(i))
          this%proj_x_d_d(i) = c_null_ptr
       end if
       if (c_associated(this%proj_b_d_d(i))) then
          call device_free(this%proj_b_d_d(i))
          this%proj_b_d_d(i) = c_null_ptr
       end if
    end do
    if (c_associated(this%proj_alpha_d)) then
       call device_free(this%proj_alpha_d)
       this%proj_alpha_d = c_null_ptr
    end if
    if (allocated(this%proj_x_d)) deallocate(this%proj_x_d)
    if (allocated(this%proj_b_d)) deallocate(this%proj_b_d)
  end subroutine ale_mesh_extension_free

end module ale_mesh_extension
