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
!> Aggregation multigrid with rigid body modes for the solid tangent.
!! @details Coarse solver of the coupled p-multigrid preconditioner. The
!! unknowns of an aggregate are its six rigid body motions, three
!! translations and three rotations about its centre in the current
!! configuration, which are the near null space of the tangent
!! (smoothed aggregation codes take the same modes as input). The
!! aggregates of level 1 are the elements, the levels above group the
!! aggregates of the level below. The transfer between two levels is the
!! exact kinematic relation between the rigid motion of a parent and that
!! of its children.
!!
!! As in the tree AMG of Neko the hierarchy is matrix-free and local to
!! the rank: the operator of a level is the Galerkin product, applied by
!! prolonging to the nodes, applying the tangent and restricting. The
!! coarsest level is a dense matrix over all ranks, factorised on the host.
!! The levels below it are smoothed by Chebyshev iterations accelerated by
!! a diagonal: for every mode of an aggregate the energy that the
!! prolonged mode has inside the aggregate. That is the part of the true
!! diagonal that all aggregates can evaluate together with one application
!! of the unassembled tangent per mode.
!!
!! The aggregates come from a geometric bisection of the element centres,
!! which keeps them compact: a set of aggregates is cut in two along every
!! coordinate direction in which it is at least half as long as in its
!! longest direction.
!!
!! A vector of a level stores the translations of all aggregates first,
!! component by component, and then the rotations. All operations are
!! elementwise operations, gathers and reductions through index maps, so
!! the same code runs on the CPU and on a device.
module solid_amg
  use num_types, only : rp, dp, i8
  use htable, only : htable_i8_t
  use mesh, only : mesh_t
  use space, only : space_t
  use dofmap, only : dofmap_t
  use gather_scatter, only : gs_t, GS_OP_ADD
  use coefs, only : coef_t
  use field, only : field_t
  use vector, only : vector_t
  use vector_bc_projector, only : segregated_vector_bc_projector_t
  use math, only : sort
  use field_math, only : field_copy, field_add3, field_sub2, field_col2, &
       field_col3, field_addcol3, field_subcol3
  use vector_math, only : vector_rzero, vector_copy, vector_cmult, &
       vector_add2, vector_sub2, vector_col2, vector_col3, vector_addcol3, &
       vector_subcol3, vector_invcol1, vector_add2s2, vector_glsc2
  use device_math, only : device_masked_gather_copy_0, &
       device_masked_atomic_reduction_0
  use device, only : device_map, device_unmap, device_memcpy, &
       HOST_TO_DEVICE, DEVICE_TO_HOST
  use utils, only : neko_error
  use logger, only : neko_log, LOG_SIZE
  use neko_config, only : NEKO_BCKND_DEVICE
  use comm, only : NEKO_COMM
  use mpi_f08, only : MPI_Allreduce, MPI_Exscan, MPI_IN_PLACE, MPI_INTEGER, &
       MPI_DOUBLE_PRECISION, MPI_SUM, MPI_MAX
  use, intrinsic :: iso_c_binding, only : c_ptr, c_null_ptr, c_associated
  use ax_solid, only : ax_solid_t
  implicit none
  private

  !> An index map, a(i) = b(map(i)). Entry 0 holds the length, as the
  !! device kernels expect.
  type :: solid_amg_map_t
     integer :: n = 0
     integer, allocatable :: i(:)
     type(c_ptr) :: i_d = c_null_ptr
   contains
     procedure, pass(this) :: init => solid_amg_map_init
     procedure, pass(this) :: sync => solid_amg_map_sync
     procedure, pass(this) :: free => solid_amg_map_free
  end type solid_amg_map_t

  !> One level of the hierarchy.
  type :: solid_amg_lvl_t
     !> Number of aggregates of this rank.
     integer :: na = 0
     !> Iterate, right hand side, residual, Chebyshev direction, operator
     !! output, inverse diagonal and vector of the power iteration.
     type(vector_t) :: x, b, r, d, w, dinv, ev
     !> Vectors of the matrix-free operator on the way down and up, and
     !! two work vectors.
     type(vector_t) :: dn, up, t1, t2
     !> Centres of the aggregates and their offsets from the centre of
     !! the parent, three components each.
     type(vector_t) :: cen, off
     !> Offsets arranged as the coefficients of the cross product with the
     !! rotation of the parent.
     type(vector_t) :: ca, cb
     !> One over the number of children, three components.
     type(vector_t) :: icnt
     !> Transfer to the level above: slot of the parent for every slot,
     !! and for a translation slot the two rotation slots of the parent
     !! that enter the cross product.
     type(solid_amg_map_t) :: map6, mapa, mapb
     !> Entries of `off` that make up `ca` and `cb`.
     type(solid_amg_map_t) :: perma, permb
     !> Slots of one rigid body mode for all aggregates.
     type(solid_amg_map_t) :: slot(6)
     !> One for every aggregate.
     type(vector_t) :: one
     !> For a node of an element, the share of the elements at that node
     !! that lie in the aggregate of the element: the value at the node of
     !! a unit translation of the aggregate after prolongation.
     type(field_t) :: frac
     logical :: ev_set = .false.
     !> Centre and half width of the Chebyshev interval.
     real(kind=rp) :: tha = 0.0_rp
     real(kind=rp) :: dlt = 0.0_rp
  end type solid_amg_lvl_t

  !> Aggregation multigrid with rigid body modes.
  type, public :: solid_amg_t
     !> Number of levels, the same on all ranks.
     integer :: nlvls = 0
     type(solid_amg_lvl_t), allocatable :: lvl(:)
     !> Discretisation and tangent of the nodes below level 1.
     type(mesh_t), pointer :: msh => null()
     type(space_t), pointer :: Xh => null()
     type(dofmap_t), pointer :: dm => null()
     type(gs_t), pointer :: gs => null()
     type(coef_t), pointer :: coef => null()
     type(segregated_vector_bc_projector_t), pointer :: bc_projector => null()
     type(ax_solid_t), pointer :: tangent => null()
     !> Inverse multiplicity of the nodes.
     type(field_t), pointer :: mult => null()
     integer :: n = 0
     !> Slot of level 1 for every node, one map per rigid body mode.
     type(solid_amg_map_t) :: node(6)
     !> Position of the nodes in the reference configuration and, in the
     !! current configuration, relative to the centre of their element.
     type(field_t) :: ref(3), rel(3)
     !> Work fields: a vector field in and out of the tangent and three
     !! scalar fields.
     type(field_t) :: u(3), au(3), g(3)
     !> Chebyshev iterations before and after the coarse correction, ratio
     !! of the ends of the Chebyshev interval, coarse corrections per
     !! visit of a level (1 is a V-cycle, 2 a W-cycle), and the largest
     !! number of aggregates of the coarsest level over all ranks.
     integer :: smoother_its = 2
     real(kind=rp) :: smoother_ratio = 10.0_rp
     integer :: cycles = 2
     integer :: max_aggregates = 64
     !> Power iterations for the largest eigenvalue: from scratch and
     !! restarted from the last vector.
     integer :: power_its = 100
     integer :: power_its_refresh = 10
     !> Coarsest level: size over all ranks, offset of this rank, the
     !! Cholesky factor and a vector over all ranks.
     integer :: n_glb = 0
     integer :: offset = 0
     real(kind=dp), allocatable :: E(:, :)
     real(kind=dp), allocatable :: y(:)
   contains
     procedure, pass(this) :: init => solid_amg_init
     procedure, pass(this) :: free => solid_amg_free
     procedure, pass(this) :: update => solid_amg_update
     procedure, pass(this) :: solve => solid_amg_solve
     procedure, pass(this), private :: build_levels => solid_amg_build_levels
     procedure, pass(this), private :: geometry => solid_amg_geometry
     procedure, pass(this), private :: diagonal => solid_amg_diagonal
     procedure, pass(this), private :: factor => solid_amg_factor
     procedure, pass(this), private :: cycle => solid_amg_cycle
     procedure, pass(this), private :: cheby => solid_amg_cheby
     procedure, pass(this), private :: power => solid_amg_power
     procedure, pass(this), private :: matvec => solid_amg_matvec
     procedure, pass(this), private :: to_nodes => solid_amg_to_nodes
     procedure, pass(this), private :: rigid_at_nodes => &
          solid_amg_rigid_at_nodes
     procedure, pass(this), private :: from_nodes => solid_amg_from_nodes
     procedure, pass(this), private :: to_children => solid_amg_to_children
     procedure, pass(this), private :: from_children => &
          solid_amg_from_children
     procedure, pass(this), private :: dense_solve => solid_amg_dense_solve
  end type solid_amg_t

  interface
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
  !! @param msh, Xh, dm, gs, coef The discretisation of the nodes.
  !! @param bc_projector The boundary projector of the nodes.
  !! @param tangent The tangent operator on the nodes.
  !! @param mult Inverse multiplicity of the nodes.
  !! @param smoother_its Chebyshev iterations before and after the coarse
  !! correction.
  !! @param smoother_ratio Ratio of the ends of the Chebyshev interval.
  !! @param cycles Coarse corrections per visit of a level.
  !! @param max_aggregates Largest number of aggregates of the coarsest
  !! level over all ranks; a rank with elements keeps at least one.
  subroutine solid_amg_init(this, msh, Xh, dm, gs, coef, bc_projector, &
       tangent, mult, smoother_its, smoother_ratio, cycles, max_aggregates)
    class(solid_amg_t), intent(inout), target :: this
    type(mesh_t), intent(inout), target :: msh
    type(space_t), intent(inout), target :: Xh
    type(dofmap_t), intent(inout), target :: dm
    type(gs_t), intent(inout), target :: gs
    type(coef_t), intent(inout), target :: coef
    type(segregated_vector_bc_projector_t), intent(inout), target :: &
         bc_projector
    type(ax_solid_t), intent(inout), target :: tangent
    type(field_t), intent(inout), target :: mult
    integer, intent(in) :: smoother_its, cycles, max_aggregates
    real(kind=rp), intent(in) :: smoother_ratio
    integer :: c, l, na_glb, ierr
    character(len=LOG_SIZE) :: log_buf

    call this%free()

    if (smoother_its .lt. 1) then
       call neko_error('solid_amg: smoother_iterations must be at least 1')
    end if
    if (cycles .lt. 1) then
       call neko_error('solid_amg: cycles must be at least 1')
    end if
    if (max_aggregates .lt. 1) then
       call neko_error('solid_amg: aggregates must be at least 1')
    end if
    if (.not. smoother_ratio .gt. 1.0_rp) then
       call neko_error('solid_amg: eigenvalue_ratio must be larger than 1')
    end if

    this%msh => msh
    this%Xh => Xh
    this%dm => dm
    this%gs => gs
    this%coef => coef
    this%bc_projector => bc_projector
    this%tangent => tangent
    this%mult => mult
    this%n = dm%size()
    this%smoother_its = smoother_its
    this%smoother_ratio = smoother_ratio
    this%cycles = cycles
    this%max_aggregates = max_aggregates

    do c = 1, 3
       call this%ref(c)%init(dm, 'solid_amg_ref')
       call this%rel(c)%init(dm, 'solid_amg_rel')
       call this%u(c)%init(dm, 'solid_amg_u')
       call this%au(c)%init(dm, 'solid_amg_au')
       call this%g(c)%init(dm, 'solid_amg_g')
    end do

    this%ref(1)%x = dm%x%x
    this%ref(2)%x = dm%y%x
    this%ref(3)%x = dm%z%x
    do c = 1, 3
       call this%ref(c)%copy_from(HOST_TO_DEVICE, c .eq. 3)
    end do

    call this%build_levels()

    write(log_buf, '(A,I0,A,I0,A,F6.1,A,I0)') '  coarse AMG    : levels ', &
         this%nlvls, '   Chebyshev its: ', this%smoother_its, &
         '   eig. ratio: ', this%smoother_ratio, '   cycles: ', this%cycles
    call neko_log%message(log_buf)
    do l = 1, this%nlvls
       na_glb = this%lvl(l)%na
       call MPI_Allreduce(MPI_IN_PLACE, na_glb, 1, MPI_INTEGER, MPI_SUM, &
            NEKO_COMM, ierr)
       write(log_buf, '(A,I0,A,I0)') '  coarse AMG    : level ', l, &
            '   aggregates: ', na_glb
       if (l .eq. this%nlvls) log_buf = trim(log_buf) // '   (dense)'
       call neko_log%message(log_buf)
    end do
  end subroutine solid_amg_init

  !> Aggregates of all levels, the index maps and the vectors.
  subroutine solid_amg_build_levels(this)
    class(solid_amg_t), intent(inout), target :: this
    real(kind=dp), allocatable :: cen(:, :)
    integer, allocatable :: lab(:, :), cnt(:), tmp(:, :), cur(:), idx(:)
    integer, allocatable :: par(:, :), na(:), agg(:), uid(:), ptr(:)
    integer, allocatable :: cpy(:), fill(:)
    type(htable_i8_t) :: ids, ids_shared
    integer(kind=i8) :: key
    integer :: ne, nl, e, c, i, j, k, l, depth, n_active, cap, ierr, nkept
    integer :: active, m, p, nc, np, nlvls_loc, nu, same

    ne = this%msh%nelv
    nl = this%Xh%lx * this%Xh%ly * this%Xh%lz

    ! Centres of the elements in the reference configuration
    allocate(cen(3, ne))
    do e = 1, ne
       cen(1, e) = sum(real(this%dm%x%x(:, :, :, e), dp)) / nl
       cen(2, e) = sum(real(this%dm%y%x(:, :, :, e), dp)) / nl
       cen(3, e) = sum(real(this%dm%z%x(:, :, :, e), dp)) / nl
    end do

    ! Bisection tree from one set down to single elements: lab(e, k) is
    ! the set of element e at depth k and cnt(k) the number of sets
    allocate(lab(ne, 0:8), cnt(0:8))
    depth = 0
    lab(:, 0) = 1
    cnt(0) = min(ne, 1)
    do while (cnt(depth) .lt. ne)
       if (depth .eq. ubound(lab, 2)) then
          allocate(tmp(ne, 0:2 * depth))
          tmp(:, 0:depth) = lab
          call move_alloc(tmp, lab)
          allocate(idx(0:2 * depth))
          idx(0:depth) = cnt
          call move_alloc(idx, cnt)
       end if
       call bisect(cen, ne, lab(:, depth), cnt(depth), lab(:, depth + 1), &
            cnt(depth + 1))
       depth = depth + 1
    end do

    ! Coarsest level of this rank: its share of the aggregates allowed
    ! over all ranks, at least one
    active = min(ne, 1)
    call MPI_Allreduce(active, n_active, 1, MPI_INTEGER, MPI_SUM, &
         NEKO_COMM, ierr)
    cap = max(1, this%max_aggregates / max(1, n_active))

    ! Levels from the elements upwards. A depth of the tree becomes a
    ! level unless it has more than three quarters of the aggregates of
    ! the level below, which happens near the leaves of an uneven tree
    allocate(par(ne, depth + 1), na(depth + 2), cur(ne))
    nkept = 1
    na(1) = ne
    do e = 1, ne
       cur(e) = e
    end do
    do k = depth - 1, 0, -1
       if (na(nkept) .le. cap) exit
       if (4 * cnt(k) .le. 3 * na(nkept) .or. k .eq. 0) then
          do e = 1, ne
             par(cur(e), nkept) = lab(e, k)
          end do
          cur = lab(:, k)
          nkept = nkept + 1
          na(nkept) = cnt(k)
       end if
    end do

    ! The same number of levels on all ranks; a rank that runs out of
    ! aggregates repeats its coarsest level
    nlvls_loc = nkept
    call MPI_Allreduce(nlvls_loc, this%nlvls, 1, MPI_INTEGER, MPI_MAX, &
         NEKO_COMM, ierr)

    allocate(this%lvl(this%nlvls))
    do l = 1, this%nlvls
       associate (lv => this%lvl(l))
         lv%na = na(min(l, nkept))
         nc = lv%na
         ! Vectors keep at least one entry, so that a rank without
         ! elements has valid arrays
         m = max(1, 6 * nc)
         call lv%x%init(m)
         call lv%b%init(m)
         call lv%r%init(m)
         call lv%d%init(m)
         call lv%w%init(m)
         call lv%dinv%init(m)
         call lv%ev%init(m)
         call lv%dn%init(m)
         call lv%up%init(m)
         call lv%t1%init(m)
         call lv%t2%init(m)
         m = max(1, 3 * nc)
         call lv%cen%init(m)
         call lv%off%init(m)
         call lv%ca%init(m)
         call lv%cb%init(m)
         call lv%icnt%init(m)
         call lv%one%init(max(1, nc))
         lv%one%x = 1.0_rp
         call lv%one%copy_from(HOST_TO_DEVICE, .true.)
         do c = 1, 6
            call lv%slot(c)%init(nc)
            do i = 1, nc
               lv%slot(c)%i(i) = (c - 1) * nc + i
            end do
            call lv%slot(c)%sync()
         end do
       end associate
    end do

    ! Copies of every node on this rank: uid numbers the distinct nodes,
    ! cpy(ptr(u):ptr(u + 1) - 1) are the local nodes that are node u
    ! As in the gather-scatter, the numbers of the dofmap identify the
    ! nodes on the boundary of an element, separately for the nodes shared
    ! with other ranks and the others; a node inside an element has no copy
    allocate(uid(this%n))
    call ids%init(max(1, this%n), i)
    call ids_shared%init(max(1, this%n), i)
    nu = 0
    i = 0
    do e = 1, ne
       do k = 1, this%Xh%lz
          do j = 1, this%Xh%ly
             do c = 1, this%Xh%lx
                i = i + 1
                key = this%dm%dof(c, j, k, e)
                if (min(c, j, k) .gt. 1 .and. c .lt. this%Xh%lx .and. &
                     j .lt. this%Xh%ly .and. k .lt. this%Xh%lz) then
                   nu = nu + 1
                   uid(i) = nu
                else if (this%dm%shared_dof(c, j, k, e)) then
                   if (ids_shared%get(key, uid(i)) .ne. 0) then
                      nu = nu + 1
                      uid(i) = nu
                      call ids_shared%set(key, nu)
                   end if
                else
                   if (ids%get(key, uid(i)) .ne. 0) then
                      nu = nu + 1
                      uid(i) = nu
                      call ids%set(key, nu)
                   end if
                end if
             end do
          end do
       end do
    end do
    call ids%free()
    call ids_shared%free()
    allocate(ptr(nu + 1), cpy(this%n), fill(nu))
    ptr = 0
    do i = 1, this%n
       ptr(uid(i) + 1) = ptr(uid(i) + 1) + 1
    end do
    ptr(1) = 1
    do i = 1, nu
       ptr(i + 1) = ptr(i) + ptr(i + 1)
    end do
    fill = ptr(1:nu)
    do i = 1, this%n
       cpy(fill(uid(i))) = i
       fill(uid(i)) = fill(uid(i)) + 1
    end do

    ! Share of a node that belongs to the aggregate of its element, for
    ! every smoothed level
    allocate(agg(ne))
    do e = 1, ne
       agg(e) = e
    end do
    do l = 1, this%nlvls - 1
       associate (lv => this%lvl(l))
         call lv%frac%init(this%dm, 'solid_amg_frac')
         do i = 1, this%n
            e = (i - 1) / nl + 1
            same = 0
            do j = ptr(uid(i)), ptr(uid(i) + 1) - 1
               if (agg((cpy(j) - 1) / nl + 1) .eq. agg(e)) same = same + 1
            end do
            lv%frac%x(i, 1, 1, 1) = same * this%mult%x(i, 1, 1, 1)
         end do
         call lv%frac%copy_from(HOST_TO_DEVICE, .true.)
         if (l .lt. nkept) then
            do e = 1, ne
               agg(e) = par(agg(e), l)
            end do
         end if
       end associate
    end do

    ! Transfer of level l to level l + 1
    do l = 1, this%nlvls - 1
       associate (lv => this%lvl(l), lp => this%lvl(l + 1))
         nc = lv%na
         np = lp%na
         call lv%map6%init(6 * nc)
         call lv%mapa%init(3 * nc)
         call lv%mapb%init(3 * nc)
         call lv%perma%init(3 * nc)
         call lv%permb%init(3 * nc)
         lp%icnt%x = 0.0_rp
         do i = 1, nc
            if (l .lt. nkept) then
               p = par(i, l)
            else
               p = i
            end if
            do c = 1, 6
               lv%map6%i((c - 1) * nc + i) = (c - 1) * np + p
            end do
            ! Translation of a child: a + omega x d
            !   x: omega_y d_z - omega_z d_y
            !   y: omega_z d_x - omega_x d_z
            !   z: omega_x d_y - omega_y d_x
            lv%mapa%i(i) = 4 * np + p
            lv%mapa%i(nc + i) = 5 * np + p
            lv%mapa%i(2 * nc + i) = 3 * np + p
            lv%perma%i(i) = 2 * nc + i
            lv%perma%i(nc + i) = i
            lv%perma%i(2 * nc + i) = nc + i
            lv%mapb%i(i) = 5 * np + p
            lv%mapb%i(nc + i) = 3 * np + p
            lv%mapb%i(2 * nc + i) = 4 * np + p
            lv%permb%i(i) = nc + i
            lv%permb%i(nc + i) = 2 * nc + i
            lv%permb%i(2 * nc + i) = i
            do c = 1, 3
               lp%icnt%x((c - 1) * np + p) = lp%icnt%x((c - 1) * np + p) + &
                    1.0_rp
            end do
         end do
         do i = 1, 3 * np
            lp%icnt%x(i) = 1.0_rp / lp%icnt%x(i)
         end do
         call lp%icnt%copy_from(HOST_TO_DEVICE, .true.)
         call lv%map6%sync()
         call lv%mapa%sync()
         call lv%mapb%sync()
         call lv%perma%sync()
         call lv%permb%sync()
       end associate
    end do

    ! Slot of level 1 for every node
    do c = 1, 6
       call this%node(c)%init(this%n)
       do e = 1, ne
          do i = 1, nl
             this%node(c)%i((e - 1) * nl + i) = (c - 1) * ne + e
          end do
       end do
       call this%node(c)%sync()
    end do

    ! Numbering of the coarsest level over all ranks
    m = 6 * this%lvl(this%nlvls)%na
    this%offset = 0
    call MPI_Exscan(m, this%offset, 1, MPI_INTEGER, MPI_SUM, NEKO_COMM, ierr)
    call MPI_Allreduce(m, this%n_glb, 1, MPI_INTEGER, MPI_SUM, NEKO_COMM, &
         ierr)
    allocate(this%E(this%n_glb, this%n_glb), this%y(this%n_glb))
  end subroutine solid_amg_build_levels

  !> One refinement of the bisection tree.
  !! @details Every set with more than one element is cut along the
  !! coordinate directions in which the box of its centres is at least
  !! half as long as in the longest direction, longest first. A cut lies
  !! in the gap between two distinct coordinates that is nearest to the
  !! median, so that elements with the same coordinate stay together.
  !! @param cen Centres of the elements.
  !! @param ne Number of elements.
  !! @param lab, cnt Set of every element and number of sets, before.
  !! @param lab_new, cnt_new The same after the refinement.
  subroutine bisect(cen, ne, lab, cnt, lab_new, cnt_new)
    integer, intent(in) :: ne, cnt
    real(kind=dp), intent(in) :: cen(3, ne)
    integer, intent(in) :: lab(ne)
    integer, intent(out) :: lab_new(ne)
    integer, intent(out) :: cnt_new
    integer, allocatable :: ptr(:), ord(:), fill(:), sub(:), ind(:), mem(:)
    real(kind=rp), allocatable :: val(:)
    real(kind=dp) :: ext(3), emax
    integer :: e, q, n, i, j, c, dirs(3), nsub, nsub0, g, ng, jbest, t

    ! Elements ordered by set
    allocate(ptr(cnt + 1), ord(ne), fill(cnt))
    ptr = 0
    do e = 1, ne
       ptr(lab(e) + 1) = ptr(lab(e) + 1) + 1
    end do
    ptr(1) = 1
    do q = 1, cnt
       ptr(q + 1) = ptr(q) + ptr(q + 1)
    end do
    fill = ptr(1:cnt)
    do e = 1, ne
       ord(fill(lab(e))) = e
       fill(lab(e)) = fill(lab(e)) + 1
    end do

    cnt_new = 0
    do q = 1, cnt
       n = ptr(q + 1) - ptr(q)
       associate (s => ord(ptr(q):ptr(q + 1) - 1))
         allocate(sub(n), ind(n), mem(n), val(n))
         sub = 1
         nsub = 1
         if (n .gt. 1) then
            do c = 1, 3
               ext(c) = maxval(cen(c, s)) - minval(cen(c, s))
            end do
            emax = maxval(ext)
            if (.not. emax .gt. 0.0_dp) then
               call neko_error('solid_amg: elements with the same centre')
            end if
            ! Directions, longest first
            dirs = [1, 2, 3]
            do i = 1, 2
               do j = i + 1, 3
                  if (ext(dirs(j)) .gt. ext(dirs(i))) then
                     t = dirs(i)
                     dirs(i) = dirs(j)
                     dirs(j) = t
                  end if
               end do
            end do
            do i = 1, 3
               c = dirs(i)
               if (ext(c) .lt. 0.5_dp * emax) exit
               nsub0 = nsub
               do g = 1, nsub0
                  ng = 0
                  do j = 1, n
                     if (sub(j) .eq. g) then
                        ng = ng + 1
                        mem(ng) = j
                        val(ng) = real(cen(c, s(j)), rp)
                     end if
                  end do
                  if (ng .lt. 2) cycle
                  call sort(val(1:ng), ind(1:ng), ng)
                  jbest = 0
                  do j = 1, ng - 1
                     if (val(j + 1) - val(j) .gt. 1.0e-8_dp * emax) then
                        if (jbest .eq. 0 .or. &
                             abs(2 * j - ng) .lt. abs(2 * jbest - ng)) then
                           jbest = j
                        end if
                     end if
                  end do
                  if (jbest .eq. 0) cycle
                  nsub = nsub + 1
                  do j = jbest + 1, ng
                     sub(mem(ind(j))) = nsub
                  end do
               end do
            end do
         end if
         do j = 1, n
            lab_new(s(j)) = cnt_new + sub(j)
         end do
         cnt_new = cnt_new + nsub
         deallocate(sub, ind, mem, val)
       end associate
    end do
  end subroutine bisect

  !> Bring the hierarchy in line with a new linearisation state: the
  !! rigid body modes in the current configuration, the diagonals and the
  !! eigenvalue estimates of the smoothed levels and the factor of the
  !! coarsest level.
  !! @details Must be called for every state at which the tangent is
  !! applied. A factor of an earlier state is not a safe approximation: a
  !! slender solid stiffens strongly in its lowest modes when it is loaded,
  !! the old factor then over-corrects these modes and the preconditioner
  !! is no longer positive definite.
  !! @param u Displacement of the linearisation state on the nodes.
  subroutine solid_amg_update(this, u)
    class(solid_amg_t), intent(inout), target :: this
    type(field_t), intent(in) :: u(3)
    integer :: l

    call this%geometry(u)
    call this%diagonal()
    do l = 1, this%nlvls - 1
       call this%power(l)
    end do
    call this%factor()
  end subroutine solid_amg_update

  !> Centres of the aggregates in the current configuration and the
  !! offsets that enter the transfers.
  subroutine solid_amg_geometry(this, u)
    class(solid_amg_t), intent(inout), target :: this
    type(field_t), intent(in) :: u(3)
    integer :: c, l, nl

    nl = this%Xh%lx * this%Xh%ly * this%Xh%lz
    associate (l1 => this%lvl(1))
      ! Current position of the nodes, centre of every element as the
      ! mean over its nodes, position relative to that centre
      do c = 1, 3
         call field_add3(this%g(c), this%ref(c), u(c), this%n)
      end do
      call vector_rzero(l1%cen)
      do c = 1, 3
         call reduce(l1%cen%x, l1%cen%x_d, this%g(c)%x, this%g(c)%x_d, &
              this%node(c), this%n)
      end do
      call vector_cmult(l1%cen, 1.0_rp / nl)
      do c = 1, 3
         call gather(this%rel(c)%x, this%rel(c)%x_d, l1%cen%x, l1%cen%x_d, &
              this%node(c), this%n)
         call field_sub2(this%g(c), this%rel(c), this%n)
         call field_copy(this%rel(c), this%g(c), this%n)
      end do
    end associate

    do l = 1, this%nlvls - 1
       associate (lv => this%lvl(l), lp => this%lvl(l + 1))
         ! Centre of a parent as the mean of the centres of its children
         call vector_rzero(lp%cen)
         call reduce(lp%cen%x, lp%cen%x_d, lv%cen%x, lv%cen%x_d, lv%map6, &
              3 * lv%na)
         call vector_col2(lp%cen, lp%icnt, 3 * lp%na)
         call gather(lv%off%x, lv%off%x_d, lp%cen%x, lp%cen%x_d, lv%map6, &
              3 * lv%na)
         call vector_cmult(lv%off, -1.0_rp, 3 * lv%na)
         call vector_add2(lv%off, lv%cen, 3 * lv%na)
         call gather(lv%ca%x, lv%ca%x_d, lv%off%x, lv%off%x_d, lv%perma, &
              3 * lv%na)
         call gather(lv%cb%x, lv%cb%x_d, lv%off%x, lv%off%x_d, lv%permb, &
              3 * lv%na)
       end associate
    end do
  end subroutine solid_amg_geometry

  !> Diagonal of every smoothed level.
  !! @details For mode j of an aggregate the energy, inside the elements
  !! of the aggregate, of the mode prolonged to the nodes. On the nodes of
  !! an element that prolonged mode is the rigid motion times the share of
  !! the node that belongs to the aggregate. The energy in the elements
  !! outside the aggregate is left out, since there the modes of several
  !! aggregates overlap; it is of the same kind and size, so the result is
  !! the true diagonal up to a factor of order one.
  subroutine solid_amg_diagonal(this)
    class(solid_amg_t), intent(inout), target :: this
    integer :: c, l, j, k

    do l = 1, this%nlvls - 1
       associate (lv => this%lvl(l), u => this%u, au => this%au, &
            g => this%g, n => this%n)
         call vector_rzero(lv%dinv)
         do j = 1, 6
            ! Mode j of all aggregates of the level, as rigid motion of
            ! every element at its nodes
            call vector_rzero(lv%d)
            call reduce(lv%d%x, lv%d%x_d, lv%one%x, lv%one%x_d, lv%slot(j), &
                 lv%na)
            if (l .gt. 1) then
               call this%to_children(l - 1, this%lvl(l - 1)%dn, lv%d)
               do k = l - 2, 1, -1
                  call this%to_children(k, this%lvl(k)%dn, this%lvl(k + 1)%dn)
               end do
               call this%rigid_at_nodes(u, this%lvl(1)%dn)
            else
               call this%rigid_at_nodes(u, lv%d)
            end if
            do c = 1, 3
               call field_col2(u(c), lv%frac, n)
            end do
            call this%bc_projector%apply(u(1)%x, u(2)%x, u(3)%x, n)

            ! Energy per element with the unassembled tangent
            call this%tangent%compute_vector(au(1)%x, au(2)%x, au(3)%x, &
                 u(1)%x, u(2)%x, u(3)%x, this%coef, this%msh, this%Xh)
            call field_col3(g(1), u(1), au(1), n)
            call field_addcol3(g(1), u(2), au(2), n)
            call field_addcol3(g(1), u(3), au(3), n)

            ! Sum over the elements of every aggregate
            call vector_rzero(this%lvl(1)%t1)
            call reduce(this%lvl(1)%t1%x, this%lvl(1)%t1%x_d, g(1)%x, &
                 g(1)%x_d, this%node(1), n)
            do k = 1, l - 1
               call vector_rzero(this%lvl(k + 1)%t1)
               call reduce(this%lvl(k + 1)%t1%x, this%lvl(k + 1)%t1%x_d, &
                    this%lvl(k)%t1%x, this%lvl(k)%t1%x_d, this%lvl(k)%map6, &
                    this%lvl(k)%na)
            end do
            call reduce(lv%dinv%x, lv%dinv%x_d, lv%t1%x, lv%t1%x_d, &
                 lv%slot(j), lv%na)
         end do
         call vector_invcol1(lv%dinv, 6 * lv%na)
       end associate
    end do
  end subroutine solid_amg_diagonal

  !> Dense operator of the coarsest level over all ranks and its Cholesky
  !! factor.
  subroutine solid_amg_factor(this)
    class(solid_amg_t), intent(inout), target :: this
    integer :: j, jl, m, info, ierr, i

    associate (lv => this%lvl(this%nlvls), ng => this%n_glb)
      m = 6 * lv%na
      do j = 1, ng
         ! Unit vector j, which lives on one rank
         jl = j - this%offset
         call vector_rzero(lv%d)
         if (jl .ge. 1 .and. jl .le. m) then
            lv%d%x = 0.0_rp
            lv%d%x(jl) = 1.0_rp
            call lv%d%copy_from(HOST_TO_DEVICE, .true.)
         end if
         call this%matvec(this%nlvls, lv%w, lv%d)
         call lv%w%copy_from(DEVICE_TO_HOST, .true.)
         this%y = 0.0_dp
         do i = 1, m
            this%y(this%offset + i) = real(lv%w%x(i), dp)
         end do
         call MPI_Allreduce(MPI_IN_PLACE, this%y, ng, MPI_DOUBLE_PRECISION, &
              MPI_SUM, NEKO_COMM, ierr)
         this%E(:, j) = this%y
      end do
      this%E = 0.5_dp * (this%E + transpose(this%E))
      call dpotrf('U', ng, this%E, ng, info)
      if (info .ne. 0) then
         call neko_error('solid_amg: the tangent is not positive definite ' // &
              'on the coarsest level')
      end if
    end associate
  end subroutine solid_amg_factor

  !> Coarse correction for a residual on the nodes.
  !! @param z The correction.
  !! @param r The residual, assembled and with the boundary conditions.
  subroutine solid_amg_solve(this, z, r)
    class(solid_amg_t), intent(inout), target :: this
    type(field_t), intent(inout) :: z(3)
    type(field_t), intent(in) :: r(3)

    call this%from_nodes(this%lvl(1)%b, r)
    call this%cycle(1)
    call this%to_nodes(z, this%lvl(1)%x)
  end subroutine solid_amg_solve

  !> Solve approximately on a level: x from b, starting from zero.
  recursive subroutine solid_amg_cycle(this, l)
    class(solid_amg_t), intent(inout), target :: this
    integer, intent(in) :: l
    integer :: i, m

    if (l .eq. this%nlvls) then
       call this%dense_solve()
       return
    end if

    associate (lv => this%lvl(l), lp => this%lvl(l + 1))
      m = 6 * lv%na
      call vector_rzero(lv%x)
      call vector_copy(lv%r, lv%b, m)
      call this%cheby(l, .true.)
      do i = 1, this%cycles
         call this%from_children(l, lp%b, lv%r)
         call this%cycle(l + 1)
         call this%to_children(l, lv%t1, lp%x)
         call vector_add2(lv%x, lv%t1, m)
         call this%matvec(l, lv%w, lv%t1)
         call vector_sub2(lv%r, lv%w, m)
      end do
      call this%cheby(l, .false.)
    end associate
  end subroutine solid_amg_cycle

  !> Chebyshev iterations on a level, accelerated by the diagonal.
  !! @details On entry x is the current iterate and r its residual. On
  !! exit x is the new iterate; r is its residual if `residual` is set,
  !! otherwise the last update of r is skipped and r is not valid.
  subroutine solid_amg_cheby(this, l, residual)
    class(solid_amg_t), intent(inout), target :: this
    integer, intent(in) :: l
    logical, intent(in) :: residual
    real(kind=rp) :: sig, rho, rho_new
    integer :: i, m

    associate (lv => this%lvl(l), its => this%smoother_its)
      m = 6 * lv%na
      sig = lv%tha / lv%dlt
      rho = 1.0_rp / sig
      call vector_col3(lv%d, lv%dinv, lv%r, m)
      call vector_cmult(lv%d, 1.0_rp / lv%tha, m)
      do i = 1, its
         call vector_add2(lv%x, lv%d, m)
         if (i .eq. its .and. .not. residual) exit
         call this%matvec(l, lv%w, lv%d)
         call vector_sub2(lv%r, lv%w, m)
         if (i .eq. its) exit
         rho_new = 1.0_rp / (2.0_rp * sig - rho)
         call vector_cmult(lv%d, rho_new * rho, m)
         call vector_col3(lv%t1, lv%dinv, lv%r, m)
         call vector_add2s2(lv%d, lv%t1, 2.0_rp * rho_new / lv%dlt, m)
         rho = rho_new
      end do
    end associate
  end subroutine solid_amg_cheby

  !> Power iteration for the largest eigenvalue of the diagonally scaled
  !! operator of a level, which sets the Chebyshev interval. Restarts from
  !! the vector of the last call.
  subroutine solid_amg_power(this, l)
    class(solid_amg_t), intent(inout), target :: this
    integer, intent(in) :: l
    real(kind=rp) :: nrm, lam, rn
    integer :: i, its, m
    integer, allocatable :: fixed_seed(:), saved_seed(:)
    integer :: rnd_n
    character(len=LOG_SIZE) :: log_buf

    associate (lv => this%lvl(l))
      m = 6 * lv%na
      if (lv%ev_set) then
         its = this%power_its_refresh
      else
         its = this%power_its
         call random_seed(size = rnd_n)
         allocate(saved_seed(rnd_n), fixed_seed(rnd_n))
         fixed_seed = 3901
         call random_seed(get = saved_seed)
         call random_seed(put = fixed_seed)
         do i = 1, m
            call random_number(rn)
            lv%ev%x(i) = rn + 10.0_rp
         end do
         call random_seed(put = saved_seed)
         call lv%ev%copy_from(HOST_TO_DEVICE, .true.)
      end if

      do i = 1, its + 1
         call this%matvec(l, lv%w, lv%ev)
         call vector_col3(lv%t1, lv%dinv, lv%w, m)
         if (i .eq. its + 1) exit
         nrm = sqrt(vector_glsc2(lv%t1, lv%t1, m))
         call vector_copy(lv%ev, lv%t1, m)
         call vector_cmult(lv%ev, 1.0_rp / nrm, m)
      end do
      lam = vector_glsc2(lv%ev, lv%t1, m) / vector_glsc2(lv%ev, lv%ev, m)
      if (.not. lam .gt. 0.0_rp) then
         call neko_error('solid_amg: eigenvalue estimate is not positive')
      end if

      lv%tha = 0.5_rp * lam * (1.1_rp + 1.0_rp / this%smoother_ratio)
      lv%dlt = 0.5_rp * lam * (1.1_rp - 1.0_rp / this%smoother_ratio)

      if (.not. lv%ev_set) then
         write(log_buf, '(A,I0,A,ES12.5)') 'solid_amg: level ', l, &
              ' largest eigenvalue ', lam
         call neko_log%message(log_buf)
      end if
      lv%ev_set = .true.
    end associate
  end subroutine solid_amg_power

  !> Operator of a level: prolong to the nodes, apply the tangent,
  !! restrict.
  !! @param l The level.
  !! @param out, in Vectors of level l; they must not be the vectors `dn`
  !! and `up` of that level.
  subroutine solid_amg_matvec(this, l, out, in)
    class(solid_amg_t), intent(inout), target :: this
    integer, intent(in) :: l
    type(vector_t), intent(inout) :: out
    type(vector_t), intent(inout) :: in
    integer :: k, c

    if (l .gt. 1) then
       call this%to_children(l - 1, this%lvl(l - 1)%dn, in)
       do k = l - 2, 1, -1
          call this%to_children(k, this%lvl(k)%dn, this%lvl(k + 1)%dn)
       end do
       call this%to_nodes(this%u, this%lvl(1)%dn)
    else
       call this%to_nodes(this%u, in)
    end if

    call this%tangent%compute_vector(this%au(1)%x, this%au(2)%x, &
         this%au(3)%x, this%u(1)%x, this%u(2)%x, this%u(3)%x, this%coef, &
         this%msh, this%Xh)
    call this%gs%op(this%au(1)%x, this%au(2)%x, this%au(3)%x, &
         this%n, GS_OP_ADD)
    call this%bc_projector%apply(this%au(1)%x, this%au(2)%x, this%au(3)%x, &
         this%n)

    if (l .gt. 1) then
       call this%from_nodes(this%lvl(1)%up, this%au)
       do k = 1, l - 2
          call this%from_children(k, this%lvl(k + 1)%up, this%lvl(k)%up)
       end do
       call this%from_children(l - 1, out, this%lvl(l - 1)%up)
    else
       call this%from_nodes(out, this%au)
    end if
  end subroutine solid_amg_matvec

  !> Prolongation of level 1 to the nodes: the rigid motion of every
  !! element at its nodes, averaged over the elements that share a node,
  !! with the fixed-displacement conditions.
  !! @param f The vector field on the nodes; not one of the fields `g`.
  !! @param v Vector of level 1.
  subroutine solid_amg_to_nodes(this, f, v)
    class(solid_amg_t), intent(inout), target :: this
    type(field_t), intent(inout) :: f(3)
    type(vector_t), intent(in) :: v
    integer :: c

    call this%rigid_at_nodes(f, v)
    do c = 1, 3
       call this%gs%op(f(c), GS_OP_ADD)
       call field_col2(f(c), this%mult, this%n)
    end do
    call this%bc_projector%apply(f(1)%x, f(2)%x, f(3)%x, this%n)
  end subroutine solid_amg_to_nodes

  !> The rigid motion of every element at its nodes.
  !! @param f The vector field on the nodes; not one of the fields `g`.
  !! @param v Vector of level 1.
  subroutine solid_amg_rigid_at_nodes(this, f, v)
    class(solid_amg_t), intent(inout), target :: this
    type(field_t), intent(inout) :: f(3)
    type(vector_t), intent(in) :: v
    integer :: c, a, b
    integer, parameter :: nxt(3) = [2, 3, 1], prv(3) = [3, 1, 2]

    associate (g => this%g, rel => this%rel, n => this%n)
      ! g(c) is the rotation about c at the nodes
      do c = 1, 3
         call gather(f(c)%x, f(c)%x_d, v%x, v%x_d, this%node(c), n)
         call gather(g(c)%x, g(c)%x_d, v%x, v%x_d, this%node(3 + c), n)
      end do
      ! u_c = a_c + omega_a rel_b - omega_b rel_a, with (c, a, b) cyclic
      do c = 1, 3
         a = nxt(c)
         b = prv(c)
         call field_addcol3(f(c), g(a), rel(b), n)
         call field_subcol3(f(c), g(b), rel(a), n)
      end do
    end associate
  end subroutine solid_amg_rigid_at_nodes

  !> Restriction of the nodes to level 1, the transpose of `to_nodes`:
  !! force and moment about its centre on every element.
  !! @param v Vector of level 1.
  !! @param f An assembled vector field on the nodes; not one of the
  !! fields `g` and `u`.
  subroutine solid_amg_from_nodes(this, v, f)
    class(solid_amg_t), intent(inout), target :: this
    type(vector_t), intent(inout) :: v
    type(field_t), intent(in) :: f(3)
    integer :: c, a, b
    integer, parameter :: nxt(3) = [2, 3, 1], prv(3) = [3, 1, 2]

    associate (g => this%g, rel => this%rel, n => this%n)
      do c = 1, 3
         call field_col3(g(c), f(c), this%mult, n)
      end do
      call this%bc_projector%apply(g(1)%x, g(2)%x, g(3)%x, n)
      call vector_rzero(v)
      do c = 1, 3
         call reduce(v%x, v%x_d, g(c)%x, g(c)%x_d, this%node(c), n)
      end do
      ! m_c = rel_a f_b - rel_b f_a, with (c, a, b) cyclic
      do c = 1, 3
         a = nxt(c)
         b = prv(c)
         call field_col3(this%u(1), rel(a), g(b), n)
         call field_subcol3(this%u(1), rel(b), g(a), n)
         call reduce(v%x, v%x_d, this%u(1)%x, this%u(1)%x_d, &
              this%node(3 + c), n)
      end do
    end associate
  end subroutine solid_amg_from_nodes

  !> Prolongation of level l + 1 to level l: the rigid motion of the
  !! parent at the centres of its children.
  !! @param l The level of the children.
  !! @param child Vector of level l; not the vector `t2` of that level.
  !! @param parent Vector of level l + 1.
  subroutine solid_amg_to_children(this, l, child, parent)
    class(solid_amg_t), intent(inout), target :: this
    integer, intent(in) :: l
    type(vector_t), intent(inout) :: child
    type(vector_t), intent(in) :: parent
    integer :: m3

    associate (lv => this%lvl(l))
      m3 = 3 * lv%na
      call gather(child%x, child%x_d, parent%x, parent%x_d, lv%map6, 2 * m3)
      call gather(lv%t2%x, lv%t2%x_d, parent%x, parent%x_d, lv%mapa, m3)
      call vector_addcol3(child, lv%ca, lv%t2, m3)
      call gather(lv%t2%x, lv%t2%x_d, parent%x, parent%x_d, lv%mapb, m3)
      call vector_subcol3(child, lv%cb, lv%t2, m3)
    end associate
  end subroutine solid_amg_to_children

  !> Restriction of level l to level l + 1, the transpose of
  !! `to_children`: sum of the forces and of the moments about the centre
  !! of the parent.
  !! @param l The level of the children.
  !! @param parent Vector of level l + 1.
  !! @param child Vector of level l; not the vector `t2` of that level.
  subroutine solid_amg_from_children(this, l, parent, child)
    class(solid_amg_t), intent(inout), target :: this
    integer, intent(in) :: l
    type(vector_t), intent(inout) :: parent
    type(vector_t), intent(in) :: child
    integer :: m3

    associate (lv => this%lvl(l))
      m3 = 3 * lv%na
      call vector_rzero(parent)
      call reduce(parent%x, parent%x_d, child%x, child%x_d, lv%map6, 2 * m3)
      call vector_col3(lv%t2, lv%ca, child, m3)
      call reduce(parent%x, parent%x_d, lv%t2%x, lv%t2%x_d, lv%mapa, m3)
      call vector_col3(lv%t2, lv%cb, child, m3)
      call vector_cmult(lv%t2, -1.0_rp, m3)
      call reduce(parent%x, parent%x_d, lv%t2%x, lv%t2%x_d, lv%mapb, m3)
    end associate
  end subroutine solid_amg_from_children

  !> Solve on the coarsest level with the Cholesky factor: the right hand
  !! sides of all ranks are collected, every rank solves and keeps its part.
  subroutine solid_amg_dense_solve(this)
    class(solid_amg_t), intent(inout), target :: this
    integer :: i, m, info, ierr

    associate (lv => this%lvl(this%nlvls), ng => this%n_glb)
      m = 6 * lv%na
      call lv%b%copy_from(DEVICE_TO_HOST, .true.)
      this%y = 0.0_dp
      do i = 1, m
         this%y(this%offset + i) = real(lv%b%x(i), dp)
      end do
      call MPI_Allreduce(MPI_IN_PLACE, this%y, ng, MPI_DOUBLE_PRECISION, &
           MPI_SUM, NEKO_COMM, ierr)
      call dpotrs('U', ng, 1, this%E, ng, this%y, ng, info)
      if (info .ne. 0) call neko_error('solid_amg: dpotrs failed')
      do i = 1, m
         lv%x%x(i) = real(this%y(this%offset + i), rp)
      end do
      call lv%x%copy_from(HOST_TO_DEVICE, .true.)
    end associate
  end subroutine solid_amg_dense_solve

  !> a(i) = b(map(i)) for the first m entries of the map.
  subroutine gather(a, a_d, b, b_d, map, m)
    real(kind=rp), intent(inout) :: a(*)
    type(c_ptr), intent(inout) :: a_d
    real(kind=rp), intent(in) :: b(*)
    type(c_ptr), intent(in) :: b_d
    type(solid_amg_map_t), intent(in) :: map
    integer, intent(in) :: m
    integer :: i

    if (m .lt. 1) return
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_masked_gather_copy_0(a_d, b_d, map%i_d, m, m)
    else
       do i = 1, m
          a(i) = b(map%i(i))
       end do
    end if
  end subroutine gather

  !> a(map(i)) = a(map(i)) + b(i) for the first m entries of the map.
  subroutine reduce(a, a_d, b, b_d, map, m)
    real(kind=rp), intent(inout) :: a(*)
    type(c_ptr), intent(inout) :: a_d
    real(kind=rp), intent(in) :: b(*)
    type(c_ptr), intent(in) :: b_d
    type(solid_amg_map_t), intent(in) :: map
    integer, intent(in) :: m
    integer :: i

    if (m .lt. 1) return
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_masked_atomic_reduction_0(a_d, b_d, map%i_d, m, m)
    else
       do i = 1, m
          a(map%i(i)) = a(map%i(i)) + b(i)
       end do
    end if
  end subroutine reduce

  !> Allocate an index map of length n.
  subroutine solid_amg_map_init(this, n)
    class(solid_amg_map_t), intent(inout) :: this
    integer, intent(in) :: n

    call this%free()
    this%n = n
    allocate(this%i(0:n))
    this%i = 0
    this%i(0) = n
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_map(this%i, this%i_d, n + 1)
    end if
  end subroutine solid_amg_map_init

  !> Copy an index map to the device.
  subroutine solid_amg_map_sync(this)
    class(solid_amg_map_t), intent(inout) :: this

    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(this%i, this%i_d, this%n + 1, HOST_TO_DEVICE, &
            sync = .true.)
    end if
  end subroutine solid_amg_map_sync

  !> Free an index map.
  subroutine solid_amg_map_free(this)
    class(solid_amg_map_t), intent(inout) :: this

    if (allocated(this%i)) then
       if (c_associated(this%i_d)) call device_unmap(this%i, this%i_d)
       deallocate(this%i)
    end if
    this%n = 0
  end subroutine solid_amg_map_free

  !> Free the hierarchy.
  subroutine solid_amg_free(this)
    class(solid_amg_t), intent(inout) :: this
    integer :: l, c

    if (allocated(this%lvl)) then
       do l = 1, size(this%lvl)
          associate (lv => this%lvl(l))
            call lv%x%free()
            call lv%b%free()
            call lv%r%free()
            call lv%d%free()
            call lv%w%free()
            call lv%dinv%free()
            call lv%ev%free()
            call lv%dn%free()
            call lv%up%free()
            call lv%t1%free()
            call lv%t2%free()
            call lv%cen%free()
            call lv%off%free()
            call lv%ca%free()
            call lv%cb%free()
            call lv%icnt%free()
            call lv%map6%free()
            call lv%mapa%free()
            call lv%mapb%free()
            call lv%perma%free()
            call lv%permb%free()
            do c = 1, 6
               call lv%slot(c)%free()
            end do
            call lv%one%free()
            call lv%frac%free()
          end associate
       end do
       deallocate(this%lvl)
    end if
    do c = 1, 6
       call this%node(c)%free()
    end do
    do c = 1, 3
       call this%ref(c)%free()
       call this%rel(c)%free()
       call this%u(c)%free()
       call this%au(c)%free()
       call this%g(c)%free()
    end do
    if (allocated(this%E)) deallocate(this%E)
    if (allocated(this%y)) deallocate(this%y)

    nullify(this%msh, this%Xh, this%dm, this%gs, this%coef, &
         this%bc_projector, this%tangent, this%mult)
    this%nlvls = 0
    this%n_glb = 0
    this%offset = 0
  end subroutine solid_amg_free

end module solid_amg
