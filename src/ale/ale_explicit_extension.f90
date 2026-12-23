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
! LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY
! WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
! POSSIBILITY OF SUCH DAMAGE.
!
!> Explicit extension of the motion of the moving boundary into the fluid
!! mesh, without a solve.
!!
!! Every mesh node has a foot: the nearest node of the moving boundary on
!! the undeformed mesh. The node follows the rigid motion of its foot,
!! weighted with a blend that is one on the moving boundary and zero on
!! the fixed boundaries,
!! \f[ X = x_0 + \phi \, [ u_f + (R_f - I)(x_0 - f_0) ], \f]
!! with \f$ x_0 \f$ the undeformed position of the node, \f$ f_0 \f$ the
!! undeformed position of its foot, \f$ u_f \f$ the displacement of the
!! foot and \f$ R_f \f$ the rotation of the boundary at the foot. The blend
!! is \f$ \phi = 1 - q \f$ (`linear`) or \f$ \phi = 1 - q^2 (3 - 2q) \f$
!! (`smooth`), \f$ q = d_m / (d_m + d_f) \f$, with the distances to the
!! nearest node of the moving and of the fixed boundaries on the undeformed
!! mesh. In a channel, `linear` squeezes all layers equally; `smooth` keeps
!! the layers at the walls, takes the motion in the middle and folds there
!! when the wall moves in by 2/3 of the gap. Translation and rotation carry the
!! same weight, so a rigid motion of the whole boundary moves a node to
!! the same place whichever foot it has.
!!
!! The rotation at a boundary node is the average, weighted with the
!! undeformed face weights, of the rotation vectors of the faces that
!! share it; the rotation vector of a face node is the smallest rotation
!! that takes the undeformed unit normal to the present one. It is sent
!! to the feet as \f$ a = \sin\theta \, k \f$ and
!! \f$ c = \sqrt{1 - \cos\theta} \, k \f$, for which
!! \f$ (R - I) r = a \times r + c \, (c \cdot r) - |c|^2 r \f$.
!!
!! The extension gives positions. The mesh velocity it returns is the one
!! for which the time scheme of the mesh, written as
!! \f$ x^{n+1} = x_h + c_0 w^{n+1} \f$, moves the mesh to them. `set_base`
!! takes \f$ x_h \f$ and \f$ c_0 \f$ once per time step.
!!
!! Device: all operations on the nodes use the device routines of Neko.
!! The values of the boundary nodes (as many as there are nodes on the
!! moving boundary) are computed on the host and copied to the device in
!! every evaluation.
module ale_explicit_extension
  use num_types, only : rp, dp
  use field, only : field_t
  use vector, only : vector_t
  use dofmap, only : dofmap_t
  use gather_scatter, only : gs_t, GS_OP_ADD, GS_OP_MIN, GS_OP_MAX
  use zero_dirichlet, only : zero_dirichlet_t
  use tuple, only : tuple_i4_t
  use utils, only : neko_error
  use logger, only : neko_log, LOG_SIZE
  use math, only : sub3, cmult, rzero, glmin, glmax
  use comm, only : NEKO_COMM, MPI_REAL_PRECISION, pe_rank, pe_size
  use mpi_f08, only : MPI_Allgather, MPI_Allgatherv, MPI_Alltoall, &
       MPI_Allreduce, MPI_Isend, MPI_Irecv, MPI_Recv, MPI_Waitall, &
       MPI_Request, MPI_INTEGER, MPI_STATUS_IGNORE, MPI_STATUSES_IGNORE, &
       MPI_SUM, MPI_Wtime
  use neko_config, only : NEKO_BCKND_DEVICE
  use device, only : device_map, device_unmap, device_memcpy, &
       HOST_TO_DEVICE, DEVICE_TO_HOST
  use device_math, only : device_masked_gather_copy_0, &
       device_masked_scatter_copy_0, device_rzero, device_sub3, &
       device_cmult, device_col2, device_add2, device_vcross, &
       device_vdot3, device_addcol3, device_subcol3
  use, intrinsic :: iso_c_binding, only : c_ptr, c_null_ptr, c_associated
  implicit none
  private

  !> Points in one leaf of the search tree.
  integer, parameter :: TREE_LEAF = 8
  !> Tag of the messages between ranks.
  integer, parameter :: FOOT_TAG = 7391

  !> Binary tree over a set of points for nearest point searches. Node k
  !! has the children 2k and 2k + 1; all leaves are on the last level.
  type :: point_tree_t
     !> Number of points and of tree nodes.
     integer :: m = 0, n_node = 0
     !> The points, reordered, and their indices in the original order.
     real(kind=rp), allocatable :: p(:, :)
     integer, allocatable :: id(:)
     !> Range of points and bounding box (min, max) of each tree node.
     integer, allocatable :: lo(:), hi(:)
     real(kind=rp), allocatable :: box(:, :)
   contains
     procedure, pass(this) :: init => point_tree_init
     procedure, pass(this) :: nearest => point_tree_nearest
     procedure, pass(this) :: pick => point_tree_pick
  end type point_tree_t

  !> Values sent to or received from one rank.
  type :: foot_buffer_t
     real(kind=rp), allocatable :: d(:)
  end type foot_buffer_t

  !> Positions requested from one rank.
  type :: position_buffer_t
     integer, allocatable :: d(:)
  end type position_buffer_t

  type, public :: ale_explicit_extension_t
     !> Rotate the fibre between a node and its foot with the boundary.
     logical :: rotation = .true.
     !> Blend linear in the distance, otherwise smooth.
     logical :: linear_blend = .false.
     !> Values carried by a foot: displacement, and a and c if `rotation`.
     integer :: n_comp = 3
     type(dofmap_t), pointer :: dof => null()
     type(gs_t), pointer :: gs_h => null()
     !> Nodes of the moving boundary, with the count in element 0.
     integer, pointer :: msk(:) => null()
     type(c_ptr) :: msk_d = c_null_ptr
     !> Blend, offset of the node from its foot and position of the node,
     !! all on the undeformed mesh.
     type(field_t) :: phi, r0(3), x0(3)
     !> (x0 - xh) / c0 and c0 of the present time step.
     type(field_t) :: base(3)
     real(kind=rp) :: c0 = 0.0_rp
     !> Work fields.
     type(field_t) :: wk(6)
     !> Index of the foot of every node in the table of feet, with the
     !! number of nodes in element 0.
     integer, allocatable :: foot(:)
     type(c_ptr) :: foot_d = c_null_ptr
     !> Table of the distinct feet of the nodes of this rank,
     !! (component, foot), and its components on the device.
     integer :: n_feet = 0
     real(kind=rp), allocatable :: table(:, :)
     type(vector_t) :: table_dev(9)
     !> Values on the moving boundary nodes of this rank, in the order of
     !! the mask: undeformed position, xh, present position, the values a
     !! foot carries, face weights summed over the faces of a node.
     real(kind=rp), allocatable :: x0_m(:, :), xh_m(:, :), p_m(:, :)
     real(kind=rp), allocatable :: val_m(:, :), wsum_m(:)
     !> Buffer of the size of the mask, mapped to the device.
     type(vector_t) :: buf_m
     !> Faces of the moving boundary: position of their nodes in the mask,
     !! unit normal and weight on the undeformed mesh, facet number.
     integer, allocatable :: face_pos(:, :, :), face_id(:)
     real(kind=rp), allocatable :: face_n0(:, :, :, :), face_w0(:, :, :)
     !> Feet on this rank: first index in the table and position in the
     !! mask.
     integer :: own_first = 0
     integer, allocatable :: own_pos(:)
     !> Feet on other ranks: rank, first index in the table and count.
     integer, allocatable :: recv_rank(:), recv_first(:), recv_cnt(:)
     type(foot_buffer_t), allocatable :: recv_buf(:)
     !> Feet other ranks need from this one: rank, positions in the mask
     !! (send_pos(send_first(i):send_first(i + 1) - 1) for rank i).
     integer, allocatable :: send_rank(:), send_first(:), send_pos(:)
     type(foot_buffer_t), allocatable :: send_buf(:)
     type(MPI_Request), allocatable :: req(:)
   contains
     procedure, pass(this) :: init => ale_explicit_extension_init
     procedure, pass(this) :: free => ale_explicit_extension_free
     procedure, pass(this) :: set_base => ale_explicit_extension_set_base
     procedure, pass(this) :: compute => ale_explicit_extension_compute
     procedure, pass(this), private :: find_feet => &
          ale_explicit_extension_find_feet
     procedure, pass(this), private :: init_exchange => &
          ale_explicit_extension_init_exchange
     procedure, pass(this), private :: init_faces => &
          ale_explicit_extension_init_faces
     procedure, pass(this), private :: face_normal => &
          ale_explicit_extension_face_normal
     procedure, pass(this), private :: interface_values => &
          ale_explicit_extension_interface_values
     procedure, pass(this), private :: interface_sum => &
          ale_explicit_extension_interface_sum
     procedure, pass(this), private :: interface_rotation => &
          ale_explicit_extension_interface_rotation
     procedure, pass(this), private :: exchange => &
          ale_explicit_extension_exchange
     procedure, pass(this), private :: nodes_cpu => &
          ale_explicit_extension_nodes_cpu
     procedure, pass(this), private :: nodes_device => &
          ale_explicit_extension_nodes_device
  end type ale_explicit_extension_t

contains

  !> Constructor. Must be called before the mesh has moved.
  !! @param gs_h Gather-scatter of the fluid mesh.
  !! @param bc_moving The moving boundary.
  !! @param bc_fixed The fixed boundaries.
  !! @param rotation Rotate the fibres with the boundary.
  !! @param blend `linear` or `smooth`.
  subroutine ale_explicit_extension_init(this, gs_h, bc_moving, bc_fixed, &
       rotation, blend)
    class(ale_explicit_extension_t), intent(inout) :: this
    type(gs_t), intent(inout), target :: gs_h
    type(zero_dirichlet_t), intent(inout), target :: bc_moving
    type(zero_dirichlet_t), intent(inout) :: bc_fixed
    logical, intent(in) :: rotation
    character(len=*), intent(in) :: blend
    integer, allocatable :: gid(:), first(:)
    integer :: i, c, n, m
    real(kind=dp) :: t0
    character(len=LOG_SIZE) :: log_buf

    call this%free()
    t0 = MPI_Wtime()
    this%rotation = rotation
    this%n_comp = merge(9, 3, rotation)
    select case (blend)
    case ('linear')
       this%linear_blend = .true.
    case ('smooth')
       this%linear_blend = .false.
    case default
       call neko_error("ale_explicit_extension: ale.extension.blend must " // &
            "be linear or smooth, got " // blend)
    end select
    this%gs_h => gs_h
    this%dof => gs_h%dofmap
    this%msk => bc_moving%msk
    this%msk_d = bc_moving%msk_d
    if (this%dof%msh%gdim .ne. 3) then
       call neko_error("ale_explicit_extension: the mesh must be 3D")
    end if
    n = this%dof%size()
    m = this%msk(0)

    call this%phi%init(this%dof, 'ale_expl_phi')
    do c = 1, 3
       call this%r0(c)%init(this%dof, 'ale_expl_r0')
       call this%x0(c)%init(this%dof, 'ale_expl_x0')
       call this%base(c)%init(this%dof, 'ale_expl_base')
    end do
    do c = 1, 6
       call this%wk(c)%init(this%dof, 'ale_expl_wk')
    end do
    do i = 1, n
       this%x0(1)%x(i, 1, 1, 1) = this%dof%x%x(i, 1, 1, 1)
       this%x0(2)%x(i, 1, 1, 1) = this%dof%y%x(i, 1, 1, 1)
       this%x0(3)%x(i, 1, 1, 1) = this%dof%z%x(i, 1, 1, 1)
    end do

    allocate(this%x0_m(3, m), this%xh_m(3, m), this%p_m(3, m))
    allocate(this%val_m(this%n_comp, m), this%wsum_m(m))
    call this%buf_m%init(max(m, 1))
    do i = 1, m
       do c = 1, 3
          this%x0_m(c, i) = this%x0(c)%x(this%msk(i), 1, 1, 1)
       end do
    end do

    allocate(gid(n), first(0:pe_size))
    call this%find_feet(bc_fixed, gid, first)
    call this%init_exchange(gid, first)
    deallocate(gid, first)

    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(this%phi%x, this%phi%x_d, n, HOST_TO_DEVICE, &
            sync = .true.)
       do c = 1, 3
          call device_memcpy(this%r0(c)%x, this%r0(c)%x_d, n, &
               HOST_TO_DEVICE, sync = .true.)
          call device_memcpy(this%x0(c)%x, this%x0(c)%x_d, n, &
               HOST_TO_DEVICE, sync = .true.)
       end do
       call device_map(this%foot, this%foot_d, n + 1)
       call device_memcpy(this%foot, this%foot_d, n + 1, HOST_TO_DEVICE, &
            sync = .true.)
       do c = 1, this%n_comp
          call this%table_dev(c)%init(max(this%n_feet, 1))
       end do
    end if

    if (this%rotation) call this%init_faces(bc_moving)

    write(log_buf, '(A,F10.3)') 'Explicit mesh extension set-up (s) : ', &
         MPI_Wtime() - t0
    call neko_log%message(log_buf)
  end subroutine ale_explicit_extension_init

  !> Destructor.
  subroutine ale_explicit_extension_free(this)
    class(ale_explicit_extension_t), intent(inout) :: this
    integer :: c

    call this%phi%free()
    do c = 1, 3
       call this%r0(c)%free()
       call this%x0(c)%free()
       call this%base(c)%free()
    end do
    do c = 1, 6
       call this%wk(c)%free()
    end do
    do c = 1, 9
       call this%table_dev(c)%free()
    end do
    call this%buf_m%free()
    if (c_associated(this%foot_d)) then
       call device_unmap(this%foot, this%foot_d)
    end if
    if (allocated(this%foot)) deallocate(this%foot)
    if (allocated(this%table)) deallocate(this%table)
    if (allocated(this%x0_m)) deallocate(this%x0_m)
    if (allocated(this%xh_m)) deallocate(this%xh_m)
    if (allocated(this%p_m)) deallocate(this%p_m)
    if (allocated(this%val_m)) deallocate(this%val_m)
    if (allocated(this%wsum_m)) deallocate(this%wsum_m)
    if (allocated(this%face_pos)) deallocate(this%face_pos)
    if (allocated(this%face_id)) deallocate(this%face_id)
    if (allocated(this%face_n0)) deallocate(this%face_n0)
    if (allocated(this%face_w0)) deallocate(this%face_w0)
    if (allocated(this%own_pos)) deallocate(this%own_pos)
    if (allocated(this%recv_rank)) deallocate(this%recv_rank)
    if (allocated(this%recv_first)) deallocate(this%recv_first)
    if (allocated(this%recv_cnt)) deallocate(this%recv_cnt)
    if (allocated(this%recv_buf)) deallocate(this%recv_buf)
    if (allocated(this%send_rank)) deallocate(this%send_rank)
    if (allocated(this%send_first)) deallocate(this%send_first)
    if (allocated(this%send_pos)) deallocate(this%send_pos)
    if (allocated(this%send_buf)) deallocate(this%send_buf)
    if (allocated(this%req)) deallocate(this%req)
    this%n_feet = 0
    this%own_first = 0
    this%c0 = 0.0_rp
    this%msk_d = c_null_ptr
    nullify(this%dof)
    nullify(this%gs_h)
    nullify(this%msk)
  end subroutine ale_explicit_extension_free

  !> Foot, offset from it and blend of every node, on the undeformed mesh.
  !! @param bc_fixed The fixed boundaries.
  !! @param gid Index of the foot of every node in the list of the moving
  !! boundary nodes of all ranks.
  !! @param first The nodes of rank q are first(q) + 1 to first(q + 1) of
  !! that list.
  subroutine ale_explicit_extension_find_feet(this, bc_fixed, gid, first)
    class(ale_explicit_extension_t), intent(inout) :: this
    type(zero_dirichlet_t), intent(in) :: bc_fixed
    integer, intent(inout) :: gid(:)
    integer, intent(inout) :: first(0:)
    type(point_tree_t) :: moving, fixed
    real(kind=rp), allocatable :: pts(:, :)
    integer, allocatable :: first_fixed(:)
    real(kind=rp) :: x(3), r(3), d_m, d_f, q, tol, tol_len, len
    real(kind=rp) :: dmin, dmax
    integer :: i, c, n

    n = this%dof%size()

    ! Length for the tolerances: the largest extent of the mesh
    len = 0.0_rp
    do c = 1, 3
       len = max(len, glmax(this%x0(c)%x, n) - glmin(this%x0(c)%x, n))
    end do
    tol_len = sqrt(epsilon(1.0_rp)) * 1e-2_rp * len

    call gather_points(this%dof, this%msk, pts, first)
    if (size(pts, 2) .eq. 0) then
       call neko_error("ale_explicit_extension: the moving boundary " // &
            "has no nodes")
    end if
    call moving%init(pts)
    deallocate(pts)
    allocate(first_fixed(0:pe_size))
    call gather_points(this%dof, bc_fixed%msk, pts, first_fixed)
    call fixed%init(pts)
    deallocate(pts, first_fixed)

    do i = 1, n
       do c = 1, 3
          x(c) = this%x0(c)%x(i, 1, 1, 1)
       end do
       ! Nearest node of the moving boundary. Among the nodes at the
       ! smallest distance the one with the smallest offset, component by
       ! component, so that all copies of a node get the same foot.
       d_m = sqrt(moving%nearest(x))
       tol = sqrt(epsilon(1.0_rp)) * d_m + tol_len
       call moving%pick(x, d_m, tol, first(pe_rank) + 1, &
            first(pe_rank + 1), r, gid(i))
       do c = 1, 3
          this%r0(c)%x(i, 1, 1, 1) = r(c)
       end do
       ! Blend: 1 on the moving boundary, 0 on the fixed boundaries, which
       ! win at a node on both. Without fixed boundaries the distance to
       ! them is infinite and the blend is 1.
       if (fixed%m .eq. 0) then
          this%phi%x(i, 1, 1, 1) = 1.0_rp
       else
          d_f = sqrt(fixed%nearest(x))
          if (d_f .le. tol_len) then
             this%phi%x(i, 1, 1, 1) = 0.0_rp
          else
             q = d_m / (d_m + d_f)
             if (this%linear_blend) then
                this%phi%x(i, 1, 1, 1) = 1.0_rp - q
             else
                this%phi%x(i, 1, 1, 1) = 1.0_rp - q * q * (3.0_rp - 2.0_rp * q)
             end if
          end if
       end if
    end do

    ! All copies of a node must have the same blend and the same offset,
    ! otherwise the mesh would tear
    call copy_spread(this, this%phi, dmin, dmax)
    if (dmax - dmin .gt. sqrt(epsilon(1.0_rp))) then
       call neko_error("ale_explicit_extension: the blend differs " // &
            "between the copies of a node. Is the moving boundary periodic?")
    end if
    do c = 1, 3
       call copy_spread(this, this%r0(c), dmin, dmax)
       if (dmax - dmin .gt. 10.0_rp * tol_len) then
          call neko_error("ale_explicit_extension: the foot differs " // &
               "between the copies of a node. Is the moving boundary " // &
               "periodic?")
       end if
    end do
  end subroutine ale_explicit_extension_find_feet

  !> Largest difference between the copies of a node of a host field:
  !! smallest and largest value of (max over copies) - (min over copies).
  subroutine copy_spread(this, f, dmin, dmax)
    class(ale_explicit_extension_t), intent(inout) :: this
    type(field_t), intent(in) :: f
    real(kind=rp), intent(out) :: dmin, dmax
    integer :: i, n

    n = this%dof%size()
    do i = 1, n
       this%wk(1)%x(i, 1, 1, 1) = f%x(i, 1, 1, 1)
       this%wk(2)%x(i, 1, 1, 1) = f%x(i, 1, 1, 1)
    end do
    call host_gs(this, this%wk(1), GS_OP_MIN)
    call host_gs(this, this%wk(2), GS_OP_MAX)
    do i = 1, n
       this%wk(2)%x(i, 1, 1, 1) = this%wk(2)%x(i, 1, 1, 1) - &
            this%wk(1)%x(i, 1, 1, 1)
    end do
    dmin = glmin(this%wk(2)%x, n)
    dmax = glmax(this%wk(2)%x, n)
  end subroutine copy_spread

  !> Gather-scatter operation on the host values of a field.
  subroutine host_gs(this, f, op)
    class(ale_explicit_extension_t), intent(inout) :: this
    type(field_t), intent(inout) :: f
    integer, intent(in) :: op
    integer :: n

    n = this%dof%size()
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(f%x, f%x_d, n, HOST_TO_DEVICE, sync = .true.)
    end if
    call this%gs_h%op(f, op)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(f%x, f%x_d, n, DEVICE_TO_HOST, sync = .true.)
    end if
  end subroutine host_gs

  !> Coordinates of the nodes of a mask on all ranks, in rank order.
  !! @param pts The coordinates, (3, number of nodes on all ranks).
  !! @param first The nodes of rank q are first(q) + 1 to first(q + 1).
  subroutine gather_points(dof, msk, pts, first)
    type(dofmap_t), intent(in) :: dof
    integer, intent(in) :: msk(0:)
    real(kind=rp), allocatable, intent(out) :: pts(:, :)
    integer, intent(inout) :: first(0:)
    real(kind=rp), allocatable :: loc(:, :)
    integer, allocatable :: cnt(:), dsp(:)
    integer :: i, m, ierr

    m = msk(0)
    allocate(loc(3, m), cnt(pe_size), dsp(pe_size))
    do i = 1, m
       loc(1, i) = dof%x%x(msk(i), 1, 1, 1)
       loc(2, i) = dof%y%x(msk(i), 1, 1, 1)
       loc(3, i) = dof%z%x(msk(i), 1, 1, 1)
    end do
    call MPI_Allgather(m, 1, MPI_INTEGER, cnt, 1, MPI_INTEGER, NEKO_COMM, &
         ierr)
    first(0) = 0
    do i = 1, pe_size
       first(i) = first(i - 1) + cnt(i)
    end do
    cnt = 3 * cnt
    dsp = 3 * first(0:pe_size - 1)
    allocate(pts(3, first(pe_size)))
    call MPI_Allgatherv(loc, 3 * m, MPI_REAL_PRECISION, pts, cnt, dsp, &
         MPI_REAL_PRECISION, NEKO_COMM, ierr)
  end subroutine gather_points

  !> Table of the distinct feet of the nodes of this rank and the lists
  !! for its exchange between the ranks.
  !! @param gid Index of the foot of every node in the list of the moving
  !! boundary nodes of all ranks.
  !! @param first The nodes of rank q are first(q) + 1 to first(q + 1) of
  !! that list.
  subroutine ale_explicit_extension_init_exchange(this, gid, first)
    class(ale_explicit_extension_t), intent(inout) :: this
    integer, intent(in) :: gid(:)
    integer, intent(in) :: first(0:)
    integer, allocatable :: num(:), n_need(:), n_serve(:)
    type(position_buffer_t), allocatable :: pos(:)
    type(MPI_Request), allocatable :: req(:)
    integer :: i, j, q, n, f, n_recv, n_send, ierr

    n = this%dof%size()

    ! Number the feet in the order of the list of all ranks, so that the
    ! feet of one rank are one range of the table
    allocate(num(first(pe_size)))
    num = 0
    do i = 1, n
       num(gid(i)) = 1
    end do
    this%n_feet = 0
    do j = 1, size(num)
       if (num(j) .eq. 1) then
          this%n_feet = this%n_feet + 1
          num(j) = this%n_feet
       end if
    end do
    allocate(this%foot(0:n))
    this%foot(0) = n
    do i = 1, n
       this%foot(i) = num(gid(i))
    end do
    allocate(this%table(this%n_comp, this%n_feet))

    ! Feet of every rank
    allocate(n_need(0:pe_size - 1), n_serve(0:pe_size - 1))
    do q = 0, pe_size - 1
       n_need(q) = count(num(first(q) + 1:first(q + 1)) .gt. 0)
    end do

    ! Feet on this rank
    allocate(this%own_pos(n_need(pe_rank)))
    this%own_first = sum(n_need(0:pe_rank - 1)) + 1
    f = 0
    do j = first(pe_rank) + 1, first(pe_rank + 1)
       if (num(j) .gt. 0) then
          f = f + 1
          this%own_pos(f) = j - first(pe_rank)
       end if
    end do

    ! Feet on other ranks
    n_need(pe_rank) = 0
    n_recv = count(n_need .gt. 0)
    allocate(this%recv_rank(n_recv), this%recv_first(n_recv))
    allocate(this%recv_cnt(n_recv), this%recv_buf(n_recv))
    i = 0
    f = 1
    do q = 0, pe_size - 1
       if (q .eq. pe_rank) f = f + size(this%own_pos)
       if (n_need(q) .eq. 0) cycle
       i = i + 1
       this%recv_rank(i) = q
       this%recv_first(i) = f
       this%recv_cnt(i) = n_need(q)
       allocate(this%recv_buf(i)%d(this%n_comp * n_need(q)))
       f = f + n_need(q)
    end do

    ! Tell the other ranks which of their boundary nodes are needed here
    call MPI_Alltoall(n_need, 1, MPI_INTEGER, n_serve, 1, MPI_INTEGER, &
         NEKO_COMM, ierr)
    n_send = count(n_serve .gt. 0)
    allocate(this%send_rank(n_send), this%send_first(n_send + 1))
    allocate(this%send_buf(n_send))
    allocate(this%send_pos(sum(n_serve)))
    allocate(req(n_recv), pos(n_recv))
    do i = 1, n_recv
       ! Positions of the needed nodes in the mask of their rank
       q = this%recv_rank(i)
       allocate(pos(i)%d(this%recv_cnt(i)))
       f = 0
       do j = first(q) + 1, first(q + 1)
          if (num(j) .gt. 0) then
             f = f + 1
             pos(i)%d(f) = j - first(q)
          end if
       end do
       call MPI_Isend(pos(i)%d, this%recv_cnt(i), MPI_INTEGER, q, &
            FOOT_TAG, NEKO_COMM, req(i), ierr)
    end do
    i = 0
    this%send_first(1) = 1
    do q = 0, pe_size - 1
       if (n_serve(q) .eq. 0) cycle
       i = i + 1
       this%send_rank(i) = q
       this%send_first(i + 1) = this%send_first(i) + n_serve(q)
       allocate(this%send_buf(i)%d(this%n_comp * n_serve(q)))
       call MPI_Recv(this%send_pos(this%send_first(i):this%send_first(i + 1) &
            - 1), n_serve(q), MPI_INTEGER, q, FOOT_TAG, NEKO_COMM, &
            MPI_STATUS_IGNORE, ierr)
    end do
    call MPI_Waitall(n_recv, req, MPI_STATUSES_IGNORE, ierr)
    allocate(this%req(n_recv + n_send))
  end subroutine ale_explicit_extension_init_exchange

  !> Faces of the moving boundary with their normals and weights on the
  !! undeformed mesh, and the weights summed at the boundary nodes.
  subroutine ale_explicit_extension_init_faces(this, bc_moving)
    class(ale_explicit_extension_t), intent(inout) :: this
    type(zero_dirichlet_t), intent(inout) :: bc_moving
    type(tuple_i4_t), pointer :: fp(:)
    integer, allocatable :: pos(:)
    integer :: i, k, e, f, lx, n, m, n_f, dir, da, db, ia, ib, idx(3)
    real(kind=rp) :: nd(3), nn

    lx = this%dof%Xh%lx
    n = this%dof%size()
    m = this%msk(0)
    n_f = bc_moving%marked_facet%size()
    fp => bc_moving%marked_facet%array()

    ! Position of a node in the mask
    allocate(pos(n))
    pos = 0
    do i = 1, m
       pos(this%msk(i)) = i
    end do

    allocate(this%face_pos(lx, lx, n_f), this%face_id(n_f))
    allocate(this%face_n0(3, lx, lx, n_f), this%face_w0(lx, lx, n_f))
    do i = 1, n_f
       f = fp(i)%x(1)
       e = fp(i)%x(2)
       this%face_id(i) = f
       ! Face of the direction dir, with the node (ia, ib) along the next
       ! two directions in cyclic order
       dir = (f + 1) / 2
       da = mod(dir, 3) + 1
       db = mod(da, 3) + 1
       idx(dir) = merge(1, lx, mod(f, 2) .eq. 1)
       do ib = 1, lx
          do ia = 1, lx
             idx(da) = ia
             idx(db) = ib
             k = pos(idx(1) + lx * (idx(2) - 1) + lx * lx * (idx(3) - 1) + &
                  lx * lx * lx * (e - 1))
             if (k .eq. 0) then
                call neko_error("ale_explicit_extension: a face node is " // &
                     "not in the mask of the moving boundary")
             end if
             this%face_pos(ia, ib, i) = k
          end do
       end do
    end do
    deallocate(pos)

    this%wsum_m = 0.0_rp
    do i = 1, n_f
       do ib = 1, lx
          do ia = 1, lx
             call this%face_normal(this%x0_m, i, ia, ib, nd)
             nn = sqrt(nd(1)**2 + nd(2)**2 + nd(3)**2)
             this%face_n0(:, ia, ib, i) = nd / nn
             this%face_w0(ia, ib, i) = nn
             k = this%face_pos(ia, ib, i)
             this%wsum_m(k) = this%wsum_m(k) + nn
          end do
       end do
    end do
    call this%interface_sum(this%wsum_m)
  end subroutine ale_explicit_extension_init_faces

  !> Outward normal of a face of the moving boundary at one of its nodes,
  !! times the surface weight of the node.
  !! @param p Positions of the boundary nodes, in the order of the mask.
  !! @param i The face.
  !! @param ia, ib The node of the face.
  !! @param nd The weighted normal.
  subroutine ale_explicit_extension_face_normal(this, p, i, ia, ib, nd)
    class(ale_explicit_extension_t), intent(in) :: this
    real(kind=rp), intent(in) :: p(:, :)
    integer, intent(in) :: i, ia, ib
    real(kind=rp), intent(out) :: nd(3)
    real(kind=rp) :: ta(3), tb(3), sgn
    integer :: l, lx

    lx = this%dof%Xh%lx
    ! Tangents along the two directions of the face
    ta = 0.0_rp
    tb = 0.0_rp
    do l = 1, lx
       ta = ta + this%dof%Xh%dx(ia, l) * p(:, this%face_pos(l, ib, i))
       tb = tb + this%dof%Xh%dx(ib, l) * p(:, this%face_pos(ia, l, i))
    end do
    nd(1) = ta(2) * tb(3) - ta(3) * tb(2)
    nd(2) = ta(3) * tb(1) - ta(1) * tb(3)
    nd(3) = ta(1) * tb(2) - ta(2) * tb(1)
    ! The cross product points along the direction of the face, which is
    ! inward on the odd facets
    sgn = merge(-1.0_rp, 1.0_rp, mod(this%face_id(i), 2) .eq. 1)
    nd = sgn * this%dof%Xh%wx(ia) * this%dof%Xh%wx(ib) * nd
  end subroutine ale_explicit_extension_face_normal

  !> Take xh and c0 of the time scheme of the mesh,
  !! \f$ x^{n+1} = x_h + c_0 w^{n+1} \f$, for the present time step.
  !! @param dof Degrees of freedom whose coordinates are xh.
  !! @param c0 The factor of the mesh velocity.
  subroutine ale_explicit_extension_set_base(this, dof, c0)
    class(ale_explicit_extension_t), intent(inout) :: this
    type(dofmap_t), intent(in) :: dof
    real(kind=rp), intent(in) :: c0
    integer :: n

    if (c0 .le. 0.0_rp) then
       call neko_error("ale_explicit_extension: c0 must be positive")
    end if
    n = this%dof%size()
    this%c0 = c0
    call this%interface_values(dof%x%x, dof%x%x_d, this%xh_m(1, :))
    call this%interface_values(dof%y%x, dof%y%x_d, this%xh_m(2, :))
    call this%interface_values(dof%z%x, dof%z%x_d, this%xh_m(3, :))
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_sub3(this%base(1)%x_d, this%x0(1)%x_d, dof%x%x_d, n)
       call device_sub3(this%base(2)%x_d, this%x0(2)%x_d, dof%y%x_d, n)
       call device_sub3(this%base(3)%x_d, this%x0(3)%x_d, dof%z%x_d, n)
       call device_cmult(this%base(1)%x_d, 1.0_rp / c0, n)
       call device_cmult(this%base(2)%x_d, 1.0_rp / c0, n)
       call device_cmult(this%base(3)%x_d, 1.0_rp / c0, n)
    else
       call sub3(this%base(1)%x, this%x0(1)%x, dof%x%x, n)
       call sub3(this%base(2)%x, this%x0(2)%x, dof%y%x, n)
       call sub3(this%base(3)%x, this%x0(3)%x, dof%z%x, n)
       call cmult(this%base(1)%x, 1.0_rp / c0, n)
       call cmult(this%base(2)%x, 1.0_rp / c0, n)
       call cmult(this%base(3)%x, 1.0_rp / c0, n)
    end if
  end subroutine ale_explicit_extension_set_base

  !> Mesh velocity that moves the mesh to the explicit extension of the
  !! boundary position \f$ x_h + c_0 v_g \f$.
  !! @param wx, wy, wz Mesh velocity, overwritten on all nodes.
  !! @param vgx, vgy, vgz Boundary velocity, read on the moving boundary.
  subroutine ale_explicit_extension_compute(this, wx, wy, wz, vgx, vgy, vgz)
    class(ale_explicit_extension_t), intent(inout) :: this
    type(field_t), intent(inout) :: wx, wy, wz
    type(field_t), intent(in) :: vgx, vgy, vgz
    integer :: i, m

    if (this%c0 .le. 0.0_rp) then
       call neko_error("ale_explicit_extension: set_base was not called")
    end if
    m = this%msk(0)

    ! Present position and displacement of the boundary nodes
    call this%interface_values(vgx%x, vgx%x_d, this%p_m(1, :))
    call this%interface_values(vgy%x, vgy%x_d, this%p_m(2, :))
    call this%interface_values(vgz%x, vgz%x_d, this%p_m(3, :))
    do i = 1, m
       this%p_m(:, i) = this%xh_m(:, i) + this%c0 * this%p_m(:, i)
       this%val_m(1:3, i) = this%p_m(:, i) - this%x0_m(:, i)
    end do
    if (this%rotation) call this%interface_rotation()

    call this%exchange()

    if (NEKO_BCKND_DEVICE .eq. 1) then
       call this%nodes_device(wx, wy, wz)
    else
       call this%nodes_cpu(wx, wy, wz)
    end if
  end subroutine ale_explicit_extension_compute

  !> Values of a field on the moving boundary nodes, on the host.
  !! @param x The field on the host.
  !! @param x_d The field on the device.
  !! @param vals The values, in the order of the mask.
  subroutine ale_explicit_extension_interface_values(this, x, x_d, vals)
    class(ale_explicit_extension_t), intent(inout) :: this
    real(kind=rp), intent(in) :: x(*)
    type(c_ptr), intent(in) :: x_d
    real(kind=rp), intent(inout) :: vals(:)
    integer :: i, m

    m = this%msk(0)
    if (m .eq. 0) return
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_masked_gather_copy_0(this%buf_m%x_d, x_d, this%msk_d, &
            this%dof%size(), m)
       call this%buf_m%copy_from(DEVICE_TO_HOST, .true.)
       vals(1:m) = this%buf_m%x(1:m)
    else
       do i = 1, m
          vals(i) = x(this%msk(i))
       end do
    end if
  end subroutine ale_explicit_extension_interface_values

  !> Sum of the values of all copies of each moving boundary node.
  !! @param vals Values on the boundary nodes of this rank, in the order of
  !! the mask; the sums on exit.
  subroutine ale_explicit_extension_interface_sum(this, vals)
    class(ale_explicit_extension_t), intent(inout) :: this
    real(kind=rp), intent(inout) :: vals(:)
    integer :: i, n, m

    n = this%dof%size()
    m = this%msk(0)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_rzero(this%wk(1)%x_d, n)
       if (m .gt. 0) then
          this%buf_m%x(1:m) = vals(1:m)
          call this%buf_m%copy_from(HOST_TO_DEVICE, .false.)
          call device_masked_scatter_copy_0(this%wk(1)%x_d, &
               this%buf_m%x_d, this%msk_d, n, m)
       end if
       call this%gs_h%op(this%wk(1), GS_OP_ADD)
       if (m .gt. 0) then
          call device_masked_gather_copy_0(this%buf_m%x_d, &
               this%wk(1)%x_d, this%msk_d, n, m)
          call this%buf_m%copy_from(DEVICE_TO_HOST, .true.)
          vals(1:m) = this%buf_m%x(1:m)
       end if
    else
       call rzero(this%wk(1)%x, n)
       do i = 1, m
          this%wk(1)%x(this%msk(i), 1, 1, 1) = vals(i)
       end do
       call this%gs_h%op(this%wk(1), GS_OP_ADD)
       do i = 1, m
          vals(i) = this%wk(1)%x(this%msk(i), 1, 1, 1)
       end do
    end if
  end subroutine ale_explicit_extension_interface_sum

  !> Rotation of the moving boundary at its nodes, from the present
  !! positions p_m, as the vectors a and c in val_m(4:9, :).
  subroutine ale_explicit_extension_interface_rotation(this)
    class(ale_explicit_extension_t), intent(inout) :: this
    real(kind=rp) :: nd(3), n0(3), v(3), sn, cs, th
    integer :: i, k, c, ia, ib, lx, m

    lx = this%dof%Xh%lx
    m = this%msk(0)

    ! Rotation vector of the smallest rotation that takes the undeformed
    ! normal of a face node to the present one, summed over the faces of a
    ! node with the undeformed weights
    this%val_m(4:6, :) = 0.0_rp
    do i = 1, size(this%face_id)
       do ib = 1, lx
          do ia = 1, lx
             call this%face_normal(this%p_m, i, ia, ib, nd)
             nd = nd / sqrt(nd(1)**2 + nd(2)**2 + nd(3)**2)
             n0 = this%face_n0(:, ia, ib, i)
             v(1) = n0(2) * nd(3) - n0(3) * nd(2)
             v(2) = n0(3) * nd(1) - n0(1) * nd(3)
             v(3) = n0(1) * nd(2) - n0(2) * nd(1)
             sn = sqrt(v(1)**2 + v(2)**2 + v(3)**2)
             cs = n0(1) * nd(1) + n0(2) * nd(2) + n0(3) * nd(3)
             ! v = sin(theta) k; for a vanishing angle it is theta k itself
             if (sn .gt. tiny(1.0_rp)) v = v * (atan2(sn, cs) / sn)
             k = this%face_pos(ia, ib, i)
             this%val_m(4:6, k) = this%val_m(4:6, k) + &
                  this%face_w0(ia, ib, i) * v
          end do
       end do
    end do
    do c = 4, 6
       call this%interface_sum(this%val_m(c, :))
    end do

    ! a = sin(theta) k and c = sqrt(1 - cos(theta)) k of the average
    do i = 1, m
       v = this%val_m(4:6, i) / this%wsum_m(i)
       th = sqrt(v(1)**2 + v(2)**2 + v(3)**2)
       if (th .gt. tiny(1.0_rp)) then
          v = v / th
          this%val_m(4:6, i) = sin(th) * v
          this%val_m(7:9, i) = sqrt(2.0_rp) * sin(0.5_rp * th) * v
       else
          this%val_m(4:9, i) = 0.0_rp
       end if
    end do
  end subroutine ale_explicit_extension_interface_rotation

  !> Fill the table of feet from the values on the moving boundary nodes,
  !! val_m, of the ranks that own the feet.
  subroutine ale_explicit_extension_exchange(this)
    class(ale_explicit_extension_t), intent(inout) :: this
    integer :: i, j, k, nc, n_recv, n_send, ierr

    nc = this%n_comp
    n_recv = size(this%recv_rank)
    n_send = size(this%send_rank)
    do i = 1, n_recv
       call MPI_Irecv(this%recv_buf(i)%d, nc * this%recv_cnt(i), &
            MPI_REAL_PRECISION, this%recv_rank(i), FOOT_TAG, NEKO_COMM, &
            this%req(i), ierr)
    end do
    do i = 1, n_send
       k = 0
       do j = this%send_first(i), this%send_first(i + 1) - 1
          this%send_buf(i)%d(k + 1:k + nc) = this%val_m(:, this%send_pos(j))
          k = k + nc
       end do
       call MPI_Isend(this%send_buf(i)%d, k, MPI_REAL_PRECISION, &
            this%send_rank(i), FOOT_TAG, NEKO_COMM, this%req(n_recv + i), &
            ierr)
    end do
    do j = 1, size(this%own_pos)
       this%table(:, this%own_first + j - 1) = &
            this%val_m(:, this%own_pos(j))
    end do
    call MPI_Waitall(n_recv + n_send, this%req, MPI_STATUSES_IGNORE, ierr)
    do i = 1, n_recv
       k = 0
       do j = this%recv_first(i), this%recv_first(i) + this%recv_cnt(i) - 1
          this%table(:, j) = this%recv_buf(i)%d(k + 1:k + nc)
          k = k + nc
       end do
    end do
  end subroutine ale_explicit_extension_exchange

  !> Mesh velocity of all nodes from the table of feet, on the host.
  subroutine ale_explicit_extension_nodes_cpu(this, wx, wy, wz)
    class(ale_explicit_extension_t), intent(inout) :: this
    type(field_t), intent(inout) :: wx, wy, wz
    real(kind=rp) :: d(3), a(3), c(3), r(3), s, q, f
    integer :: i, j, n

    n = this%dof%size()
    do i = 1, n
       j = this%foot(i)
       d = this%table(1:3, j)
       if (this%rotation) then
          a = this%table(4:6, j)
          c = this%table(7:9, j)
          r(1) = this%r0(1)%x(i, 1, 1, 1)
          r(2) = this%r0(2)%x(i, 1, 1, 1)
          r(3) = this%r0(3)%x(i, 1, 1, 1)
          s = c(1) * r(1) + c(2) * r(2) + c(3) * r(3)
          q = c(1) * c(1) + c(2) * c(2) + c(3) * c(3)
          d(1) = d(1) + a(2) * r(3) - a(3) * r(2) + s * c(1) - q * r(1)
          d(2) = d(2) + a(3) * r(1) - a(1) * r(3) + s * c(2) - q * r(2)
          d(3) = d(3) + a(1) * r(2) - a(2) * r(1) + s * c(3) - q * r(3)
       end if
       f = this%phi%x(i, 1, 1, 1) / this%c0
       wx%x(i, 1, 1, 1) = this%base(1)%x(i, 1, 1, 1) + f * d(1)
       wy%x(i, 1, 1, 1) = this%base(2)%x(i, 1, 1, 1) + f * d(2)
       wz%x(i, 1, 1, 1) = this%base(3)%x(i, 1, 1, 1) + f * d(3)
    end do
  end subroutine ale_explicit_extension_nodes_cpu

  !> Mesh velocity of all nodes from the table of feet, on the device.
  subroutine ale_explicit_extension_nodes_device(this, wx, wy, wz)
    class(ale_explicit_extension_t), intent(inout) :: this
    type(field_t), intent(inout) :: wx, wy, wz
    integer :: c, n, nf

    n = this%dof%size()
    nf = this%n_feet
    if (nf .gt. 0) then
       do c = 1, this%n_comp
          this%table_dev(c)%x(1:nf) = this%table(c, :)
          call this%table_dev(c)%copy_from(HOST_TO_DEVICE, .false.)
       end do
    end if
    associate (t => this%table_dev, wk => this%wk, r0 => this%r0)
      ! Displacement of the foot
      call device_masked_gather_copy_0(wx%x_d, t(1)%x_d, this%foot_d, nf, n)
      call device_masked_gather_copy_0(wy%x_d, t(2)%x_d, this%foot_d, nf, n)
      call device_masked_gather_copy_0(wz%x_d, t(3)%x_d, this%foot_d, nf, n)
      if (this%rotation) then
         ! a x r0
         do c = 1, 3
            call device_masked_gather_copy_0(wk(c)%x_d, t(3 + c)%x_d, &
                 this%foot_d, nf, n)
         end do
         call device_vcross(wk(4)%x_d, wk(5)%x_d, wk(6)%x_d, &
              wk(1)%x_d, wk(2)%x_d, wk(3)%x_d, &
              r0(1)%x_d, r0(2)%x_d, r0(3)%x_d, n)
         call device_add2(wx%x_d, wk(4)%x_d, n)
         call device_add2(wy%x_d, wk(5)%x_d, n)
         call device_add2(wz%x_d, wk(6)%x_d, n)
         ! c (c . r0) - |c|^2 r0
         do c = 1, 3
            call device_masked_gather_copy_0(wk(c)%x_d, t(6 + c)%x_d, &
                 this%foot_d, nf, n)
         end do
         call device_vdot3(wk(4)%x_d, wk(1)%x_d, wk(2)%x_d, wk(3)%x_d, &
              r0(1)%x_d, r0(2)%x_d, r0(3)%x_d, n)
         call device_vdot3(wk(5)%x_d, wk(1)%x_d, wk(2)%x_d, wk(3)%x_d, &
              wk(1)%x_d, wk(2)%x_d, wk(3)%x_d, n)
         call device_addcol3(wx%x_d, wk(1)%x_d, wk(4)%x_d, n)
         call device_addcol3(wy%x_d, wk(2)%x_d, wk(4)%x_d, n)
         call device_addcol3(wz%x_d, wk(3)%x_d, wk(4)%x_d, n)
         call device_subcol3(wx%x_d, wk(5)%x_d, r0(1)%x_d, n)
         call device_subcol3(wy%x_d, wk(5)%x_d, r0(2)%x_d, n)
         call device_subcol3(wz%x_d, wk(5)%x_d, r0(3)%x_d, n)
      end if
      ! w = base + phi d / c0
      call device_col2(wx%x_d, this%phi%x_d, n)
      call device_col2(wy%x_d, this%phi%x_d, n)
      call device_col2(wz%x_d, this%phi%x_d, n)
      call device_cmult(wx%x_d, 1.0_rp / this%c0, n)
      call device_cmult(wy%x_d, 1.0_rp / this%c0, n)
      call device_cmult(wz%x_d, 1.0_rp / this%c0, n)
      call device_add2(wx%x_d, this%base(1)%x_d, n)
      call device_add2(wy%x_d, this%base(2)%x_d, n)
      call device_add2(wz%x_d, this%base(3)%x_d, n)
    end associate
  end subroutine ale_explicit_extension_nodes_device

  !> Build the search tree of a set of points.
  !! @param pts The points, (3, number of points).
  subroutine point_tree_init(this, pts)
    class(point_tree_t), intent(inout) :: this
    real(kind=rp), intent(in) :: pts(:, :)
    integer :: i, k, c, d, n_lev, mid

    this%m = size(pts, 2)
    allocate(this%p(3, this%m), this%id(this%m))
    this%p = pts
    do i = 1, this%m
       this%id(i) = i
    end do
    ! Levels below the root so that a leaf has at most TREE_LEAF points
    n_lev = 0
    do while (ishft(int(TREE_LEAF, 8), n_lev) .lt. int(this%m, 8))
       n_lev = n_lev + 1
    end do
    this%n_node = 2**(n_lev + 1) - 1
    allocate(this%lo(this%n_node), this%hi(this%n_node))
    allocate(this%box(6, this%n_node))
    this%lo(1) = 1
    this%hi(1) = this%m
    do k = 1, this%n_node
       do c = 1, 3
          this%box(c, k) = minval(this%p(c, this%lo(k):this%hi(k)))
          this%box(c + 3, k) = maxval(this%p(c, this%lo(k):this%hi(k)))
       end do
       if (2 * k .gt. this%n_node) cycle
       ! Split at the median along the widest direction of the box
       d = maxloc(this%box(4:6, k) - this%box(1:3, k), 1)
       mid = (this%lo(k) + this%hi(k)) / 2
       call point_tree_split(this, this%lo(k), this%hi(k), mid, d)
       this%lo(2 * k) = this%lo(k)
       this%hi(2 * k) = mid
       this%lo(2 * k + 1) = mid + 1
       this%hi(2 * k + 1) = this%hi(k)
    end do
  end subroutine point_tree_init

  !> Reorder the points lo to hi so that those up to mid have a coordinate
  !! d not larger than the others (quickselect).
  subroutine point_tree_split(this, lo, hi, mid, d)
    class(point_tree_t), intent(inout) :: this
    integer, intent(in) :: lo, hi, mid, d
    real(kind=rp) :: piv, tmp(3)
    integer :: l, r, i, j, itmp

    l = lo
    r = hi
    do while (l .lt. r)
       piv = this%p(d, (l + r) / 2)
       i = l
       j = r
       do while (i .le. j)
          do while (this%p(d, i) .lt. piv)
             i = i + 1
          end do
          do while (this%p(d, j) .gt. piv)
             j = j - 1
          end do
          if (i .le. j) then
             tmp = this%p(:, i)
             this%p(:, i) = this%p(:, j)
             this%p(:, j) = tmp
             itmp = this%id(i)
             this%id(i) = this%id(j)
             this%id(j) = itmp
             i = i + 1
             j = j - 1
          end if
       end do
       if (mid .le. j) then
          r = j
       else if (mid .ge. i) then
          l = i
       else
          exit
       end if
    end do
  end subroutine point_tree_split

  !> Squared distance from a point to the bounding box of a tree node.
  pure function point_tree_box_dist2(box, x) result(d2)
    real(kind=rp), intent(in) :: box(6), x(3)
    real(kind=rp) :: d2, t
    integer :: c

    d2 = 0.0_rp
    do c = 1, 3
       t = max(box(c) - x(c), x(c) - box(c + 3), 0.0_rp)
       d2 = d2 + t * t
    end do
  end function point_tree_box_dist2

  !> Squared distance from x to the nearest point of the tree.
  function point_tree_nearest(this, x) result(d2)
    class(point_tree_t), intent(in) :: this
    real(kind=rp), intent(in) :: x(3)
    real(kind=rp) :: d2, t, b1, b2
    integer :: stack(64), sp, k, j

    d2 = huge(0.0_rp)
    if (this%m .eq. 0) return
    sp = 1
    stack(1) = 1
    do while (sp .gt. 0)
       k = stack(sp)
       sp = sp - 1
       if (point_tree_box_dist2(this%box(:, k), x) .ge. d2) cycle
       if (2 * k .gt. this%n_node) then
          do j = this%lo(k), this%hi(k)
             t = (x(1) - this%p(1, j))**2 + (x(2) - this%p(2, j))**2 + &
                  (x(3) - this%p(3, j))**2
             d2 = min(d2, t)
          end do
       else
          ! The nearer child is searched first
          b1 = point_tree_box_dist2(this%box(:, 2 * k), x)
          b2 = point_tree_box_dist2(this%box(:, 2 * k + 1), x)
          if (b1 .le. b2) then
             stack(sp + 1) = 2 * k + 1
             stack(sp + 2) = 2 * k
          else
             stack(sp + 1) = 2 * k
             stack(sp + 2) = 2 * k + 1
          end if
          sp = sp + 2
       end if
    end do
  end function point_tree_nearest

  !> Among the points of the tree within d + tol of x, the one with the
  !! smallest offset x - p, compared component by component with the
  !! tolerance tol. Of points at the same place, one of the range
  !! own_lo to own_hi of the original order is preferred.
  !! @param r The offset x - p of the point.
  !! @param id Index of the point in the original order.
  subroutine point_tree_pick(this, x, d, tol, own_lo, own_hi, r, id)
    class(point_tree_t), intent(in) :: this
    real(kind=rp), intent(in) :: x(3), d, tol
    integer, intent(in) :: own_lo, own_hi
    real(kind=rp), intent(out) :: r(3)
    integer, intent(out) :: id
    real(kind=rp) :: q(3), bound2
    integer :: stack(64), sp, k, j, c, cmp
    logical :: own, own_q

    bound2 = (d + tol)**2
    id = 0
    r = 0.0_rp
    own = .false.
    sp = 1
    stack(1) = 1
    do while (sp .gt. 0)
       k = stack(sp)
       sp = sp - 1
       if (point_tree_box_dist2(this%box(:, k), x) .gt. bound2) cycle
       if (2 * k .le. this%n_node) then
          stack(sp + 1) = 2 * k
          stack(sp + 2) = 2 * k + 1
          sp = sp + 2
          cycle
       end if
       do j = this%lo(k), this%hi(k)
          q = x - this%p(:, j)
          if (q(1)**2 + q(2)**2 + q(3)**2 .gt. bound2) cycle
          own_q = this%id(j) .ge. own_lo .and. this%id(j) .le. own_hi
          cmp = 0
          if (id .eq. 0) cmp = -1
          do c = 1, 3
             if (cmp .ne. 0) exit
             if (q(c) .lt. r(c) - tol) then
                cmp = -1
             else if (q(c) .gt. r(c) + tol) then
                cmp = 1
             end if
          end do
          if (cmp .lt. 0 .or. (cmp .eq. 0 .and. own_q .and. .not. own)) then
             r = q
             id = this%id(j)
             own = own_q
          end if
       end do
    end do
    if (id .eq. 0) then
       call neko_error("ale_explicit_extension: no point within the " // &
            "search distance")
    end if
  end subroutine point_tree_pick

end module ale_explicit_extension
