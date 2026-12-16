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
! ANY WAY OUT OF THE USE OF THE SOFTWARE, EVEN IF ADVISED OF THE
! POSSIBILITY OF SUCH DAMAGE.
!
!
!> Pressure space of the incompressible solid.
!! @details The pressure of an incompressible solid is a continuous field
!! of a polynomial order one or two below that of the displacement, on GLL
!! points of the same mesh, so that the pair of spaces is stable. This
!! module holds
!! that space, the transfer between its nodes and the nodes of the
!! displacement, the preconditioner of the pressure block and the vectors
!! of displacement and pressure that the linear solver works with.
module solid_mixed
  use num_types, only : rp
  use json_module, only : json_file
  use mesh, only : mesh_t
  use space, only : space_t, GLL
  use dofmap, only : dofmap_t
  use gather_scatter, only : gs_t, GS_OP_ADD
  use coefs, only : coef_t
  use field, only : field_t
  use zero_dirichlet, only : zero_dirichlet_t
  use bc_list, only : bc_list_t
  use precon, only : pc_t, precon_factory
  use fast3d, only : setup_intp
  use tensor, only : tnsr3d
  use math, only : vlsc3
  use field_math, only : field_copy, field_cmult, field_glsc3
  use neko_config, only : NEKO_BCKND_DEVICE
  use device, only : device_map, device_unmap, device_memcpy, HOST_TO_DEVICE
  use device_math, only : device_glsum
  use solid_operators_device, only : device_solid_mixed_dot, &
       device_solid_mixed_lanczos, device_solid_mixed_update, &
       device_solid_mixed_precon
  use, intrinsic :: iso_c_binding, only : c_ptr, c_null_ptr
  use utils, only : neko_error
  use comm, only : NEKO_COMM, MPI_REAL_PRECISION
  use mpi_f08, only : MPI_Allreduce, MPI_IN_PLACE, MPI_SUM, MPI_INTEGER
  implicit none
  private

  !> A displacement and a pressure, the unknowns of the linear solver.
  type, public :: solid_mixed_vec_t
     type(field_t) :: u(3)
     type(field_t) :: p
  end type solid_mixed_vec_t

  !> Pressure space of the incompressible solid.
  type, public :: solid_mixed_t
     type(space_t) :: Xp
     type(dofmap_t) :: dm
     type(gs_t) :: gs
     type(coef_t) :: coef
     !> Coefficients of the displacement space.
     type(coef_t), pointer :: coef_u => null()
     !> Interpolation from the pressure nodes to the displacement nodes in
     !! one direction, and its transpose.
     real(kind=rp), allocatable :: jh(:, :), jht(:, :)
     type(c_ptr) :: jh_d = c_null_ptr
     type(c_ptr) :: jht_d = c_null_ptr
     !> Trial pressure, constraint residual and Newton increment.
     type(field_t) :: p, rc, dp
     !> At the nodes of the displacement: trial pressure, a pressure
     !! increment and the pressure part of the residual or of the operator.
     type(field_t) :: pq, qq, cq
     !> Boundaries of the solid that carry a traction. The preconditioner
     !! of the pressure block takes a zero pressure there.
     type(zero_dirichlet_t) :: bc_free
     type(bc_list_t) :: bclst
     !> One at the pressure nodes of the traction boundaries and zero
     !! elsewhere, and one minus it.
     type(field_t) :: msk, omsk
     !> Weight of the volume error, the inverse mass matrix with every
     !! node counted once.
     type(field_t) :: wvol
     !> Preconditioner of the Laplacian on the pressure space.
     class(pc_t), allocatable :: pc_lap
     !> Inverse of the lumped Schur complement at the pressure nodes of
     !! the traction boundaries, zero elsewhere. Set by the solid before
     !! each Newton solve.
     type(field_t) :: sbi
     type(field_t) :: work, zl
     !> Coefficients of the preconditioner of the pressure block,
     !! \f$ a_m B^{-1} + a_l L^{-1} \f$ with the mass matrix B and the
     !! Laplacian L of the pressure space.
     real(kind=rp) :: a_mass = 0.0_rp
     real(kind=rp) :: a_lap = 0.0_rp
   contains
     procedure, pass(this) :: init => solid_mixed_init
     procedure, pass(this) :: free => solid_mixed_free
     procedure, pass(this) :: finalize_bcs => solid_mixed_finalize_bcs
     procedure, pass(this) :: to_nodes => solid_mixed_to_nodes
     procedure, pass(this) :: from_nodes => solid_mixed_from_nodes
     procedure, pass(this) :: precon => solid_mixed_precon
     procedure, pass(this) :: volume_error => solid_mixed_volume_error
     procedure, pass(this) :: vec_init => solid_mixed_vec_init
     procedure, pass(this) :: dot => solid_mixed_dot
     procedure, pass(this) :: lanczos => solid_mixed_lanczos
     procedure, pass(this) :: update => solid_mixed_update
     procedure, pass(this) :: scale => solid_mixed_scale
  end type solid_mixed_t

contains

  !> Constructor.
  !! @param msh Mesh of the solid.
  !! @param coef_u Coefficients of the displacement space.
  !! @param order_drop Orders by which the pressure space is below the
  !! displacement space, 1 or 2.
  subroutine solid_mixed_init(this, msh, coef_u, order_drop)
    class(solid_mixed_t), intent(inout), target :: this
    type(mesh_t), intent(inout), target :: msh
    type(coef_t), intent(in), target :: coef_u
    integer, intent(in) :: order_drop
    integer :: lx, lxp
    character(len=80) :: msg

    lx = coef_u%Xh%lx
    lxp = lx - order_drop
    if (lxp .lt. 2) then
       write(msg, '(A,I0,A,I0)') 'solid: pressure_order N-', order_drop, &
            ' needs a polynomial order of at least ', order_drop + 1
       call neko_error(trim(msg))
    end if
    this%coef_u => coef_u

    call this%Xp%init(GLL, lxp, lxp, lxp)
    call this%dm%init(msh, this%Xp)
    call this%gs%init(this%dm)
    call this%coef%init(this%gs)

    allocate(this%jh(lx, lxp), this%jht(lxp, lx))
    call setup_intp(this%jh, this%jht, coef_u%Xh%zg(:, 1), &
         this%Xp%zg(:, 1), lx, lxp, 0)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_map(this%jh, this%jh_d, lx * lxp)
       call device_map(this%jht, this%jht_d, lx * lxp)
       call device_memcpy(this%jh, this%jh_d, lx * lxp, HOST_TO_DEVICE, &
            .false.)
       call device_memcpy(this%jht, this%jht_d, lx * lxp, HOST_TO_DEVICE, &
            .true.)
    end if

    call this%p%init(this%dm, 'solid_p')
    call this%rc%init(this%dm, 'solid_rc')
    call this%dp%init(this%dm, 'solid_dp')
    call this%work%init(this%dm, 'solid_p_work')
    call this%zl%init(this%dm, 'solid_p_zl')
    call this%sbi%init(this%dm, 'solid_p_sbi')
    call this%msk%init(this%dm, 'solid_p_msk')
    call this%omsk%init(this%dm, 'solid_p_omsk')
    call this%wvol%init(this%dm, 'solid_p_wvol')
    call this%pq%init(coef_u%dof, 'solid_pq')
    call this%qq%init(coef_u%dof, 'solid_qq')
    call this%cq%init(coef_u%dof, 'solid_cq')

    this%wvol%x = this%coef%Binv * this%coef%mult
    call this%wvol%copy_from(HOST_TO_DEVICE, .true.)

    call this%bc_free%init_from_components(this%coef)
  end subroutine solid_mixed_init

  !> Close the list of traction boundaries, which were marked in bc_free,
  !! and build the preconditioner of the Laplacian.
  !! @param pc_type Type of the preconditioner.
  !! @param pc_params Its parameters.
  subroutine solid_mixed_finalize_bcs(this, pc_type, pc_params)
    class(solid_mixed_t), intent(inout), target :: this
    character(len=*), intent(in) :: pc_type
    type(json_file), intent(inout) :: pc_params
    integer :: n_free, i, ierr

    call this%bc_free%finalize()
    n_free = this%bc_free%msk(0)
    this%msk%x = 0.0_rp
    do i = 1, n_free
       this%msk%x(this%bc_free%msk(i), 1, 1, 1) = 1.0_rp
    end do
    this%omsk%x = 1.0_rp - this%msk%x
    call this%msk%copy_from(HOST_TO_DEVICE, .false.)
    call this%omsk%copy_from(HOST_TO_DEVICE, .true.)
    call MPI_Allreduce(MPI_IN_PLACE, n_free, 1, MPI_INTEGER, MPI_SUM, &
         NEKO_COMM, ierr)
    if (n_free .eq. 0) then
       call neko_error('solid: material.poisson_ratio 0.5 ' // &
            '(incompressible) needs a traction or fsi_interface ' // &
            'boundary, its pressure level is not determined otherwise')
    end if
    call this%bclst%init()
    call this%bclst%append(this%bc_free)
    call precon_factory(this%pc_lap, pc_type, this%coef, this%bclst, &
         pc_params)
  end subroutine solid_mixed_finalize_bcs

  !> Destructor.
  subroutine solid_mixed_free(this)
    class(solid_mixed_t), intent(inout) :: this

    if (allocated(this%pc_lap)) then
       call this%pc_lap%free()
       deallocate(this%pc_lap)
    end if
    call this%sbi%free()
    call this%msk%free()
    call this%omsk%free()
    call this%wvol%free()
    call this%bclst%free()
    call this%bc_free%free()
    call this%p%free()
    call this%rc%free()
    call this%dp%free()
    call this%work%free()
    call this%zl%free()
    call this%pq%free()
    call this%qq%free()
    call this%cq%free()
    if (allocated(this%jh)) then
       if (NEKO_BCKND_DEVICE .eq. 1) call device_unmap(this%jh, this%jh_d)
       deallocate(this%jh)
    end if
    if (allocated(this%jht)) then
       if (NEKO_BCKND_DEVICE .eq. 1) call device_unmap(this%jht, this%jht_d)
       deallocate(this%jht)
    end if
    call this%coef%free()
    call this%gs%free()
    call this%dm%free()
    call this%Xp%free()
    nullify(this%coef_u)
  end subroutine solid_mixed_free

  !> Interpolate a pressure to the nodes of the displacement.
  !! @param xq Values at the nodes of the displacement.
  !! @param x Pressure.
  subroutine solid_mixed_to_nodes(this, xq, x)
    class(solid_mixed_t), intent(in) :: this
    real(kind=rp), intent(inout) :: xq(this%coef_u%Xh%lx, &
         this%coef_u%Xh%lx, this%coef_u%Xh%lx, this%dm%msh%nelv)
    type(field_t), intent(in) :: x

    call tnsr3d(xq, this%coef_u%Xh%lx, x%x, this%Xp%lx, this%jh, this%jht, &
         this%jht, this%dm%msh%nelv)
  end subroutine solid_mixed_to_nodes

  !> Transpose of to_nodes followed by the assembly: from an integrand at
  !! the nodes of the displacement to an assembled vector of the pressure
  !! space.
  !! @param x Assembled vector of the pressure space.
  !! @param xq Values at the nodes of the displacement.
  subroutine solid_mixed_from_nodes(this, x, xq)
    class(solid_mixed_t), intent(inout) :: this
    type(field_t), intent(inout) :: x
    real(kind=rp), intent(in) :: xq(this%coef_u%Xh%lx, &
         this%coef_u%Xh%lx, this%coef_u%Xh%lx, this%dm%msh%nelv)

    call tnsr3d(x%x, this%Xp%lx, xq, this%coef_u%Xh%lx, this%jht, this%jh, &
         this%jh, this%dm%msh%nelv)
    call this%gs%op(x, GS_OP_ADD)
  end subroutine solid_mixed_from_nodes

  !> Preconditioner of the pressure block. Away from the traction
  !! boundaries \f$ z = (a_m B^{-1} + a_l L^{-1}) r \f$, the approximation
  !! of Cahouet and Chabard (1988) to the inverse of the Schur complement:
  !! the mass part answers the stiffness of the solid and the Laplacian
  !! part, with a zero pressure on the traction boundaries, its inertia.
  !! At the nodes of the traction boundaries, where the displacement is
  !! free and the Schur complement acts as a penalty on the pressure,
  !! the inverse of its lumped boundary block.
  subroutine solid_mixed_precon(this, z, r)
    class(solid_mixed_t), intent(inout) :: this
    type(field_t), intent(inout) :: z
    type(field_t), intent(inout) :: r
    integer :: n, i

    n = this%dm%size()
    if (this%a_lap .gt. 0.0_rp) then
       call field_copy(this%work, r, n)
       call this%bclst%apply_scalar(this%work%x, n)
       call this%pc_lap%solve(this%zl%x, this%work%x, n)
       call this%bclst%apply_scalar(this%zl%x, n)
    end if
    ! The parts together in one pass. sbi is zero away from the traction
    ! boundaries, and zl is zero as long as the Laplacian part is not used.
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_solid_mixed_precon(z%x_d, r%x_d, this%zl%x_d, &
            this%coef%Binv_d, this%omsk%x_d, this%sbi%x_d, this%a_mass, &
            this%a_lap, n)
    else
       do concurrent (i = 1:n)
          z%x(i,1,1,1) = (this%a_mass * this%coef%Binv(i,1,1,1) * &
               r%x(i,1,1,1) + this%a_lap * this%zl%x(i,1,1,1)) * &
               this%omsk%x(i,1,1,1) + this%sbi%x(i,1,1,1) * r%x(i,1,1,1)
       end do
    end if
  end subroutine solid_mixed_precon

  !> Root mean square of the volume change that the constraint residual
  !! stands for, \f$ \sqrt{r^T B^{-1} r / V} \f$.
  function solid_mixed_volume_error(this, r) result(res)
    class(solid_mixed_t), intent(in) :: this
    type(field_t), intent(in) :: r
    real(kind=rp) :: res

    res = sqrt(field_glsc3(r, r, this%wvol, this%dm%size()) / &
         this%coef%volume)
  end function solid_mixed_volume_error

  !> Allocate a vector of displacement and pressure.
  subroutine solid_mixed_vec_init(this, v)
    class(solid_mixed_t), intent(in) :: this
    type(solid_mixed_vec_t), intent(inout) :: v
    integer :: c

    do c = 1, 3
       call v%u(c)%init(this%coef_u%dof, 'solid_mixed_u')
    end do
    call v%p%init(this%dm, 'solid_mixed_p')
  end subroutine solid_mixed_vec_init

  !> Inner product of two vectors, with one global sum.
  function solid_mixed_dot(this, a, b) result(res)
    class(solid_mixed_t), intent(in) :: this
    type(solid_mixed_vec_t), intent(in) :: a, b
    real(kind=rp) :: res
    integer :: n, np, ierr

    n = this%coef_u%dof%size()
    np = this%dm%size()
    if (NEKO_BCKND_DEVICE .eq. 1) then
       ! The terms of the four fields in one pass, then one reduction. cq
       ! is free between two applications of the operator.
       call device_solid_mixed_dot(this%cq%x_d, a%u(1)%x_d, a%u(2)%x_d, &
            a%u(3)%x_d, a%p%x_d, b%u(1)%x_d, b%u(2)%x_d, b%u(3)%x_d, &
            b%p%x_d, this%coef_u%mult_d, this%coef%mult_d, n, np)
       res = device_glsum(this%cq%x_d, n)
    else
       res = vlsc3(a%u(1)%x, b%u(1)%x, this%coef_u%mult, n) + &
            vlsc3(a%u(2)%x, b%u(2)%x, this%coef_u%mult, n) + &
            vlsc3(a%u(3)%x, b%u(3)%x, this%coef_u%mult, n) + &
            vlsc3(a%p%x, b%p%x, this%coef%mult, np)
       call MPI_Allreduce(MPI_IN_PLACE, res, 1, MPI_REAL_PRECISION, &
            MPI_SUM, NEKO_COMM, ierr)
    end if
  end function solid_mixed_dot

  !> Lanczos step of the linear solver, \f$ v = a v + z + b v_c \f$, on
  !! displacement and pressure in one pass.
  subroutine solid_mixed_lanczos(this, v, z, vc, a, b)
    class(solid_mixed_t), intent(in) :: this
    type(solid_mixed_vec_t), intent(inout) :: v
    type(solid_mixed_vec_t), intent(in) :: z, vc
    real(kind=rp), intent(in) :: a, b
    integer :: n, np, c, i

    n = this%coef_u%dof%size()
    np = this%dm%size()
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_solid_mixed_lanczos(v%u(1)%x_d, v%u(2)%x_d, v%u(3)%x_d, &
            v%p%x_d, z%u(1)%x_d, z%u(2)%x_d, z%u(3)%x_d, z%p%x_d, &
            vc%u(1)%x_d, vc%u(2)%x_d, vc%u(3)%x_d, vc%p%x_d, a, b, n, np)
    else
       do c = 1, 3
          do concurrent (i = 1:n)
             v%u(c)%x(i,1,1,1) = a * v%u(c)%x(i,1,1,1) + &
                  z%u(c)%x(i,1,1,1) + b * vc%u(c)%x(i,1,1,1)
          end do
       end do
       do concurrent (i = 1:np)
          v%p%x(i,1,1,1) = a * v%p%x(i,1,1,1) + z%p%x(i,1,1,1) + &
               b * vc%p%x(i,1,1,1)
       end do
    end if
  end subroutine solid_mixed_lanczos

  !> Search direction \f$ w = (z_c - a_3 w - a_2 w_c) / a_1 \f$, solution
  !! \f$ x = x + s w \f$ and scaling of the next Lanczos vector,
  !! \f$ z = t z \f$, on displacement and pressure in one pass.
  !! @param xu, xp Displacement and pressure of the solution.
  subroutine solid_mixed_update(this, xu, xp, w, wc, zc, z, a1, a2, a3, s, t)
    class(solid_mixed_t), intent(in) :: this
    type(field_t), intent(inout) :: xu(3)
    type(field_t), intent(inout) :: xp
    type(solid_mixed_vec_t), intent(inout) :: w, z
    type(solid_mixed_vec_t), intent(in) :: wc, zc
    real(kind=rp), intent(in) :: a1, a2, a3, s, t
    integer :: n, np, c, i

    n = this%coef_u%dof%size()
    np = this%dm%size()
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_solid_mixed_update(xu(1)%x_d, xu(2)%x_d, xu(3)%x_d, &
            xp%x_d, w%u(1)%x_d, w%u(2)%x_d, w%u(3)%x_d, w%p%x_d, &
            wc%u(1)%x_d, wc%u(2)%x_d, wc%u(3)%x_d, wc%p%x_d, &
            zc%u(1)%x_d, zc%u(2)%x_d, zc%u(3)%x_d, zc%p%x_d, &
            z%u(1)%x_d, z%u(2)%x_d, z%u(3)%x_d, z%p%x_d, &
            a1, a2, a3, s, t, n, np)
    else
       do c = 1, 3
          do concurrent (i = 1:n)
             w%u(c)%x(i,1,1,1) = (zc%u(c)%x(i,1,1,1) - &
                  a3 * w%u(c)%x(i,1,1,1) - a2 * wc%u(c)%x(i,1,1,1)) / a1
             xu(c)%x(i,1,1,1) = xu(c)%x(i,1,1,1) + s * w%u(c)%x(i,1,1,1)
             z%u(c)%x(i,1,1,1) = t * z%u(c)%x(i,1,1,1)
          end do
       end do
       do concurrent (i = 1:np)
          w%p%x(i,1,1,1) = (zc%p%x(i,1,1,1) - a3 * w%p%x(i,1,1,1) - &
               a2 * wc%p%x(i,1,1,1)) / a1
          xp%x(i,1,1,1) = xp%x(i,1,1,1) + s * w%p%x(i,1,1,1)
          z%p%x(i,1,1,1) = t * z%p%x(i,1,1,1)
       end do
    end if
  end subroutine solid_mixed_update

  !> x = alpha x.
  subroutine solid_mixed_scale(this, x, alpha)
    class(solid_mixed_t), intent(in) :: this
    type(solid_mixed_vec_t), intent(inout) :: x
    real(kind=rp), intent(in) :: alpha
    integer :: c, n

    n = this%coef_u%dof%size()
    do c = 1, 3
       call field_cmult(x%u(c), alpha, n)
    end do
    call field_cmult(x%p, alpha, this%dm%size())
  end subroutine solid_mixed_scale

end module solid_mixed
