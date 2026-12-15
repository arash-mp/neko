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
!> Matrix-free tangent operator of the solid solver.
module ax_solid
  use num_types, only : rp
  use ax_product, only : ax_t
  use coefs, only : coef_t
  use space, only : space_t
  use mesh, only : mesh_t
  use utils, only : neko_error
  use solid_material, only : solid_material_t
  use solid_operators, only : solid_tangent_apply
  use solid_operators_device, only : device_solid_tangent_apply
  use neko_config, only : NEKO_BCKND_DEVICE
  use device, only : device_get_ptr
  use device_math, only : device_addcol3s2
  use, intrinsic :: iso_c_binding, only : c_ptr, c_null_ptr
  implicit none
  private

  !> Tangent operator \f$ c_m \rho B + K_T(H) \f$ acting on a displacement
  !! increment.
  type, public, extends(ax_t) :: ax_solid_t
     !> Displacement gradient of the linearisation state.
     real(kind=rp), pointer :: H(:, :, :, :, :, :) => null()
     !> Device pointer of H.
     type(c_ptr) :: H_d = c_null_ptr
     !> The material.
     type(solid_material_t), pointer :: mat => null()
     !> Coefficient of the mass term, 0 for a static problem.
     real(kind=rp) :: mass_coef = 0.0_rp
     !> Coefficient of the viscous term: the viscosity times the velocity
     !! change per displacement change, 0 for a static problem.
     real(kind=rp) :: visc_coef = 0.0_rp
     !> Diagonal boundary term bdry_coef * bdry, element-local, if set. On
     !! a device the array must be mapped.
     real(kind=rp), pointer :: bdry(:, :, :, :) => null()
     real(kind=rp) :: bdry_coef = 0.0_rp
   contains
     procedure, pass(this) :: compute => ax_solid_compute
     procedure, pass(this) :: compute_vector => ax_solid_compute_vector
  end type ax_solid_t

contains

  !> The operator couples the three components, a scalar apply is an error.
  subroutine ax_solid_compute(this, w, u, coef, msh, Xh)
    class(ax_solid_t), intent(in) :: this
    type(mesh_t), intent(in) :: msh
    type(space_t), intent(in) :: Xh
    type(coef_t), intent(in) :: coef
    real(kind=rp), intent(inout) :: w(Xh%lx, Xh%ly, Xh%lz, msh%nelv)
    real(kind=rp), intent(in) :: u(Xh%lx, Xh%ly, Xh%lz, msh%nelv)

    call neko_error("ax_solid: only the coupled (vector) apply is defined")
  end subroutine ax_solid_compute

  !> Apply the tangent operator.
  subroutine ax_solid_compute_vector(this, au, av, aw, u, v, w, coef, msh, Xh)
    class(ax_solid_t), intent(in) :: this
    type(space_t), intent(in) :: Xh
    type(mesh_t), intent(in) :: msh
    type(coef_t), intent(in) :: coef
    real(kind=rp), intent(inout) :: au(Xh%lx, Xh%ly, Xh%lz, msh%nelv)
    real(kind=rp), intent(inout) :: av(Xh%lx, Xh%ly, Xh%lz, msh%nelv)
    real(kind=rp), intent(inout) :: aw(Xh%lx, Xh%ly, Xh%lz, msh%nelv)
    real(kind=rp), intent(in) :: u(Xh%lx, Xh%ly, Xh%lz, msh%nelv)
    real(kind=rp), intent(in) :: v(Xh%lx, Xh%ly, Xh%lz, msh%nelv)
    real(kind=rp), intent(in) :: w(Xh%lx, Xh%ly, Xh%lz, msh%nelv)
    real(kind=rp) :: c
    type(c_ptr) :: au_d, av_d, aw_d, u_d, v_d, w_d, bdry_d
    integer :: n

    if (NEKO_BCKND_DEVICE .eq. 1) then
       n = coef%dof%size()
       au_d = device_get_ptr(au)
       av_d = device_get_ptr(av)
       aw_d = device_get_ptr(aw)
       u_d = device_get_ptr(u)
       v_d = device_get_ptr(v)
       w_d = device_get_ptr(w)

       call device_solid_tangent_apply(au_d, av_d, aw_d, u_d, v_d, w_d, &
            this%H_d, this%mat, coef, this%visc_coef)

       c = this%mass_coef * this%mat%rho
       call device_addcol3s2(au_d, coef%B_d, u_d, c, n)
       call device_addcol3s2(av_d, coef%B_d, v_d, c, n)
       call device_addcol3s2(aw_d, coef%B_d, w_d, c, n)

       if (associated(this%bdry)) then
          bdry_d = device_get_ptr(this%bdry)
          call device_addcol3s2(au_d, bdry_d, u_d, this%bdry_coef, n)
          call device_addcol3s2(av_d, bdry_d, v_d, this%bdry_coef, n)
          call device_addcol3s2(aw_d, bdry_d, w_d, this%bdry_coef, n)
       end if
       return
    end if

    call solid_tangent_apply(au, av, aw, u, v, w, this%H, this%mat, coef, &
         this%visc_coef)

    c = this%mass_coef * this%mat%rho
    au = au + c * coef%B * u
    av = av + c * coef%B * v
    aw = aw + c * coef%B * w

    if (associated(this%bdry)) then
       au = au + this%bdry_coef * this%bdry * u
       av = av + this%bdry_coef * this%bdry * v
       aw = aw + this%bdry_coef * this%bdry * w
    end if
  end subroutine ax_solid_compute_vector

end module ax_solid
