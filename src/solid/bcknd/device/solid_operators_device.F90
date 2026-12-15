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
!
!> Spectral element kernels of the solid solver (device).
!! @details The device counterparts of the routines in `solid_operators`.
!! Kernels exist for CUDA and HIP.
module solid_operators_device
  use num_types, only : rp, c_rp
  use coefs, only : coef_t
  use solid_material, only : solid_material_t
  use utils, only : neko_error
  use, intrinsic :: iso_c_binding, only : c_ptr, c_int
  implicit none
  private

  public :: device_solid_internal_force, device_solid_tangent_apply, &
       device_solid_viscous_force, &
       device_solid_cheby_start, device_solid_cheby_step

#ifdef HAVE_HIP
  interface
     subroutine hip_solid_internal_force(fu_d, fv_d, fw_d, h_d, u_d, v_d, w_d, &
          dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, law, lambda, mu, &
          c1, c2, kappa, nelv, lx) bind(c, name = 'hip_solid_internal_force')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: fu_d, fv_d, fw_d, h_d, u_d, v_d, w_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d
       type(c_ptr), value :: dsdx_d, dsdy_d, dsdz_d
       type(c_ptr), value :: dtdx_d, dtdy_d, dtdz_d
       type(c_ptr), value :: jacinv_d, w3_d
       integer(c_int) :: law, nelv, lx
       real(c_rp) :: lambda, mu, c1, c2, kappa
     end subroutine hip_solid_internal_force

     subroutine hip_solid_tangent_apply(fu_d, fv_d, fw_d, h_d, u_d, v_d, w_d, &
          dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, law, lambda, mu, &
          c1, c2, kappa, visc, mode, nelv, lx) &
          bind(c, name = 'hip_solid_tangent_apply')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: fu_d, fv_d, fw_d, h_d, u_d, v_d, w_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d
       type(c_ptr), value :: dsdx_d, dsdy_d, dsdz_d
       type(c_ptr), value :: dtdx_d, dtdy_d, dtdz_d
       type(c_ptr), value :: jacinv_d, w3_d
       integer(c_int) :: law, mode, nelv, lx
       real(c_rp) :: lambda, mu, c1, c2, kappa, visc
     end subroutine hip_solid_tangent_apply
  end interface
  interface
     subroutine hip_solid_cheby_start(z1_d, z2_d, z3_d, d1_d, d2_d, d3_d, &
          r1_d, r2_d, r3_d, dinv1_d, dinv2_d, dinv3_d, b, n) &
          bind(c, name = 'hip_solid_cheby_start')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: z1_d, z2_d, z3_d, d1_d, d2_d, d3_d
       type(c_ptr), value :: r1_d, r2_d, r3_d, dinv1_d, dinv2_d, dinv3_d
       real(c_rp) :: b
       integer(c_int) :: n
     end subroutine hip_solid_cheby_start
  end interface

  interface
     subroutine hip_solid_cheby_step(z1_d, z2_d, z3_d, d1_d, d2_d, d3_d, &
          r1_d, r2_d, r3_d, w1_d, w2_d, w3_d, dinv1_d, dinv2_d, dinv3_d, &
          a, b, n) bind(c, name = 'hip_solid_cheby_step')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: z1_d, z2_d, z3_d, d1_d, d2_d, d3_d
       type(c_ptr), value :: r1_d, r2_d, r3_d, w1_d, w2_d, w3_d
       type(c_ptr), value :: dinv1_d, dinv2_d, dinv3_d
       real(c_rp) :: a, b
       integer(c_int) :: n
     end subroutine hip_solid_cheby_step
  end interface
#elif HAVE_CUDA
  interface
     subroutine cuda_solid_internal_force(fu_d, fv_d, fw_d, h_d, u_d, v_d, w_d, &
          dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, law, lambda, mu, &
          c1, c2, kappa, nelv, lx) bind(c, name = 'cuda_solid_internal_force')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: fu_d, fv_d, fw_d, h_d, u_d, v_d, w_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d
       type(c_ptr), value :: dsdx_d, dsdy_d, dsdz_d
       type(c_ptr), value :: dtdx_d, dtdy_d, dtdz_d
       type(c_ptr), value :: jacinv_d, w3_d
       integer(c_int) :: law, nelv, lx
       real(c_rp) :: lambda, mu, c1, c2, kappa
     end subroutine cuda_solid_internal_force

     subroutine cuda_solid_tangent_apply(fu_d, fv_d, fw_d, h_d, u_d, v_d, w_d, &
          dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, law, lambda, mu, &
          c1, c2, kappa, visc, mode, nelv, lx) &
          bind(c, name = 'cuda_solid_tangent_apply')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: fu_d, fv_d, fw_d, h_d, u_d, v_d, w_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d
       type(c_ptr), value :: dsdx_d, dsdy_d, dsdz_d
       type(c_ptr), value :: dtdx_d, dtdy_d, dtdz_d
       type(c_ptr), value :: jacinv_d, w3_d
       integer(c_int) :: law, mode, nelv, lx
       real(c_rp) :: lambda, mu, c1, c2, kappa, visc
     end subroutine cuda_solid_tangent_apply
  end interface

  interface
     subroutine cuda_solid_cheby_start(z1_d, z2_d, z3_d, d1_d, d2_d, d3_d, &
          r1_d, r2_d, r3_d, dinv1_d, dinv2_d, dinv3_d, b, n) &
          bind(c, name = 'cuda_solid_cheby_start')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: z1_d, z2_d, z3_d, d1_d, d2_d, d3_d
       type(c_ptr), value :: r1_d, r2_d, r3_d, dinv1_d, dinv2_d, dinv3_d
       real(c_rp) :: b
       integer(c_int) :: n
     end subroutine cuda_solid_cheby_start
  end interface

  interface
     subroutine cuda_solid_cheby_step(z1_d, z2_d, z3_d, d1_d, d2_d, d3_d, &
          r1_d, r2_d, r3_d, w1_d, w2_d, w3_d, dinv1_d, dinv2_d, dinv3_d, &
          a, b, n) bind(c, name = 'cuda_solid_cheby_step')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: z1_d, z2_d, z3_d, d1_d, d2_d, d3_d
       type(c_ptr), value :: r1_d, r2_d, r3_d, w1_d, w2_d, w3_d
       type(c_ptr), value :: dinv1_d, dinv2_d, dinv3_d
       real(c_rp) :: a, b
       integer(c_int) :: n
     end subroutine cuda_solid_cheby_step
  end interface
#endif

contains

  !> Internal force \f$ \int_{\Omega_0} P(H) : \nabla_0 \phi \f$.
  !! @param fx_d, fy_d, fz_d Element-local (unassembled) internal force.
  !! @param h_d Displacement gradient at every node, (3, 3, node), updated
  !! on exit.
  !! @param u_d, v_d, w_d Displacement.
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  subroutine device_solid_internal_force(fx_d, fy_d, fz_d, h_d, u_d, v_d, &
       w_d, mat, coef)
    type(c_ptr), intent(in) :: fx_d, fy_d, fz_d, h_d, u_d, v_d, w_d
    type(solid_material_t), intent(in) :: mat
    type(coef_t), intent(in) :: coef

    ! A rank without solid elements has nothing to launch
    if (coef%msh%nelv .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_internal_force(fx_d, fy_d, fz_d, h_d, u_d, v_d, w_d, &
         coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, mat%law, mat%lambda, mat%mu, &
         mat%c1, mat%c2, mat%kappa, coef%msh%nelv, coef%Xh%lx)
#elif HAVE_CUDA
    call cuda_solid_internal_force(fx_d, fy_d, fz_d, h_d, u_d, v_d, w_d, &
         coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, mat%law, mat%lambda, mat%mu, &
         mat%c1, mat%c2, mat%kappa, coef%msh%nelv, coef%Xh%lx)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_internal_force

  !> Tangent stiffness applied to a displacement increment.
  !! @param au_d, av_d, aw_d Element-local (unassembled) result.
  !! @param u_d, v_d, w_d Displacement increment.
  !! @param h_d Displacement gradient of the linearisation state,
  !! (3, 3, node).
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  !! @param eta Coefficient of the viscous term: the viscosity times the
  !! velocity change per displacement change of the time scheme, 0 for
  !! none.
  subroutine device_solid_tangent_apply(au_d, av_d, aw_d, u_d, v_d, w_d, &
       h_d, mat, coef, eta)
    type(c_ptr), intent(in) :: au_d, av_d, aw_d, u_d, v_d, w_d, h_d
    type(solid_material_t), intent(in) :: mat
    type(coef_t), intent(in) :: coef
    real(kind=rp), intent(in) :: eta

    call stress_divergence(au_d, av_d, aw_d, u_d, v_d, w_d, h_d, mat, &
         coef, eta, 1)
  end subroutine device_solid_tangent_apply

  !> Add the viscous force of a velocity field, with the viscosity of the
  !! material, see `solid_viscous_force`.
  !! @param fx_d, fy_d, fz_d Element-local (unassembled) force, incremented.
  !! @param u_d, v_d, w_d Velocity.
  !! @param h_d Displacement gradient of the state, (3, 3, node).
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  subroutine device_solid_viscous_force(fx_d, fy_d, fz_d, u_d, v_d, w_d, &
       h_d, mat, coef)
    type(c_ptr), intent(in) :: fx_d, fy_d, fz_d, u_d, v_d, w_d, h_d
    type(solid_material_t), intent(in) :: mat
    type(coef_t), intent(in) :: coef

    call stress_divergence(fx_d, fy_d, fz_d, u_d, v_d, w_d, h_d, mat, &
         coef, mat%visc, 2)
  end subroutine device_solid_viscous_force

  !> Launch the tangent kernel (mode 1) or the viscous force kernel
  !! (mode 2).
  subroutine stress_divergence(au_d, av_d, aw_d, u_d, v_d, w_d, h_d, mat, &
       coef, eta, mode)
    type(c_ptr), intent(in) :: au_d, av_d, aw_d, u_d, v_d, w_d, h_d
    type(solid_material_t), intent(in) :: mat
    type(coef_t), intent(in) :: coef
    real(kind=rp), intent(in) :: eta
    integer, intent(in) :: mode

    if (coef%msh%nelv .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_tangent_apply(au_d, av_d, aw_d, h_d, u_d, v_d, w_d, &
         coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, mat%law, mat%lambda, mat%mu, &
         mat%c1, mat%c2, mat%kappa, eta, mode, coef%msh%nelv, coef%Xh%lx)
#elif HAVE_CUDA
    call cuda_solid_tangent_apply(au_d, av_d, aw_d, h_d, u_d, v_d, w_d, &
         coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, mat%law, mat%lambda, mat%mu, &
         mat%c1, mat%c2, mat%kappa, eta, mode, coef%msh%nelv, coef%Xh%lx)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine stress_divergence

  !> First step of a Chebyshev smoother on the three components at once,
  !! \f$ d = b D^{-1} r \f$ and \f$ z = z + d \f$.
  subroutine device_solid_cheby_start(z1_d, z2_d, z3_d, d1_d, d2_d, d3_d, &
       r1_d, r2_d, r3_d, dinv1_d, dinv2_d, dinv3_d, b, n)
    type(c_ptr), intent(in) :: z1_d, z2_d, z3_d, d1_d, d2_d, d3_d
    type(c_ptr), intent(in) :: r1_d, r2_d, r3_d, dinv1_d, dinv2_d, dinv3_d
    real(kind=rp), intent(in) :: b
    integer, intent(in) :: n

    if (n .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_cheby_start(z1_d, z2_d, z3_d, d1_d, d2_d, d3_d, &
         r1_d, r2_d, r3_d, dinv1_d, dinv2_d, dinv3_d, b, n)
#elif HAVE_CUDA
    call cuda_solid_cheby_start(z1_d, z2_d, z3_d, d1_d, d2_d, d3_d, &
         r1_d, r2_d, r3_d, dinv1_d, dinv2_d, dinv3_d, b, n)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_cheby_start

  !> Step of a Chebyshev smoother on the three components at once,
  !! \f$ r = r - w \f$, \f$ d = a d + b D^{-1} r \f$ and
  !! \f$ z = z + d \f$.
  subroutine device_solid_cheby_step(z1_d, z2_d, z3_d, d1_d, d2_d, d3_d, &
       r1_d, r2_d, r3_d, w1_d, w2_d, w3_d, dinv1_d, dinv2_d, dinv3_d, a, b, n)
    type(c_ptr), intent(in) :: z1_d, z2_d, z3_d, d1_d, d2_d, d3_d
    type(c_ptr), intent(in) :: r1_d, r2_d, r3_d, w1_d, w2_d, w3_d
    type(c_ptr), intent(in) :: dinv1_d, dinv2_d, dinv3_d
    real(kind=rp), intent(in) :: a, b
    integer, intent(in) :: n

    if (n .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_cheby_step(z1_d, z2_d, z3_d, d1_d, d2_d, d3_d, &
         r1_d, r2_d, r3_d, w1_d, w2_d, w3_d, dinv1_d, dinv2_d, dinv3_d, &
         a, b, n)
#elif HAVE_CUDA
    call cuda_solid_cheby_step(z1_d, z2_d, z3_d, d1_d, d2_d, d3_d, &
         r1_d, r2_d, r3_d, w1_d, w2_d, w3_d, dinv1_d, dinv2_d, dinv3_d, &
         a, b, n)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_cheby_step

end module solid_operators_device
