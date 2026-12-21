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
       device_solid_viscous_force, device_solid_internal_force_mixed, &
       device_solid_tangent_apply_mixed, device_solid_volume_ratio, &
       device_solid_pressure_force, device_solid_volume_rate, &
       device_solid_volume_change, &
       device_solid_mixed_dot, device_solid_mixed_lanczos, &
       device_solid_mixed_update, device_solid_mixed_precon, &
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
     subroutine hip_solid_mixed_force(fu_d, fv_d, fw_d, c_d, h_d, u_d, v_d, &
          w_d, p_d, dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, law, lambda, mu, &
          c1, c2, kappa, nelv, lx) bind(c, name = 'hip_solid_mixed_force')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: fu_d, fv_d, fw_d, c_d, h_d, u_d, v_d, w_d, p_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d
       type(c_ptr), value :: dsdx_d, dsdy_d, dsdz_d
       type(c_ptr), value :: dtdx_d, dtdy_d, dtdz_d
       type(c_ptr), value :: jacinv_d, w3_d
       integer(c_int) :: law, nelv, lx
       real(c_rp) :: lambda, mu, c1, c2, kappa
     end subroutine hip_solid_mixed_force

     subroutine hip_solid_mixed_tangent(fu_d, fv_d, fw_d, c_d, h_d, u_d, &
          v_d, w_d, p_d, q_d, dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, &
          dsdz_d, dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, law, lambda, mu, &
          c1, c2, kappa, visc, mass, nelv, lx) &
          bind(c, name = 'hip_solid_mixed_tangent')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: fu_d, fv_d, fw_d, c_d, h_d, u_d, v_d, w_d
       type(c_ptr), value :: p_d, q_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d
       type(c_ptr), value :: dsdx_d, dsdy_d, dsdz_d
       type(c_ptr), value :: dtdx_d, dtdy_d, dtdz_d
       type(c_ptr), value :: jacinv_d, w3_d
       integer(c_int) :: law, nelv, lx
       real(c_rp) :: lambda, mu, c1, c2, kappa, visc, mass
     end subroutine hip_solid_mixed_tangent

     subroutine hip_solid_mixed_dot(s_d, a1_d, a2_d, a3_d, ap_d, &
          b1_d, b2_d, b3_d, bp_d, mult_d, multp_d, n, np) &
          bind(c, name = 'hip_solid_mixed_dot')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       type(c_ptr), value :: s_d, a1_d, a2_d, a3_d, ap_d
       type(c_ptr), value :: b1_d, b2_d, b3_d, bp_d, mult_d, multp_d
       integer(c_int) :: n, np
     end subroutine hip_solid_mixed_dot

     subroutine hip_solid_mixed_lanczos(v1_d, v2_d, v3_d, vp_d, &
          z1_d, z2_d, z3_d, zp_d, vc1_d, vc2_d, vc3_d, vcp_d, a, b, n, np) &
          bind(c, name = 'hip_solid_mixed_lanczos')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: v1_d, v2_d, v3_d, vp_d, z1_d, z2_d, z3_d, zp_d
       type(c_ptr), value :: vc1_d, vc2_d, vc3_d, vcp_d
       real(c_rp) :: a, b
       integer(c_int) :: n, np
     end subroutine hip_solid_mixed_lanczos

     subroutine hip_solid_mixed_update(x1_d, x2_d, x3_d, xp_d, &
          w1_d, w2_d, w3_d, wp_d, wc1_d, wc2_d, wc3_d, wcp_d, &
          zc1_d, zc2_d, zc3_d, zcp_d, z1_d, z2_d, z3_d, zp_d, &
          a1, a2, a3, s, t, n, np) &
          bind(c, name = 'hip_solid_mixed_update')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: x1_d, x2_d, x3_d, xp_d, w1_d, w2_d, w3_d, wp_d
       type(c_ptr), value :: wc1_d, wc2_d, wc3_d, wcp_d
       type(c_ptr), value :: zc1_d, zc2_d, zc3_d, zcp_d
       type(c_ptr), value :: z1_d, z2_d, z3_d, zp_d
       real(c_rp) :: a1, a2, a3, s, t
       integer(c_int) :: n, np
     end subroutine hip_solid_mixed_update

     subroutine hip_solid_mixed_precon(z_d, r_d, zl_d, binv_d, omsk_d, &
          sbi_d, am, al, n) bind(c, name = 'hip_solid_mixed_precon')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: z_d, r_d, zl_d, binv_d, omsk_d, sbi_d
       real(c_rp) :: am, al
       integer(c_int) :: n
     end subroutine hip_solid_mixed_precon

     subroutine hip_solid_volume_ratio(j_d, h_d, n) &
          bind(c, name = 'hip_solid_volume_ratio')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       type(c_ptr), value :: j_d, h_d
       integer(c_int) :: n
     end subroutine hip_solid_volume_ratio

     subroutine hip_solid_pressure_force(fu_d, fv_d, fw_d, q_d, h_d, &
          dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, nelv, lx) &
          bind(c, name = 'hip_solid_pressure_force')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       type(c_ptr), value :: fu_d, fv_d, fw_d, q_d, h_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d
       type(c_ptr), value :: dsdz_d, dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d
       integer(c_int) :: nelv, lx
     end subroutine hip_solid_pressure_force

     subroutine hip_solid_volume_rate(c_d, u_d, v_d, w_d, h_d, &
          dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, nelv, lx) &
          bind(c, name = 'hip_solid_volume_rate')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       type(c_ptr), value :: c_d, u_d, v_d, w_d, h_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d
       type(c_ptr), value :: dsdz_d, dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d
       integer(c_int) :: nelv, lx
     end subroutine hip_solid_volume_rate

     subroutine hip_solid_volume_change(c_d, h_d, u_d, v_d, w_d, &
          dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, nelv, lx) &
          bind(c, name = 'hip_solid_volume_change')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       type(c_ptr), value :: c_d, h_d, u_d, v_d, w_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d
       type(c_ptr), value :: dsdz_d, dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d
       integer(c_int) :: nelv, lx
     end subroutine hip_solid_volume_change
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
     subroutine cuda_solid_mixed_force(fu_d, fv_d, fw_d, c_d, h_d, u_d, v_d, &
          w_d, p_d, dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, law, lambda, mu, &
          c1, c2, kappa, nelv, lx) bind(c, name = 'cuda_solid_mixed_force')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: fu_d, fv_d, fw_d, c_d, h_d, u_d, v_d, w_d, p_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d
       type(c_ptr), value :: dsdx_d, dsdy_d, dsdz_d
       type(c_ptr), value :: dtdx_d, dtdy_d, dtdz_d
       type(c_ptr), value :: jacinv_d, w3_d
       integer(c_int) :: law, nelv, lx
       real(c_rp) :: lambda, mu, c1, c2, kappa
     end subroutine cuda_solid_mixed_force

     subroutine cuda_solid_mixed_tangent(fu_d, fv_d, fw_d, c_d, h_d, u_d, &
          v_d, w_d, p_d, q_d, dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, &
          dsdz_d, dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, law, lambda, mu, &
          c1, c2, kappa, visc, mass, nelv, lx) &
          bind(c, name = 'cuda_solid_mixed_tangent')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: fu_d, fv_d, fw_d, c_d, h_d, u_d, v_d, w_d
       type(c_ptr), value :: p_d, q_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d
       type(c_ptr), value :: dsdx_d, dsdy_d, dsdz_d
       type(c_ptr), value :: dtdx_d, dtdy_d, dtdz_d
       type(c_ptr), value :: jacinv_d, w3_d
       integer(c_int) :: law, nelv, lx
       real(c_rp) :: lambda, mu, c1, c2, kappa, visc, mass
     end subroutine cuda_solid_mixed_tangent

     subroutine cuda_solid_mixed_dot(s_d, a1_d, a2_d, a3_d, ap_d, &
          b1_d, b2_d, b3_d, bp_d, mult_d, multp_d, n, np) &
          bind(c, name = 'cuda_solid_mixed_dot')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       type(c_ptr), value :: s_d, a1_d, a2_d, a3_d, ap_d
       type(c_ptr), value :: b1_d, b2_d, b3_d, bp_d, mult_d, multp_d
       integer(c_int) :: n, np
     end subroutine cuda_solid_mixed_dot

     subroutine cuda_solid_mixed_lanczos(v1_d, v2_d, v3_d, vp_d, &
          z1_d, z2_d, z3_d, zp_d, vc1_d, vc2_d, vc3_d, vcp_d, a, b, n, np) &
          bind(c, name = 'cuda_solid_mixed_lanczos')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: v1_d, v2_d, v3_d, vp_d, z1_d, z2_d, z3_d, zp_d
       type(c_ptr), value :: vc1_d, vc2_d, vc3_d, vcp_d
       real(c_rp) :: a, b
       integer(c_int) :: n, np
     end subroutine cuda_solid_mixed_lanczos

     subroutine cuda_solid_mixed_update(x1_d, x2_d, x3_d, xp_d, &
          w1_d, w2_d, w3_d, wp_d, wc1_d, wc2_d, wc3_d, wcp_d, &
          zc1_d, zc2_d, zc3_d, zcp_d, z1_d, z2_d, z3_d, zp_d, &
          a1, a2, a3, s, t, n, np) &
          bind(c, name = 'cuda_solid_mixed_update')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: x1_d, x2_d, x3_d, xp_d, w1_d, w2_d, w3_d, wp_d
       type(c_ptr), value :: wc1_d, wc2_d, wc3_d, wcp_d
       type(c_ptr), value :: zc1_d, zc2_d, zc3_d, zcp_d
       type(c_ptr), value :: z1_d, z2_d, z3_d, zp_d
       real(c_rp) :: a1, a2, a3, s, t
       integer(c_int) :: n, np
     end subroutine cuda_solid_mixed_update

     subroutine cuda_solid_mixed_precon(z_d, r_d, zl_d, binv_d, omsk_d, &
          sbi_d, am, al, n) bind(c, name = 'cuda_solid_mixed_precon')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       import c_rp
       type(c_ptr), value :: z_d, r_d, zl_d, binv_d, omsk_d, sbi_d
       real(c_rp) :: am, al
       integer(c_int) :: n
     end subroutine cuda_solid_mixed_precon

     subroutine cuda_solid_volume_ratio(j_d, h_d, n) &
          bind(c, name = 'cuda_solid_volume_ratio')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       type(c_ptr), value :: j_d, h_d
       integer(c_int) :: n
     end subroutine cuda_solid_volume_ratio

     subroutine cuda_solid_pressure_force(fu_d, fv_d, fw_d, q_d, h_d, &
          dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, nelv, lx) &
          bind(c, name = 'cuda_solid_pressure_force')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       type(c_ptr), value :: fu_d, fv_d, fw_d, q_d, h_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d
       type(c_ptr), value :: dsdz_d, dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d
       integer(c_int) :: nelv, lx
     end subroutine cuda_solid_pressure_force

     subroutine cuda_solid_volume_rate(c_d, u_d, v_d, w_d, h_d, &
          dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, nelv, lx) &
          bind(c, name = 'cuda_solid_volume_rate')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       type(c_ptr), value :: c_d, u_d, v_d, w_d, h_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d
       type(c_ptr), value :: dsdz_d, dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d
       integer(c_int) :: nelv, lx
     end subroutine cuda_solid_volume_rate

     subroutine cuda_solid_volume_change(c_d, h_d, u_d, v_d, w_d, &
          dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d, dsdz_d, &
          dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d, nelv, lx) &
          bind(c, name = 'cuda_solid_volume_change')
       use, intrinsic :: iso_c_binding, only : c_ptr, c_int
       type(c_ptr), value :: c_d, h_d, u_d, v_d, w_d
       type(c_ptr), value :: dx_d, drdx_d, drdy_d, drdz_d, dsdx_d, dsdy_d
       type(c_ptr), value :: dsdz_d, dtdx_d, dtdy_d, dtdz_d, jacinv_d, w3_d
       integer(c_int) :: nelv, lx
     end subroutine cuda_solid_volume_change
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

  !> Internal force of an incompressible material and the volume
  !! constraint at the nodes, see `solid_internal_force_mixed`.
  !! @param fx_d, fy_d, fz_d Element-local (unassembled) internal force.
  !! @param c_d Minus the volume change times the mass matrix at every
  !! node.
  !! @param h_d Displacement gradient at every node, (3, 3, node), updated
  !! on exit.
  !! @param u_d, v_d, w_d Displacement.
  !! @param p_d Pressure at the nodes of the displacement.
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  subroutine device_solid_internal_force_mixed(fx_d, fy_d, fz_d, c_d, h_d, &
       u_d, v_d, w_d, p_d, mat, coef)
    type(c_ptr), intent(in) :: fx_d, fy_d, fz_d, c_d, h_d, u_d, v_d, w_d
    type(c_ptr), intent(in) :: p_d
    type(solid_material_t), intent(in) :: mat
    type(coef_t), intent(in) :: coef

    if (coef%msh%nelv .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_mixed_force(fx_d, fy_d, fz_d, c_d, h_d, u_d, v_d, w_d, &
         p_d, coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, mat%law, mat%lambda, mat%mu, &
         mat%c1, mat%c2, mat%kappa, coef%msh%nelv, coef%Xh%lx)
#elif HAVE_CUDA
    call cuda_solid_mixed_force(fx_d, fy_d, fz_d, c_d, h_d, u_d, v_d, w_d, &
         p_d, coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, mat%law, mat%lambda, mat%mu, &
         mat%c1, mat%c2, mat%kappa, coef%msh%nelv, coef%Xh%lx)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_internal_force_mixed

  !> Tangent of an incompressible material applied to an increment of the
  !! displacement and of the pressure, without its mass term, see
  !! `solid_tangent_apply_mixed`.
  !! @param au_d, av_d, aw_d Element-local (unassembled) displacement part.
  !! @param ac_d Pressure part at the nodes of the displacement.
  !! @param u_d, v_d, w_d Displacement increment.
  !! @param q_d Pressure increment at the nodes of the displacement.
  !! @param h_d Displacement gradient of the linearisation state,
  !! (3, 3, node).
  !! @param p_d Pressure of the linearisation state at the nodes of the
  !! displacement.
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  !! @param eta Coefficient of the viscous term, 0 for none.
  !! @param mass Coefficient of the mass term, mass times the mass matrix
  !! times the displacement increment, which is added to the result.
  subroutine device_solid_tangent_apply_mixed(au_d, av_d, aw_d, ac_d, u_d, &
       v_d, w_d, q_d, h_d, p_d, mat, coef, eta, mass)
    type(c_ptr), intent(in) :: au_d, av_d, aw_d, ac_d, u_d, v_d, w_d, q_d
    type(c_ptr), intent(in) :: h_d, p_d
    type(solid_material_t), intent(in) :: mat
    type(coef_t), intent(in) :: coef
    real(kind=rp), intent(in) :: eta
    real(kind=rp), intent(in) :: mass

    if (coef%msh%nelv .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_mixed_tangent(au_d, av_d, aw_d, ac_d, h_d, u_d, v_d, &
         w_d, p_d, q_d, coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, &
         coef%drdz_d, coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, mat%law, mat%lambda, mat%mu, &
         mat%c1, mat%c2, mat%kappa, eta, mass, coef%msh%nelv, coef%Xh%lx)
#elif HAVE_CUDA
    call cuda_solid_mixed_tangent(au_d, av_d, aw_d, ac_d, h_d, u_d, v_d, &
         w_d, p_d, q_d, coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, &
         coef%drdz_d, coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, mat%law, mat%lambda, mat%mu, &
         mat%c1, mat%c2, mat%kappa, eta, mass, coef%msh%nelv, coef%Xh%lx)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_tangent_apply_mixed

  !> Volume ratio \f$ J = \det (I + H) \f$ at n nodes.
  !! @param j_d The volume ratio.
  !! @param h_d Displacement gradient, (3, 3, node).
  subroutine device_solid_volume_ratio(j_d, h_d, n)
    type(c_ptr), intent(in) :: j_d, h_d
    integer, intent(in) :: n

    if (n .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_volume_ratio(j_d, h_d, n)
#elif HAVE_CUDA
    call cuda_solid_volume_ratio(j_d, h_d, n)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_volume_ratio

  !> Force of a pressure field on the displacement at a fixed geometry, see
  !! `solid_pressure_force`.
  !! @param fx_d, fy_d, fz_d Element-local (unassembled) force.
  !! @param q_d Pressure at the nodes of the displacement.
  !! @param h_d Displacement gradient of the geometry, (3, 3, node).
  !! @param coef Coefficients of the reference configuration.
  subroutine device_solid_pressure_force(fx_d, fy_d, fz_d, q_d, h_d, coef)
    type(c_ptr), intent(in) :: fx_d, fy_d, fz_d, q_d, h_d
    type(coef_t), intent(in) :: coef

    if (coef%msh%nelv .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_pressure_force(fx_d, fy_d, fz_d, q_d, h_d, &
         coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, coef%msh%nelv, coef%Xh%lx)
#elif HAVE_CUDA
    call cuda_solid_pressure_force(fx_d, fy_d, fz_d, q_d, h_d, &
         coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, coef%msh%nelv, coef%Xh%lx)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_pressure_force

  !> Rate of the volume change of a velocity field at a fixed geometry, see
  !! `solid_volume_rate`.
  !! @param c_d The result at the nodes of the displacement.
  !! @param u_d, v_d, w_d The velocity or displacement increment.
  !! @param h_d Displacement gradient of the geometry, (3, 3, node).
  !! @param coef Coefficients of the reference configuration.
  subroutine device_solid_volume_rate(c_d, u_d, v_d, w_d, h_d, coef)
    type(c_ptr), intent(in) :: c_d, u_d, v_d, w_d, h_d
    type(coef_t), intent(in) :: coef

    if (coef%msh%nelv .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_volume_rate(c_d, u_d, v_d, w_d, h_d, &
         coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, coef%msh%nelv, coef%Xh%lx)
#elif HAVE_CUDA
    call cuda_solid_volume_rate(c_d, u_d, v_d, w_d, h_d, &
         coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, coef%msh%nelv, coef%Xh%lx)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_volume_rate

  !> Volume change of a displacement field, see `solid_volume_change`. An
  !! inverted element is not detected on a device.
  !! @param c_d The volume change at the nodes of the displacement.
  !! @param h_d Displacement gradient, (3, 3, node), updated.
  !! @param u_d, v_d, w_d Displacement.
  !! @param coef Coefficients of the reference configuration.
  subroutine device_solid_volume_change(c_d, h_d, u_d, v_d, w_d, coef)
    type(c_ptr), intent(in) :: c_d, h_d, u_d, v_d, w_d
    type(coef_t), intent(in) :: coef

    if (coef%msh%nelv .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_volume_change(c_d, h_d, u_d, v_d, w_d, &
         coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, coef%msh%nelv, coef%Xh%lx)
#elif HAVE_CUDA
    call cuda_solid_volume_change(c_d, h_d, u_d, v_d, w_d, &
         coef%Xh%dx_d, coef%drdx_d, coef%drdy_d, coef%drdz_d, &
         coef%dsdx_d, coef%dsdy_d, coef%dsdz_d, &
         coef%dtdx_d, coef%dtdy_d, coef%dtdz_d, &
         coef%jacinv_d, coef%Xh%w3_d, coef%msh%nelv, coef%Xh%lx)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_volume_change

  !> Pointwise terms of the inner product of two vectors of displacement
  !! (n values per component) and pressure (np values), with the
  !! multiplicities, in s (n values).
  subroutine device_solid_mixed_dot(s_d, a1_d, a2_d, a3_d, ap_d, b1_d, &
       b2_d, b3_d, bp_d, mult_d, multp_d, n, np)
    type(c_ptr), intent(in) :: s_d, a1_d, a2_d, a3_d, ap_d
    type(c_ptr), intent(in) :: b1_d, b2_d, b3_d, bp_d, mult_d, multp_d
    integer, intent(in) :: n, np

    if (n .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_mixed_dot(s_d, a1_d, a2_d, a3_d, ap_d, b1_d, b2_d, &
         b3_d, bp_d, mult_d, multp_d, n, np)
#elif HAVE_CUDA
    call cuda_solid_mixed_dot(s_d, a1_d, a2_d, a3_d, ap_d, b1_d, b2_d, &
         b3_d, bp_d, mult_d, multp_d, n, np)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_mixed_dot

  !> Lanczos step on displacement and pressure at once,
  !! \f$ v = a v + z + b v_c \f$.
  subroutine device_solid_mixed_lanczos(v1_d, v2_d, v3_d, vp_d, z1_d, &
       z2_d, z3_d, zp_d, vc1_d, vc2_d, vc3_d, vcp_d, a, b, n, np)
    type(c_ptr), intent(in) :: v1_d, v2_d, v3_d, vp_d, z1_d, z2_d, z3_d, zp_d
    type(c_ptr), intent(in) :: vc1_d, vc2_d, vc3_d, vcp_d
    real(kind=rp), intent(in) :: a, b
    integer, intent(in) :: n, np

    if (n .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_mixed_lanczos(v1_d, v2_d, v3_d, vp_d, z1_d, z2_d, z3_d, &
         zp_d, vc1_d, vc2_d, vc3_d, vcp_d, a, b, n, np)
#elif HAVE_CUDA
    call cuda_solid_mixed_lanczos(v1_d, v2_d, v3_d, vp_d, z1_d, z2_d, &
         z3_d, zp_d, vc1_d, vc2_d, vc3_d, vcp_d, a, b, n, np)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_mixed_lanczos

  !> Search direction \f$ w = (z_c - a_3 w - a_2 w_c) / a_1 \f$, solution
  !! \f$ x = x + s w \f$ and scaling \f$ z = t z \f$ on displacement and
  !! pressure at once.
  subroutine device_solid_mixed_update(x1_d, x2_d, x3_d, xp_d, w1_d, w2_d, &
       w3_d, wp_d, wc1_d, wc2_d, wc3_d, wcp_d, zc1_d, zc2_d, zc3_d, zcp_d, &
       z1_d, z2_d, z3_d, zp_d, a1, a2, a3, s, t, n, np)
    type(c_ptr), intent(in) :: x1_d, x2_d, x3_d, xp_d, w1_d, w2_d, w3_d, wp_d
    type(c_ptr), intent(in) :: wc1_d, wc2_d, wc3_d, wcp_d
    type(c_ptr), intent(in) :: zc1_d, zc2_d, zc3_d, zcp_d
    type(c_ptr), intent(in) :: z1_d, z2_d, z3_d, zp_d
    real(kind=rp), intent(in) :: a1, a2, a3, s, t
    integer, intent(in) :: n, np

    if (n .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_mixed_update(x1_d, x2_d, x3_d, xp_d, w1_d, w2_d, w3_d, &
         wp_d, wc1_d, wc2_d, wc3_d, wcp_d, zc1_d, zc2_d, zc3_d, zcp_d, z1_d, &
         z2_d, z3_d, zp_d, a1, a2, a3, s, t, n, np)
#elif HAVE_CUDA
    call cuda_solid_mixed_update(x1_d, x2_d, x3_d, xp_d, w1_d, w2_d, w3_d, &
         wp_d, wc1_d, wc2_d, wc3_d, wcp_d, zc1_d, zc2_d, zc3_d, zcp_d, z1_d, &
         z2_d, z3_d, zp_d, a1, a2, a3, s, t, n, np)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_mixed_update

  !> Pressure preconditioner from its parts,
  !! \f$ z = (a_m B^{-1} r + a_l z_l) o + s r \f$.
  subroutine device_solid_mixed_precon(z_d, r_d, zl_d, binv_d, omsk_d, &
       sbi_d, am, al, n)
    type(c_ptr), intent(in) :: z_d, r_d, zl_d, binv_d, omsk_d, sbi_d
    real(kind=rp), intent(in) :: am, al
    integer, intent(in) :: n

    if (n .eq. 0) return

#ifdef HAVE_HIP
    call hip_solid_mixed_precon(z_d, r_d, zl_d, binv_d, omsk_d, sbi_d, am, &
         al, n)
#elif HAVE_CUDA
    call cuda_solid_mixed_precon(z_d, r_d, zl_d, binv_d, omsk_d, sbi_d, &
         am, al, n)
#else
    call neko_error('solid: the device backend must be CUDA or HIP')
#endif
  end subroutine device_solid_mixed_precon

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
