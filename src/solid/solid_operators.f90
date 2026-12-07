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
!> Spectral element kernels of the solid solver (CPU).
!! @details All integrals are over the reference configuration, so `coef`
!! is the coefficient object of the undeformed solid mesh.
module solid_operators
  use num_types, only : rp
  use coefs, only : coef_t
  use solid_material, only : solid_material_t, solid_material_stress, &
       solid_material_tangent
  implicit none
  private

  public :: solid_internal_force, solid_tangent_apply

contains

  !> Internal force \f$ \int_{\Omega_0} P(H) : \nabla_0 \phi \f$.
  !! @param fx, fy, fz Element-local (unassembled) internal force.
  !! @param H Displacement gradient at every node, updated on exit.
  !! @param dx, dy, dz Displacement.
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  subroutine solid_internal_force(fx, fy, fz, H, dx, dy, dz, mat, coef)
    type(coef_t), intent(in) :: coef
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(inout), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: fx, fy, fz
    real(kind=rp), intent(inout) :: H(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv)
    real(kind=rp), intent(in), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: dx, dy, dz
    real(kind=rp) :: P(3, 3, coef%Xh%lx, coef%Xh%lx, coef%Xh%lx)
    integer :: e, i, j, k

    do e = 1, coef%msh%nelv
       call element_gradient(H(:, :, :, :, :, e), dx(:, :, :, e), &
            dy(:, :, :, e), dz(:, :, :, e), coef, e)
       do k = 1, coef%Xh%lx
          do j = 1, coef%Xh%lx
             do i = 1, coef%Xh%lx
                call solid_material_stress(mat, H(:, :, i, j, k, e), &
                     P(:, :, i, j, k))
             end do
          end do
       end do
       call element_weak_divergence(fx(:, :, :, e), fy(:, :, :, e), &
            fz(:, :, :, e), P, coef, e)
    end do
  end subroutine solid_internal_force

  !> Tangent stiffness applied to a displacement increment.
  !! @param au, av, aw Element-local (unassembled) result.
  !! @param u, v, w Displacement increment.
  !! @param H Displacement gradient of the linearisation state.
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  subroutine solid_tangent_apply(au, av, aw, u, v, w, H, mat, coef)
    type(coef_t), intent(in) :: coef
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(inout), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: au, av, aw
    real(kind=rp), intent(in), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: u, v, w
    real(kind=rp), intent(in) :: H(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv)
    real(kind=rp) :: dH(3, 3, coef%Xh%lx, coef%Xh%lx, coef%Xh%lx)
    real(kind=rp) :: dP(3, 3, coef%Xh%lx, coef%Xh%lx, coef%Xh%lx)
    integer :: e, i, j, k

    do e = 1, coef%msh%nelv
       call element_gradient(dH, u(:, :, :, e), v(:, :, :, e), &
            w(:, :, :, e), coef, e)
       do k = 1, coef%Xh%lx
          do j = 1, coef%Xh%lx
             do i = 1, coef%Xh%lx
                call solid_material_tangent(mat, H(:, :, i, j, k, e), &
                     dH(:, :, i, j, k), dP(:, :, i, j, k))
             end do
          end do
       end do
       call element_weak_divergence(au(:, :, :, e), av(:, :, :, e), &
            aw(:, :, :, e), dP, coef, e)
    end do
  end subroutine solid_tangent_apply

  !> Gradient of a vector field in one element,
  !! G(a, j) = d u_a / d X_j.
  subroutine element_gradient(G, u, v, w, coef, e)
    type(coef_t), intent(in) :: coef
    integer, intent(in) :: e
    real(kind=rp), intent(inout) :: G(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx)
    real(kind=rp), intent(in), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx) :: u, v, w
    real(kind=rp) :: ur(3), us(3), ut(3)
    integer :: i, j, k, l, lx

    lx = coef%Xh%lx
    associate (D => coef%Xh%dx)
      do k = 1, lx
         do j = 1, lx
            do i = 1, lx
               ur = 0.0_rp
               us = 0.0_rp
               ut = 0.0_rp
               do l = 1, lx
                  ur(1) = ur(1) + D(i, l) * u(l, j, k)
                  ur(2) = ur(2) + D(i, l) * v(l, j, k)
                  ur(3) = ur(3) + D(i, l) * w(l, j, k)
                  us(1) = us(1) + D(j, l) * u(i, l, k)
                  us(2) = us(2) + D(j, l) * v(i, l, k)
                  us(3) = us(3) + D(j, l) * w(i, l, k)
                  ut(1) = ut(1) + D(k, l) * u(i, j, l)
                  ut(2) = ut(2) + D(k, l) * v(i, j, l)
                  ut(3) = ut(3) + D(k, l) * w(i, j, l)
               end do
               ! coef%drdx etc. hold the inverse metrics times the Jacobian
               G(:, 1, i, j, k) = (ur * coef%drdx(i, j, k, e) + &
                    us * coef%dsdx(i, j, k, e) + &
                    ut * coef%dtdx(i, j, k, e)) * coef%jacinv(i, j, k, e)
               G(:, 2, i, j, k) = (ur * coef%drdy(i, j, k, e) + &
                    us * coef%dsdy(i, j, k, e) + &
                    ut * coef%dtdy(i, j, k, e)) * coef%jacinv(i, j, k, e)
               G(:, 3, i, j, k) = (ur * coef%drdz(i, j, k, e) + &
                    us * coef%dsdz(i, j, k, e) + &
                    ut * coef%dtdz(i, j, k, e)) * coef%jacinv(i, j, k, e)
            end do
         end do
      end do
    end associate
  end subroutine element_gradient

  !> Weak divergence of a tensor field in one element,
  !! f_a = \f$ \int P_{aj} \, d\phi / dX_j \f$ with GLL quadrature.
  subroutine element_weak_divergence(fx, fy, fz, P, coef, e)
    type(coef_t), intent(in) :: coef
    integer, intent(in) :: e
    real(kind=rp), intent(inout), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx) :: fx, fy, fz
    real(kind=rp), intent(in) :: P(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx)
    real(kind=rp), dimension(3, coef%Xh%lx, coef%Xh%lx, coef%Xh%lx) :: &
         tr, ts, tt
    real(kind=rp) :: f(3), wq
    integer :: i, j, k, l, lx

    lx = coef%Xh%lx
    ! Stress contracted with the (Jacobian-weighted) inverse metrics
    do k = 1, lx
       do j = 1, lx
          do i = 1, lx
             wq = coef%Xh%w3(i, j, k)
             tr(:, i, j, k) = wq * (P(:, 1, i, j, k) * coef%drdx(i, j, k, e) &
                  + P(:, 2, i, j, k) * coef%drdy(i, j, k, e) &
                  + P(:, 3, i, j, k) * coef%drdz(i, j, k, e))
             ts(:, i, j, k) = wq * (P(:, 1, i, j, k) * coef%dsdx(i, j, k, e) &
                  + P(:, 2, i, j, k) * coef%dsdy(i, j, k, e) &
                  + P(:, 3, i, j, k) * coef%dsdz(i, j, k, e))
             tt(:, i, j, k) = wq * (P(:, 1, i, j, k) * coef%dtdx(i, j, k, e) &
                  + P(:, 2, i, j, k) * coef%dtdy(i, j, k, e) &
                  + P(:, 3, i, j, k) * coef%dtdz(i, j, k, e))
          end do
       end do
    end do

    associate (D => coef%Xh%dx)
      do k = 1, lx
         do j = 1, lx
            do i = 1, lx
               f = 0.0_rp
               do l = 1, lx
                  f = f + D(l, i) * tr(:, l, j, k) + D(l, j) * ts(:, i, l, k) &
                       + D(l, k) * tt(:, i, j, l)
               end do
               fx(i, j, k) = f(1)
               fy(i, j, k) = f(2)
               fz(i, j, k) = f(3)
            end do
         end do
      end do
    end associate
  end subroutine element_weak_divergence

end module solid_operators
