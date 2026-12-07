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
!> Constitutive laws of the solid solver.
!! @details Pointwise first Piola-Kirchhoff stress and its directional
!! derivative, both as functions of the displacement gradient
!! \f$ H = \nabla_0 d \f$.
module solid_material
  use num_types, only : rp
  implicit none
  private

  !> Linear elasticity, small strain.
  integer, parameter, public :: SOLID_MATERIAL_LINEAR = 1
  !> St. Venant-Kirchhoff, finite strain.
  integer, parameter, public :: SOLID_MATERIAL_STVK = 2

  !> Material parameters.
  type, public :: solid_material_t
     !> One of the SOLID_MATERIAL_* constants.
     integer :: law = 0
     !> Density in the reference configuration.
     real(kind=rp) :: rho = 0.0_rp
     !> First Lame parameter.
     real(kind=rp) :: lambda = 0.0_rp
     !> Shear modulus.
     real(kind=rp) :: mu = 0.0_rp
  end type solid_material_t

  public :: solid_material_stress, solid_material_tangent

contains

  !> First Piola-Kirchhoff stress P(H).
  !! @param mat The material.
  !! @param H Displacement gradient, H(a, j) = d d_a / d X_j.
  !! @param P First Piola-Kirchhoff stress.
  pure subroutine solid_material_stress(mat, H, P)
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(in) :: H(3, 3)
    real(kind=rp), intent(out) :: P(3, 3)
    real(kind=rp) :: E(3, 3), S(3, 3), F(3, 3), tr
    integer :: i

    if (mat%law .eq. SOLID_MATERIAL_LINEAR) then
       E = 0.5_rp * (H + transpose(H))
       tr = E(1, 1) + E(2, 2) + E(3, 3)
       P = 2.0_rp * mat%mu * E
       do i = 1, 3
          P(i, i) = P(i, i) + mat%lambda * tr
       end do
    else
       F = H
       do i = 1, 3
          F(i, i) = F(i, i) + 1.0_rp
       end do
       E = 0.5_rp * (H + transpose(H) + matmul(transpose(H), H))
       tr = E(1, 1) + E(2, 2) + E(3, 3)
       S = 2.0_rp * mat%mu * E
       do i = 1, 3
          S(i, i) = S(i, i) + mat%lambda * tr
       end do
       P = matmul(F, S)
    end if
  end subroutine solid_material_stress

  !> Directional derivative of P at H in the direction dH.
  !! @param mat The material.
  !! @param H Displacement gradient of the linearisation state.
  !! @param dH Gradient of the displacement increment.
  !! @param dP Increment of the first Piola-Kirchhoff stress.
  pure subroutine solid_material_tangent(mat, H, dH, dP)
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(in) :: H(3, 3)
    real(kind=rp), intent(in) :: dH(3, 3)
    real(kind=rp), intent(out) :: dP(3, 3)
    real(kind=rp) :: E(3, 3), S(3, 3), F(3, 3), dE(3, 3), dS(3, 3), tr
    integer :: i

    if (mat%law .eq. SOLID_MATERIAL_LINEAR) then
       dE = 0.5_rp * (dH + transpose(dH))
       tr = dE(1, 1) + dE(2, 2) + dE(3, 3)
       dP = 2.0_rp * mat%mu * dE
       do i = 1, 3
          dP(i, i) = dP(i, i) + mat%lambda * tr
       end do
    else
       F = H
       do i = 1, 3
          F(i, i) = F(i, i) + 1.0_rp
       end do
       E = 0.5_rp * (H + transpose(H) + matmul(transpose(H), H))
       tr = E(1, 1) + E(2, 2) + E(3, 3)
       S = 2.0_rp * mat%mu * E
       do i = 1, 3
          S(i, i) = S(i, i) + mat%lambda * tr
       end do
       dE = matmul(transpose(F), dH)
       dE = 0.5_rp * (dE + transpose(dE))
       tr = dE(1, 1) + dE(2, 2) + dE(3, 3)
       dS = 2.0_rp * mat%mu * dE
       do i = 1, 3
          dS(i, i) = dS(i, i) + mat%lambda * tr
       end do
       dP = matmul(dH, S) + matmul(F, dS)
    end if
  end subroutine solid_material_tangent

end module solid_material
