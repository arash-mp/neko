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
!! \f$ H = \nabla_0 d \f$, with \f$ F = I + H \f$, \f$ C = F^T F \f$,
!! \f$ J = \det F \f$, \f$ I_1 = \mathrm{tr}\, C \f$ and
!! \f$ I_2 = (I_1^2 - \mathrm{tr}\, C^2) / 2 \f$. The strain energy
!! densities per reference volume are
!! - linear: \f$ \mu \, \epsilon : \epsilon + \lambda / 2 \,
!!   (\mathrm{tr}\, \epsilon)^2 \f$ with \f$ \epsilon = (H + H^T) / 2 \f$,
!! - St. Venant-Kirchhoff: the same with the Green-Lagrange strain
!!   \f$ E = (C - I) / 2 \f$ in place of \f$ \epsilon \f$,
!! - Neo-Hookean: \f$ \mu / 2 \, (I_1 - 3) - \mu \ln J +
!!   \lambda / 2 \, (\ln J)^2 \f$,
!! - Mooney-Rivlin: \f$ c_1 (J^{-2/3} I_1 - 3) + c_2 (J^{-4/3} I_2 - 3) +
!!   \kappa / 2 \, (J - 1)^2 \f$.
!!
!! An incompressible material (Poisson ratio 0.5) has the pressure p as a
!! second unknown and the constraint \f$ J = 1 \f$ in place of the
!! volumetric term: the energy of its law with \f$ \lambda = 0 \f$ plus
!! \f$ -p (J - 1) \f$.
!! For the Neo-Hookean law the Cauchy stress is then
!! \f$ \mu (B - I) - p I \f$ with \f$ B = F F^T \f$.
module solid_material
  use num_types, only : rp
  implicit none
  private

  !> Linear elasticity, small strain.
  integer, parameter, public :: SOLID_MATERIAL_LINEAR = 1
  !> St. Venant-Kirchhoff, finite strain.
  integer, parameter, public :: SOLID_MATERIAL_STVK = 2
  !> Compressible Neo-Hookean, finite strain.
  integer, parameter, public :: SOLID_MATERIAL_NEO_HOOKEAN = 3
  !> Mooney-Rivlin with a volumetric penalty, finite strain.
  integer, parameter, public :: SOLID_MATERIAL_MOONEY_RIVLIN = 4

  !> Material parameters.
  type, public :: solid_material_t
     !> One of the SOLID_MATERIAL_* constants.
     integer :: law = 0
     !> Density in the reference configuration.
     real(kind=rp) :: rho = 0.0_rp
     !> First Lame parameter (of the small strain limit for Mooney-Rivlin).
     real(kind=rp) :: lambda = 0.0_rp
     !> Shear modulus (of the small strain limit for Mooney-Rivlin).
     real(kind=rp) :: mu = 0.0_rp
     !> Mooney-Rivlin coefficient of the first invariant.
     real(kind=rp) :: c1 = 0.0_rp
     !> Mooney-Rivlin coefficient of the second invariant.
     real(kind=rp) :: c2 = 0.0_rp
     !> Mooney-Rivlin bulk modulus.
     real(kind=rp) :: kappa = 0.0_rp
     !> Dynamic viscosity of the viscous stress, 0 for none.
     real(kind=rp) :: visc = 0.0_rp
     !> Incompressible, selected by a Poisson ratio of exactly 0.5: the
     !! pressure is an unknown and J = 1 a constraint. lambda is zero then.
     logical :: incompressible = .false.
  end type solid_material_t

  public :: solid_material_stress, solid_material_tangent, &
       solid_material_viscous, solid_material_pressure, &
       solid_material_pressure_tangent, solid_material_mean_pressure, &
       solid_material_cofactor

contains

  !> First Piola-Kirchhoff stress P(H).
  !! @param mat The material.
  !! @param H Displacement gradient, H(a, j) = d d_a / d X_j.
  !! @param P First Piola-Kirchhoff stress.
  pure subroutine solid_material_stress(mat, H, P)
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(in) :: H(3, 3)
    real(kind=rp), intent(out) :: P(3, 3)
    real(kind=rp) :: E(3, 3), S(3, 3), F(3, 3), G(3, 3), C(3, 3), B(3, 3)
    real(kind=rp) :: tr, J, i1, i2, a1, a2, gv
    integer :: i

    if (mat%law .eq. SOLID_MATERIAL_LINEAR) then
       E = 0.5_rp * (H + transpose(H))
       tr = E(1, 1) + E(2, 2) + E(3, 3)
       P = 2.0_rp * mat%mu * E
       do i = 1, 3
          P(i, i) = P(i, i) + mat%lambda * tr
       end do
       return
    end if

    F = H
    do i = 1, 3
       F(i, i) = F(i, i) + 1.0_rp
    end do

    select case (mat%law)
    case (SOLID_MATERIAL_STVK)
       E = 0.5_rp * (H + transpose(H) + matmul(transpose(H), H))
       tr = E(1, 1) + E(2, 2) + E(3, 3)
       S = 2.0_rp * mat%mu * E
       do i = 1, 3
          S(i, i) = S(i, i) + mat%lambda * tr
       end do
       P = matmul(F, S)
    case (SOLID_MATERIAL_NEO_HOOKEAN)
       ! P = mu (F - F^{-T}) + lambda ln(J) F^{-T}
       call inverse(G, J, F)
       P = mat%mu * F + (mat%lambda * log(J) - mat%mu) * transpose(G)
    case (SOLID_MATERIAL_MOONEY_RIVLIN)
       ! P = a1 F + a2 B + g F^{-T}, with B = I1 F - F C = (d I2 / d F) / 2
       call inverse(G, J, F)
       C = matmul(transpose(F), F)
       i1 = C(1, 1) + C(2, 2) + C(3, 3)
       i2 = 0.5_rp * (i1**2 - sum(C * C))
       B = i1 * F - matmul(F, C)
       a1 = 2.0_rp * mat%c1 * J**(-2.0_rp / 3.0_rp)
       a2 = 2.0_rp * mat%c2 * J**(-4.0_rp / 3.0_rp)
       gv = -(a1 * i1 + 2.0_rp * a2 * i2) / 3.0_rp + &
            mat%kappa * J * (J - 1.0_rp)
       P = a1 * F + a2 * B + gv * transpose(G)
    end select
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
    real(kind=rp) :: E(3, 3), S(3, 3), F(3, 3), dE(3, 3), dS(3, 3)
    real(kind=rp) :: G(3, 3), C(3, 3), B(3, 3), M(3, 3), dC(3, 3), dB(3, 3)
    real(kind=rp) :: tr, J, i1, i2, a1, a2, gv, th, di1, di2, dg
    integer :: i

    if (mat%law .eq. SOLID_MATERIAL_LINEAR) then
       dE = 0.5_rp * (dH + transpose(dH))
       tr = dE(1, 1) + dE(2, 2) + dE(3, 3)
       dP = 2.0_rp * mat%mu * dE
       do i = 1, 3
          dP(i, i) = dP(i, i) + mat%lambda * tr
       end do
       return
    end if

    F = H
    do i = 1, 3
       F(i, i) = F(i, i) + 1.0_rp
    end do

    select case (mat%law)
    case (SOLID_MATERIAL_STVK)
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
    case (SOLID_MATERIAL_NEO_HOOKEAN)
       ! d(F^{-T}) = -(F^{-1} dH F^{-1})^T and d(ln J) = tr(F^{-1} dH)
       call inverse(G, J, F)
       M = matmul(G, dH)
       th = M(1, 1) + M(2, 2) + M(3, 3)
       dP = mat%mu * dH + mat%lambda * th * transpose(G) + &
            (mat%mu - mat%lambda * log(J)) * transpose(matmul(M, G))
    case (SOLID_MATERIAL_MOONEY_RIVLIN)
       call inverse(G, J, F)
       C = matmul(transpose(F), F)
       i1 = C(1, 1) + C(2, 2) + C(3, 3)
       i2 = 0.5_rp * (i1**2 - sum(C * C))
       B = i1 * F - matmul(F, C)
       a1 = 2.0_rp * mat%c1 * J**(-2.0_rp / 3.0_rp)
       a2 = 2.0_rp * mat%c2 * J**(-4.0_rp / 3.0_rp)
       gv = -(a1 * i1 + 2.0_rp * a2 * i2) / 3.0_rp + &
            mat%kappa * J * (J - 1.0_rp)
       ! Increments: dJ = J th, da1 = -2/3 th a1, da2 = -4/3 th a2
       M = matmul(G, dH)
       th = M(1, 1) + M(2, 2) + M(3, 3)
       di1 = 2.0_rp * sum(F * dH)
       di2 = 2.0_rp * sum(B * dH)
       dC = matmul(transpose(F), dH)
       dC = dC + transpose(dC)
       dB = di1 * F + i1 * dH - matmul(dH, C) - matmul(F, dC)
       dg = (2.0_rp * th * a1 * i1 / 3.0_rp - a1 * di1 + &
            8.0_rp * th * a2 * i2 / 3.0_rp - 2.0_rp * a2 * di2) / 3.0_rp + &
            mat%kappa * (2.0_rp * J - 1.0_rp) * J * th
       dP = a1 * (dH - 2.0_rp * th / 3.0_rp * F) + &
            a2 * (dB - 4.0_rp * th / 3.0_rp * B) + &
            dg * transpose(G) - gv * transpose(matmul(M, G))
    end select
  end subroutine solid_material_tangent

  !> Viscous first Piola-Kirchhoff stress of a velocity gradient, added
  !! to P.
  !! @details The Cauchy stress is \f$ 2 \eta D \f$ with the rate of
  !! deformation \f$ D = (L + L^T) / 2 \f$, \f$ L = \nabla_0 v \, F^{-1} \f$,
  !! so \f$ P = \eta J (L + L^T) F^{-T} \f$. The linear material uses
  !! F = I. The stress is linear in the velocity gradient, and symmetric
  !! and positive semi-definite as an operator on it.
  !! @param law One of the SOLID_MATERIAL_* constants.
  !! @param eta Viscosity.
  !! @param H Displacement gradient of the state.
  !! @param Hv Velocity gradient, Hv(a, j) = d v_a / d X_j.
  !! @param P First Piola-Kirchhoff stress, incremented.
  pure subroutine solid_material_viscous(law, eta, H, Hv, P)
    integer, intent(in) :: law
    real(kind=rp), intent(in) :: eta
    real(kind=rp), intent(in) :: H(3, 3)
    real(kind=rp), intent(in) :: Hv(3, 3)
    real(kind=rp), intent(inout) :: P(3, 3)
    real(kind=rp) :: F(3, 3), G(3, 3), L(3, 3), J
    integer :: i

    if (law .eq. SOLID_MATERIAL_LINEAR) then
       P = P + eta * (Hv + transpose(Hv))
       return
    end if

    F = H
    do i = 1, 3
       F(i, i) = F(i, i) + 1.0_rp
    end do
    call inverse(G, J, F)
    L = matmul(Hv, G)
    P = P + eta * J * matmul(L + transpose(L), transpose(G))
  end subroutine solid_material_viscous

  !> Pressure part of an incompressible material: the stress
  !! \f$ -p J F^{-T} \f$ added to P, and the volume change
  !! \f$ J - 1 \f$.
  !! @param H Displacement gradient.
  !! @param pr Pressure.
  !! @param P First Piola-Kirchhoff stress, incremented.
  !! @param c Volume change J - 1.
  pure subroutine solid_material_pressure(H, pr, P, c)
    real(kind=rp), intent(in) :: H(3, 3)
    real(kind=rp), intent(in) :: pr
    real(kind=rp), intent(inout) :: P(3, 3)
    real(kind=rp), intent(out) :: c
    real(kind=rp) :: F(3, 3), G(3, 3), J
    integer :: i

    F = H
    do i = 1, 3
       F(i, i) = F(i, i) + 1.0_rp
    end do
    call inverse(G, J, F)
    P = P - pr * J * transpose(G)
    c = J - 1.0_rp
  end subroutine solid_material_pressure

  !> Increment of the pressure part of an incompressible material for an
  !! increment of the displacement gradient and of the pressure.
  !! @details With \f$ G = F^{-1} \f$, \f$ M = G \, dH \f$ and
  !! \f$ \theta = \mathrm{tr}\, M \f$: \f$ d(J G^T) = J (\theta G^T -
  !! (M G)^T) \f$ and \f$ dJ = J \theta \f$.
  !! @param H Displacement gradient of the linearisation state.
  !! @param pr Pressure of the linearisation state.
  !! @param dH Gradient of the displacement increment.
  !! @param dpr Pressure increment.
  !! @param dP Increment of the first Piola-Kirchhoff stress, incremented.
  !! @param dc Increment of the volume change.
  pure subroutine solid_material_pressure_tangent(H, pr, dH, dpr, dP, dc)
    real(kind=rp), intent(in) :: H(3, 3)
    real(kind=rp), intent(in) :: pr
    real(kind=rp), intent(in) :: dH(3, 3)
    real(kind=rp), intent(in) :: dpr
    real(kind=rp), intent(inout) :: dP(3, 3)
    real(kind=rp), intent(out) :: dc
    real(kind=rp) :: F(3, 3), G(3, 3), M(3, 3), J, th
    integer :: i

    F = H
    do i = 1, 3
       F(i, i) = F(i, i) + 1.0_rp
    end do
    call inverse(G, J, F)
    M = matmul(G, dH)
    th = M(1, 1) + M(2, 2) + M(3, 3)
    dP = dP - (dpr + pr * th) * J * transpose(G) + &
         pr * J * transpose(matmul(M, G))
    dc = J * th
  end subroutine solid_material_pressure_tangent

  !> Mean pressure of an incompressible material.
  !! @details \f$ -\mathrm{tr}\, \sigma / 3 \f$ of the Cauchy stress
  !! \f$ \sigma = P F^T / J \f$, with P the stress of the law and of the
  !! pressure, so \f$ -(P : F) / (3 J) \f$. For the Neo-Hookean law this
  !! is \f$ p - \mu (\mathrm{tr}\, B - 3) / (3 J) \f$. The viscous stress
  !! is not part of it: its trace is zero for an incompressible motion.
  !! @param mat The material.
  !! @param H Displacement gradient.
  !! @param pr Pressure.
  pure function solid_material_mean_pressure(mat, H, pr) result(pm)
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(in) :: H(3, 3)
    real(kind=rp), intent(in) :: pr
    real(kind=rp) :: pm
    real(kind=rp) :: P(3, 3), F(3, 3), c
    integer :: i

    call solid_material_stress(mat, H, P)
    call solid_material_pressure(H, pr, P, c)
    F = H
    do i = 1, 3
       F(i, i) = F(i, i) + 1.0_rp
    end do
    pm = -sum(P * F) / (3.0_rp * (c + 1.0_rp))
  end function solid_material_mean_pressure

  !> Cofactor \f$ J F^{-T} \f$ and determinant J of the deformation
  !! gradient F = I + H.
  !! @param H Displacement gradient.
  !! @param C The cofactor.
  !! @param J The determinant.
  pure subroutine solid_material_cofactor(H, C, J)
    real(kind=rp), intent(in) :: H(3, 3)
    real(kind=rp), intent(out) :: C(3, 3), J
    real(kind=rp) :: F(3, 3)
    integer :: i

    F = H
    do i = 1, 3
       F(i, i) = F(i, i) + 1.0_rp
    end do
    C(1, 1) = F(2, 2) * F(3, 3) - F(2, 3) * F(3, 2)
    C(1, 2) = F(2, 3) * F(3, 1) - F(2, 1) * F(3, 3)
    C(1, 3) = F(2, 1) * F(3, 2) - F(2, 2) * F(3, 1)
    C(2, 1) = F(1, 3) * F(3, 2) - F(1, 2) * F(3, 3)
    C(2, 2) = F(1, 1) * F(3, 3) - F(1, 3) * F(3, 1)
    C(2, 3) = F(1, 2) * F(3, 1) - F(1, 1) * F(3, 2)
    C(3, 1) = F(1, 2) * F(2, 3) - F(1, 3) * F(2, 2)
    C(3, 2) = F(1, 3) * F(2, 1) - F(1, 1) * F(2, 3)
    C(3, 3) = F(1, 1) * F(2, 2) - F(1, 2) * F(2, 1)
    J = F(1, 1) * C(1, 1) + F(1, 2) * C(1, 2) + F(1, 3) * C(1, 3)
  end subroutine solid_material_cofactor

  !> Inverse G and determinant J of a 3 x 3 matrix F.
  pure subroutine inverse(G, J, F)
    real(kind=rp), intent(out) :: G(3, 3), J
    real(kind=rp), intent(in) :: F(3, 3)

    G(1, 1) = F(2, 2) * F(3, 3) - F(2, 3) * F(3, 2)
    G(2, 1) = F(2, 3) * F(3, 1) - F(2, 1) * F(3, 3)
    G(3, 1) = F(2, 1) * F(3, 2) - F(2, 2) * F(3, 1)
    G(1, 2) = F(1, 3) * F(3, 2) - F(1, 2) * F(3, 3)
    G(2, 2) = F(1, 1) * F(3, 3) - F(1, 3) * F(3, 1)
    G(3, 2) = F(1, 2) * F(3, 1) - F(1, 1) * F(3, 2)
    G(1, 3) = F(1, 2) * F(2, 3) - F(1, 3) * F(2, 2)
    G(2, 3) = F(1, 3) * F(2, 1) - F(1, 1) * F(2, 3)
    G(3, 3) = F(1, 1) * F(2, 2) - F(1, 2) * F(2, 1)
    J = F(1, 1) * G(1, 1) + F(1, 2) * G(2, 1) + F(1, 3) * G(3, 1)
    G = G / J
  end subroutine inverse

end module solid_material
