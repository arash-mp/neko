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
       solid_material_tangent, solid_material_viscous, &
       solid_material_pressure, solid_material_pressure_tangent, &
       solid_material_cofactor, SOLID_MATERIAL_LINEAR, SOLID_MATERIAL_STVK, &
       SOLID_MATERIAL_NEO_HOOKEAN, SOLID_MATERIAL_MOONEY_RIVLIN
  use utils, only : neko_error
  implicit none
  private

  public :: solid_internal_force, solid_tangent_apply, &
       solid_viscous_force, solid_cheby_start, solid_cheby_step, &
       solid_internal_force_mixed, solid_tangent_apply_mixed, &
       solid_volume_change, solid_pressure_force, solid_volume_rate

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
       if (mat%law .eq. SOLID_MATERIAL_NEO_HOOKEAN .or. &
            mat%law .eq. SOLID_MATERIAL_MOONEY_RIVLIN) then
          if (element_min_det(H(:, :, :, :, :, e), coef%Xh%lx**3) .le. &
               0.0_rp) then
             call neko_error('solid: det(F) <= 0, an element is inverted')
          end if
       end if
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
  !! @details Sum factorisation with one pass per reference direction, and
  !! the material tangent written out for all nodes of an element at once,
  !! so that the loops over the nodes vectorise.
  !! @param au, av, aw Element-local (unassembled) result.
  !! @param u, v, w Displacement increment.
  !! @param H Displacement gradient of the linearisation state.
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  !! @param eta Coefficient of the viscous term: the viscosity times the
  !! velocity change per displacement change of the time scheme, 0 for
  !! none.
  subroutine solid_tangent_apply(au, av, aw, u, v, w, H, mat, coef, eta)
    type(coef_t), intent(in) :: coef
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(in) :: eta
    real(kind=rp), intent(inout), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: au, av, aw
    real(kind=rp), intent(in), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: u, v, w
    real(kind=rp), intent(in) :: H(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv)
    ! Derivatives along r, s, t of the three components, and the fluxes
    ! along r, s, t of the three components
    real(kind=rp), dimension(coef%Xh%lx, coef%Xh%lx, coef%Xh%lx, 3, 3) :: &
         g, t
    real(kind=rp) :: Dt(coef%Xh%lx, coef%Xh%lx)
    integer :: e, lx

    lx = coef%Xh%lx
    Dt = transpose(coef%Xh%dx)

    do e = 1, coef%msh%nelv
       call element_derivatives(g(:, :, :, :, 1), u(:, :, :, e), &
            coef%Xh%dx, lx)
       call element_derivatives(g(:, :, :, :, 2), v(:, :, :, e), &
            coef%Xh%dx, lx)
       call element_derivatives(g(:, :, :, :, 3), w(:, :, :, e), &
            coef%Xh%dx, lx)
       select case (mat%law)
       case (SOLID_MATERIAL_LINEAR)
          call element_tangent_linear(t, g, mat%lambda, mat%mu, &
               coef%drdx(:, :, :, e), coef%drdy(:, :, :, e), &
               coef%drdz(:, :, :, e), coef%dsdx(:, :, :, e), &
               coef%dsdy(:, :, :, e), coef%dsdz(:, :, :, e), &
               coef%dtdx(:, :, :, e), coef%dtdy(:, :, :, e), &
               coef%dtdz(:, :, :, e), coef%jacinv(:, :, :, e), &
               coef%Xh%w3, lx**3)
       case (SOLID_MATERIAL_STVK)
          call element_tangent_stvk(t, g, H(:, :, :, :, :, e), mat%lambda, &
               mat%mu, coef%drdx(:, :, :, e), coef%drdy(:, :, :, e), &
               coef%drdz(:, :, :, e), coef%dsdx(:, :, :, e), &
               coef%dsdy(:, :, :, e), coef%dsdz(:, :, :, e), &
               coef%dtdx(:, :, :, e), coef%dtdy(:, :, :, e), &
               coef%dtdz(:, :, :, e), coef%jacinv(:, :, :, e), &
               coef%Xh%w3, lx**3)
       case default
          call element_tangent_material(t, g, H(:, :, :, :, :, e), mat, &
               coef%drdx(:, :, :, e), coef%drdy(:, :, :, e), &
               coef%drdz(:, :, :, e), coef%dsdx(:, :, :, e), &
               coef%dsdy(:, :, :, e), coef%dsdz(:, :, :, e), &
               coef%dtdx(:, :, :, e), coef%dtdy(:, :, :, e), &
               coef%dtdz(:, :, :, e), coef%jacinv(:, :, :, e), &
               coef%Xh%w3, lx**3)
       end select
       if (eta .ne. 0.0_rp) then
          call element_viscous_add(t, g, H(:, :, :, :, :, e), mat%law, eta, &
               coef%drdx(:, :, :, e), coef%drdy(:, :, :, e), &
               coef%drdz(:, :, :, e), coef%dsdx(:, :, :, e), &
               coef%dsdy(:, :, :, e), coef%dsdz(:, :, :, e), &
               coef%dtdx(:, :, :, e), coef%dtdy(:, :, :, e), &
               coef%dtdz(:, :, :, e), coef%jacinv(:, :, :, e), &
               coef%Xh%w3, lx**3)
       end if
       call element_derivatives_transpose(au(:, :, :, e), &
            t(:, :, :, :, 1), Dt, lx)
       call element_derivatives_transpose(av(:, :, :, e), &
            t(:, :, :, :, 2), Dt, lx)
       call element_derivatives_transpose(aw(:, :, :, e), &
            t(:, :, :, :, 3), Dt, lx)
    end do
  end subroutine solid_tangent_apply

  !> Internal force of an incompressible material,
  !! \f$ \int_{\Omega_0} (P(H) - p J F^{-T}) : \nabla_0 \phi \f$, and the
  !! volume constraint at the nodes.
  !! @param fx, fy, fz Element-local (unassembled) internal force.
  !! @param c Minus the volume change times the mass matrix,
  !! \f$ -B (J - 1) \f$, at every node.
  !! @param H Displacement gradient at every node, updated on exit.
  !! @param dx, dy, dz Displacement.
  !! @param p Pressure at the nodes of the displacement.
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  subroutine solid_internal_force_mixed(fx, fy, fz, c, H, dx, dy, dz, p, &
       mat, coef)
    type(coef_t), intent(in) :: coef
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(inout), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: fx, fy, fz, c
    real(kind=rp), intent(inout) :: H(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv)
    real(kind=rp), intent(in), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: dx, dy, dz, p
    real(kind=rp) :: P1(3, 3, coef%Xh%lx, coef%Xh%lx, coef%Xh%lx)
    real(kind=rp) :: vol
    integer :: e, i, j, k

    do e = 1, coef%msh%nelv
       call element_gradient(H(:, :, :, :, :, e), dx(:, :, :, e), &
            dy(:, :, :, e), dz(:, :, :, e), coef, e)
       if (element_min_det(H(:, :, :, :, :, e), coef%Xh%lx**3) .le. &
            0.0_rp) then
          call neko_error('solid: det(F) <= 0, an element is inverted')
       end if
       do k = 1, coef%Xh%lx
          do j = 1, coef%Xh%lx
             do i = 1, coef%Xh%lx
                call solid_material_stress(mat, H(:, :, i, j, k, e), &
                     P1(:, :, i, j, k))
                call solid_material_pressure(H(:, :, i, j, k, e), &
                     p(i, j, k, e), P1(:, :, i, j, k), vol)
                c(i, j, k, e) = -coef%B(i, j, k, e) * vol
             end do
          end do
       end do
       call element_weak_divergence(fx(:, :, :, e), fy(:, :, :, e), &
            fz(:, :, :, e), P1, coef, e)
    end do
  end subroutine solid_internal_force_mixed

  !> Tangent of an incompressible material applied to an increment of the
  !! displacement and of the pressure: the symmetric operator
  !! \f$ \begin{pmatrix} K & -B^T \\ -B & 0 \end{pmatrix} \f$ without its
  !! mass term, where K is the stiffness at fixed pressure and B the
  !! linearised volume change.
  !! @param au, av, aw Element-local (unassembled) displacement part.
  !! @param ac Pressure part at the nodes of the displacement,
  !! \f$ -B \, dJ \f$ with the mass matrix B.
  !! @param u, v, w Displacement increment.
  !! @param q Pressure increment at the nodes of the displacement.
  !! @param H Displacement gradient of the linearisation state.
  !! @param p Pressure of the linearisation state at the nodes of the
  !! displacement.
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  !! @param eta Coefficient of the viscous term, see solid_tangent_apply.
  subroutine solid_tangent_apply_mixed(au, av, aw, ac, u, v, w, q, H, p, &
       mat, coef, eta)
    type(coef_t), intent(in) :: coef
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(in) :: eta
    real(kind=rp), intent(inout), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: au, av, aw, ac
    real(kind=rp), intent(in), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: u, v, w, q, p
    real(kind=rp), intent(in) :: H(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv)
    real(kind=rp), dimension(coef%Xh%lx, coef%Xh%lx, coef%Xh%lx, 3, 3) :: &
         g, t
    real(kind=rp) :: Dt(coef%Xh%lx, coef%Xh%lx)
    integer :: e, lx

    lx = coef%Xh%lx
    Dt = transpose(coef%Xh%dx)

    do e = 1, coef%msh%nelv
       call element_derivatives(g(:, :, :, :, 1), u(:, :, :, e), &
            coef%Xh%dx, lx)
       call element_derivatives(g(:, :, :, :, 2), v(:, :, :, e), &
            coef%Xh%dx, lx)
       call element_derivatives(g(:, :, :, :, 3), w(:, :, :, e), &
            coef%Xh%dx, lx)
       call element_tangent_material(t, g, H(:, :, :, :, :, e), mat, &
            coef%drdx(:, :, :, e), coef%drdy(:, :, :, e), &
            coef%drdz(:, :, :, e), coef%dsdx(:, :, :, e), &
            coef%dsdy(:, :, :, e), coef%dsdz(:, :, :, e), &
            coef%dtdx(:, :, :, e), coef%dtdy(:, :, :, e), &
            coef%dtdz(:, :, :, e), coef%jacinv(:, :, :, e), &
            coef%Xh%w3, lx**3)
       call element_pressure_add(t, ac(:, :, :, e), g, H(:, :, :, :, :, e), &
            p(:, :, :, e), q(:, :, :, e), &
            coef%drdx(:, :, :, e), coef%drdy(:, :, :, e), &
            coef%drdz(:, :, :, e), coef%dsdx(:, :, :, e), &
            coef%dsdy(:, :, :, e), coef%dsdz(:, :, :, e), &
            coef%dtdx(:, :, :, e), coef%dtdy(:, :, :, e), &
            coef%dtdz(:, :, :, e), coef%jacinv(:, :, :, e), &
            coef%Xh%w3, lx**3)
       if (eta .ne. 0.0_rp) then
          call element_viscous_add(t, g, H(:, :, :, :, :, e), mat%law, eta, &
               coef%drdx(:, :, :, e), coef%drdy(:, :, :, e), &
               coef%drdz(:, :, :, e), coef%dsdx(:, :, :, e), &
               coef%dsdy(:, :, :, e), coef%dsdz(:, :, :, e), &
               coef%dtdx(:, :, :, e), coef%dtdy(:, :, :, e), &
               coef%dtdz(:, :, :, e), coef%jacinv(:, :, :, e), &
               coef%Xh%w3, lx**3)
       end if
       call element_derivatives_transpose(au(:, :, :, e), &
            t(:, :, :, :, 1), Dt, lx)
       call element_derivatives_transpose(av(:, :, :, e), &
            t(:, :, :, :, 2), Dt, lx)
       call element_derivatives_transpose(aw(:, :, :, e), &
            t(:, :, :, :, 3), Dt, lx)
    end do
  end subroutine solid_tangent_apply_mixed

  !> Volume change of a displacement field at the nodes, for the
  !! semi-implicit scheme of an incompressible material.
  !! @param c The volume change times the mass matrix, \f$ B (J - 1) \f$,
  !! at every node.
  !! @param H Displacement gradient at every node, updated on exit.
  !! @param dx, dy, dz Displacement.
  !! @param coef Coefficients of the reference configuration.
  subroutine solid_volume_change(c, H, dx, dy, dz, coef)
    type(coef_t), intent(in) :: coef
    real(kind=rp), intent(inout), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: c
    real(kind=rp), intent(inout) :: H(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv)
    real(kind=rp), intent(in), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: dx, dy, dz
    real(kind=rp) :: cof(3, 3), J
    integer :: e, i, jj, k

    do e = 1, coef%msh%nelv
       call element_gradient(H(:, :, :, :, :, e), dx(:, :, :, e), &
            dy(:, :, :, e), dz(:, :, :, e), coef, e)
       do k = 1, coef%Xh%lx
          do jj = 1, coef%Xh%lx
             do i = 1, coef%Xh%lx
                call solid_material_cofactor(H(:, :, i, jj, k, e), cof, J)
                if (J .le. 0.0_rp) then
                   call neko_error('solid: det(F) <= 0, an element is ' // &
                        'inverted')
                end if
                c(i, jj, k, e) = coef%B(i, jj, k, e) * (J - 1.0_rp)
             end do
          end do
       end do
    end do
  end subroutine solid_volume_change

  !> Force of a pressure field on the displacement at a fixed geometry,
  !! \f$ \int_{\Omega_0} q J F^{-T} : \nabla_0 \phi \f$. This is minus the
  !! pressure part of the internal force of an incompressible material, and
  !! the transpose of `solid_volume_rate`.
  !! @param fx, fy, fz Element-local (unassembled) force.
  !! @param q Pressure at the nodes of the displacement.
  !! @param H Displacement gradient of the geometry.
  !! @param coef Coefficients of the reference configuration.
  subroutine solid_pressure_force(fx, fy, fz, q, H, coef)
    type(coef_t), intent(in) :: coef
    real(kind=rp), intent(inout), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: fx, fy, fz
    real(kind=rp), intent(in), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: q
    real(kind=rp), intent(in) :: H(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv)
    real(kind=rp) :: P1(3, 3, coef%Xh%lx, coef%Xh%lx, coef%Xh%lx)
    real(kind=rp) :: J
    integer :: e, i, jj, k

    do e = 1, coef%msh%nelv
       do k = 1, coef%Xh%lx
          do jj = 1, coef%Xh%lx
             do i = 1, coef%Xh%lx
                call solid_material_cofactor(H(:, :, i, jj, k, e), &
                     P1(:, :, i, jj, k), J)
                P1(:, :, i, jj, k) = q(i, jj, k, e) * P1(:, :, i, jj, k)
             end do
          end do
       end do
       call element_weak_divergence(fx(:, :, :, e), fy(:, :, :, e), &
            fz(:, :, :, e), P1, coef, e)
    end do
  end subroutine solid_pressure_force

  !> Rate of the volume change of a velocity field at a fixed geometry,
  !! \f$ B \, J F^{-T} : \nabla_0 u \f$ with the mass matrix B, at every
  !! node: the linearised volume change of a displacement increment.
  !! @param c The result at the nodes of the displacement.
  !! @param u, v, w The velocity or displacement increment.
  !! @param H Displacement gradient of the geometry.
  !! @param coef Coefficients of the reference configuration.
  subroutine solid_volume_rate(c, u, v, w, H, coef)
    type(coef_t), intent(in) :: coef
    real(kind=rp), intent(inout), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: c
    real(kind=rp), intent(in), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: u, v, w
    real(kind=rp), intent(in) :: H(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv)
    real(kind=rp) :: G(3, 3, coef%Xh%lx, coef%Xh%lx, coef%Xh%lx)
    real(kind=rp) :: cof(3, 3), J
    integer :: e, i, jj, k

    do e = 1, coef%msh%nelv
       call element_gradient(G, u(:, :, :, e), v(:, :, :, e), &
            w(:, :, :, e), coef, e)
       do k = 1, coef%Xh%lx
          do jj = 1, coef%Xh%lx
             do i = 1, coef%Xh%lx
                call solid_material_cofactor(H(:, :, i, jj, k, e), cof, J)
                c(i, jj, k, e) = coef%B(i, jj, k, e) * &
                     sum(cof * G(:, :, i, jj, k))
             end do
          end do
       end do
    end do
  end subroutine solid_volume_rate

  !> Add the viscous force of a velocity field,
  !! \f$ \int_{\Omega_0} P_v(H, \nabla_0 v) : \nabla_0 \phi \f$ with the
  !! stress of `solid_material_viscous` and the viscosity of the material.
  !! @param fx, fy, fz Element-local (unassembled) force, incremented.
  !! @param u, v, w Velocity.
  !! @param H Displacement gradient of the state.
  !! @param mat The material.
  !! @param coef Coefficients of the reference configuration.
  subroutine solid_viscous_force(fx, fy, fz, u, v, w, H, mat, coef)
    type(coef_t), intent(in) :: coef
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(inout), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: fx, fy, fz
    real(kind=rp), intent(in), dimension(coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv) :: u, v, w
    real(kind=rp), intent(in) :: H(3, 3, coef%Xh%lx, coef%Xh%lx, &
         coef%Xh%lx, coef%msh%nelv)
    real(kind=rp), dimension(coef%Xh%lx, coef%Xh%lx, coef%Xh%lx, 3, 3) :: &
         g, t
    real(kind=rp), dimension(coef%Xh%lx, coef%Xh%lx, coef%Xh%lx) :: f
    real(kind=rp) :: Dt(coef%Xh%lx, coef%Xh%lx)
    integer :: e, lx

    lx = coef%Xh%lx
    Dt = transpose(coef%Xh%dx)

    do e = 1, coef%msh%nelv
       call element_derivatives(g(:, :, :, :, 1), u(:, :, :, e), &
            coef%Xh%dx, lx)
       call element_derivatives(g(:, :, :, :, 2), v(:, :, :, e), &
            coef%Xh%dx, lx)
       call element_derivatives(g(:, :, :, :, 3), w(:, :, :, e), &
            coef%Xh%dx, lx)
       t = 0.0_rp
       call element_viscous_add(t, g, H(:, :, :, :, :, e), mat%law, mat%visc, &
            coef%drdx(:, :, :, e), coef%drdy(:, :, :, e), &
            coef%drdz(:, :, :, e), coef%dsdx(:, :, :, e), &
            coef%dsdy(:, :, :, e), coef%dsdz(:, :, :, e), &
            coef%dtdx(:, :, :, e), coef%dtdy(:, :, :, e), &
            coef%dtdz(:, :, :, e), coef%jacinv(:, :, :, e), &
            coef%Xh%w3, lx**3)
       call element_derivatives_transpose(f, t(:, :, :, :, 1), Dt, lx)
       fx(:, :, :, e) = fx(:, :, :, e) + f
       call element_derivatives_transpose(f, t(:, :, :, :, 2), Dt, lx)
       fy(:, :, :, e) = fy(:, :, :, e) + f
       call element_derivatives_transpose(f, t(:, :, :, :, 3), Dt, lx)
       fz(:, :, :, e) = fz(:, :, :, e) + f
    end do
  end subroutine solid_viscous_force

  !> Derivatives of a scalar along the reference directions in one
  !! element, g(:, :, :, m) = d u / d r_m.
  pure subroutine element_derivatives(g, u, D, lx)
    integer, intent(in) :: lx
    real(kind=rp), intent(out) :: g(lx, lx, lx, 3)
    real(kind=rp), intent(in) :: u(lx, lx, lx)
    real(kind=rp), intent(in) :: D(lx, lx)
    integer :: i, j, k, l

    g = 0.0_rp
    do k = 1, lx
       do j = 1, lx
          do l = 1, lx
             do i = 1, lx
                g(i, j, k, 1) = g(i, j, k, 1) + D(i, l) * u(l, j, k)
             end do
          end do
       end do
    end do
    do k = 1, lx
       do l = 1, lx
          do j = 1, lx
             do i = 1, lx
                g(i, j, k, 2) = g(i, j, k, 2) + D(j, l) * u(i, l, k)
             end do
          end do
       end do
    end do
    do l = 1, lx
       do k = 1, lx
          do j = 1, lx
             do i = 1, lx
                g(i, j, k, 3) = g(i, j, k, 3) + D(k, l) * u(i, j, l)
             end do
          end do
       end do
    end do
  end subroutine element_derivatives

  !> Transpose of `element_derivatives`,
  !! f = sum over m of D_m^T t(:, :, :, m).
  !! @param Dt Transpose of the derivative matrix.
  pure subroutine element_derivatives_transpose(f, t, Dt, lx)
    integer, intent(in) :: lx
    real(kind=rp), intent(out) :: f(lx, lx, lx)
    real(kind=rp), intent(in) :: t(lx, lx, lx, 3)
    real(kind=rp), intent(in) :: Dt(lx, lx)
    integer :: i, j, k, l

    f = 0.0_rp
    do k = 1, lx
       do j = 1, lx
          do l = 1, lx
             do i = 1, lx
                f(i, j, k) = f(i, j, k) + Dt(i, l) * t(l, j, k, 1)
             end do
          end do
       end do
    end do
    do k = 1, lx
       do l = 1, lx
          do j = 1, lx
             do i = 1, lx
                f(i, j, k) = f(i, j, k) + Dt(j, l) * t(i, l, k, 2)
             end do
          end do
       end do
    end do
    do l = 1, lx
       do k = 1, lx
          do j = 1, lx
             do i = 1, lx
                f(i, j, k) = f(i, j, k) + Dt(k, l) * t(i, j, l, 3)
             end do
          end do
       end do
    end do
  end subroutine element_derivatives_transpose

  !> St. Venant-Kirchhoff tangent at the n nodes of one element: from the
  !! reference derivatives g(node, direction, component) of the increment
  !! to the fluxes t(node, direction, component) that
  !! `element_derivatives_transpose` takes.
  !! @details dP = dH S + F dS with F = I + H, E = (H + H^T + H^T H) / 2,
  !! S = lambda tr(E) I + 2 mu E, dE = sym(F^T dH) and
  !! dS = lambda tr(dE) I + 2 mu dE, the same relations as
  !! `solid_material_tangent`. The metric arrays hold the inverse metrics
  !! times the Jacobian.
  pure subroutine element_tangent_stvk(t, g, H, lambda, mu, rx, ry, rz, &
       sx, sy, sz, tx, ty, tz, jacinv, w3, n)
    integer, intent(in) :: n
    real(kind=rp), intent(out) :: t(n, 3, 3)
    real(kind=rp), intent(in) :: g(n, 3, 3)
    real(kind=rp), intent(in) :: H(3, 3, n)
    real(kind=rp), intent(in) :: lambda, mu
    real(kind=rp), intent(in), dimension(n) :: rx, ry, rz, sx, sy, sz, &
         tx, ty, tz, jacinv, w3
    real(kind=rp) :: d11, d12, d13, d21, d22, d23, d31, d32, d33
    real(kind=rp) :: f11, f12, f13, f21, f22, f23, f31, f32, f33
    real(kind=rp) :: s11, s12, s13, s22, s23, s33, tr
    real(kind=rp) :: m11, m12, m13, m21, m22, m23, m31, m32, m33
    real(kind=rp) :: e11, e12, e13, e22, e23, e33
    real(kind=rp) :: p11, p12, p13, p21, p22, p23, p31, p32, p33
    real(kind=rp) :: ji, mu2
    integer :: q

    mu2 = 2.0_rp * mu
    do q = 1, n
       ! Gradient of the increment, d(a, j) = d u_a / d X_j
       ji = jacinv(q)
       d11 = (g(q, 1, 1) * rx(q) + g(q, 2, 1) * sx(q) + g(q, 3, 1) * tx(q)) * ji
       d12 = (g(q, 1, 1) * ry(q) + g(q, 2, 1) * sy(q) + g(q, 3, 1) * ty(q)) * ji
       d13 = (g(q, 1, 1) * rz(q) + g(q, 2, 1) * sz(q) + g(q, 3, 1) * tz(q)) * ji
       d21 = (g(q, 1, 2) * rx(q) + g(q, 2, 2) * sx(q) + g(q, 3, 2) * tx(q)) * ji
       d22 = (g(q, 1, 2) * ry(q) + g(q, 2, 2) * sy(q) + g(q, 3, 2) * ty(q)) * ji
       d23 = (g(q, 1, 2) * rz(q) + g(q, 2, 2) * sz(q) + g(q, 3, 2) * tz(q)) * ji
       d31 = (g(q, 1, 3) * rx(q) + g(q, 2, 3) * sx(q) + g(q, 3, 3) * tx(q)) * ji
       d32 = (g(q, 1, 3) * ry(q) + g(q, 2, 3) * sy(q) + g(q, 3, 3) * ty(q)) * ji
       d33 = (g(q, 1, 3) * rz(q) + g(q, 2, 3) * sz(q) + g(q, 3, 3) * tz(q)) * ji

       ! Deformation gradient and second Piola-Kirchhoff stress of the
       ! linearisation state
       f11 = H(1, 1, q) + 1.0_rp
       f12 = H(1, 2, q)
       f13 = H(1, 3, q)
       f21 = H(2, 1, q)
       f22 = H(2, 2, q) + 1.0_rp
       f23 = H(2, 3, q)
       f31 = H(3, 1, q)
       f32 = H(3, 2, q)
       f33 = H(3, 3, q) + 1.0_rp
       ! E = (F^T F - I) / 2
       e11 = 0.5_rp * (f11 * f11 + f21 * f21 + f31 * f31 - 1.0_rp)
       e22 = 0.5_rp * (f12 * f12 + f22 * f22 + f32 * f32 - 1.0_rp)
       e33 = 0.5_rp * (f13 * f13 + f23 * f23 + f33 * f33 - 1.0_rp)
       e12 = 0.5_rp * (f11 * f12 + f21 * f22 + f31 * f32)
       e13 = 0.5_rp * (f11 * f13 + f21 * f23 + f31 * f33)
       e23 = 0.5_rp * (f12 * f13 + f22 * f23 + f32 * f33)
       tr = lambda * (e11 + e22 + e33)
       s11 = mu2 * e11 + tr
       s22 = mu2 * e22 + tr
       s33 = mu2 * e33 + tr
       s12 = mu2 * e12
       s13 = mu2 * e13
       s23 = mu2 * e23

       ! M = F^T dH, dE = sym(M), dS = lambda tr(dE) I + 2 mu dE (kept in
       ! e11 ... e33)
       m11 = f11 * d11 + f21 * d21 + f31 * d31
       m12 = f11 * d12 + f21 * d22 + f31 * d32
       m13 = f11 * d13 + f21 * d23 + f31 * d33
       m21 = f12 * d11 + f22 * d21 + f32 * d31
       m22 = f12 * d12 + f22 * d22 + f32 * d32
       m23 = f12 * d13 + f22 * d23 + f32 * d33
       m31 = f13 * d11 + f23 * d21 + f33 * d31
       m32 = f13 * d12 + f23 * d22 + f33 * d32
       m33 = f13 * d13 + f23 * d23 + f33 * d33
       tr = lambda * (m11 + m22 + m33)
       e11 = mu2 * m11 + tr
       e22 = mu2 * m22 + tr
       e33 = mu2 * m33 + tr
       e12 = mu * (m12 + m21)
       e13 = mu * (m13 + m31)
       e23 = mu * (m23 + m32)

       ! dP = dH S + F dS
       p11 = d11 * s11 + d12 * s12 + d13 * s13 + &
            f11 * e11 + f12 * e12 + f13 * e13
       p12 = d11 * s12 + d12 * s22 + d13 * s23 + &
            f11 * e12 + f12 * e22 + f13 * e23
       p13 = d11 * s13 + d12 * s23 + d13 * s33 + &
            f11 * e13 + f12 * e23 + f13 * e33
       p21 = d21 * s11 + d22 * s12 + d23 * s13 + &
            f21 * e11 + f22 * e12 + f23 * e13
       p22 = d21 * s12 + d22 * s22 + d23 * s23 + &
            f21 * e12 + f22 * e22 + f23 * e23
       p23 = d21 * s13 + d22 * s23 + d23 * s33 + &
            f21 * e13 + f22 * e23 + f23 * e33
       p31 = d31 * s11 + d32 * s12 + d33 * s13 + &
            f31 * e11 + f32 * e12 + f33 * e13
       p32 = d31 * s12 + d32 * s22 + d33 * s23 + &
            f31 * e12 + f32 * e22 + f33 * e23
       p33 = d31 * s13 + d32 * s23 + d33 * s33 + &
            f31 * e13 + f32 * e23 + f33 * e33

       ! Fluxes along r, s, t
       t(q, 1, 1) = w3(q) * (p11 * rx(q) + p12 * ry(q) + p13 * rz(q))
       t(q, 2, 1) = w3(q) * (p11 * sx(q) + p12 * sy(q) + p13 * sz(q))
       t(q, 3, 1) = w3(q) * (p11 * tx(q) + p12 * ty(q) + p13 * tz(q))
       t(q, 1, 2) = w3(q) * (p21 * rx(q) + p22 * ry(q) + p23 * rz(q))
       t(q, 2, 2) = w3(q) * (p21 * sx(q) + p22 * sy(q) + p23 * sz(q))
       t(q, 3, 2) = w3(q) * (p21 * tx(q) + p22 * ty(q) + p23 * tz(q))
       t(q, 1, 3) = w3(q) * (p31 * rx(q) + p32 * ry(q) + p33 * rz(q))
       t(q, 2, 3) = w3(q) * (p31 * sx(q) + p32 * sy(q) + p33 * sz(q))
       t(q, 3, 3) = w3(q) * (p31 * tx(q) + p32 * ty(q) + p33 * tz(q))
    end do
  end subroutine element_tangent_stvk

  !> Linear elastic tangent at the n nodes of one element, see
  !! `element_tangent_stvk` for the arguments:
  !! dP = lambda tr(dE) I + 2 mu dE with dE = sym(dH).
  pure subroutine element_tangent_linear(t, g, lambda, mu, rx, ry, rz, &
       sx, sy, sz, tx, ty, tz, jacinv, w3, n)
    integer, intent(in) :: n
    real(kind=rp), intent(out) :: t(n, 3, 3)
    real(kind=rp), intent(in) :: g(n, 3, 3)
    real(kind=rp), intent(in) :: lambda, mu
    real(kind=rp), intent(in), dimension(n) :: rx, ry, rz, sx, sy, sz, &
         tx, ty, tz, jacinv, w3
    real(kind=rp) :: d11, d12, d13, d21, d22, d23, d31, d32, d33
    real(kind=rp) :: p11, p12, p13, p22, p23, p33, tr, ji, mu2
    integer :: q

    mu2 = 2.0_rp * mu
    do q = 1, n
       ji = jacinv(q)
       d11 = (g(q, 1, 1) * rx(q) + g(q, 2, 1) * sx(q) + g(q, 3, 1) * tx(q)) * ji
       d12 = (g(q, 1, 1) * ry(q) + g(q, 2, 1) * sy(q) + g(q, 3, 1) * ty(q)) * ji
       d13 = (g(q, 1, 1) * rz(q) + g(q, 2, 1) * sz(q) + g(q, 3, 1) * tz(q)) * ji
       d21 = (g(q, 1, 2) * rx(q) + g(q, 2, 2) * sx(q) + g(q, 3, 2) * tx(q)) * ji
       d22 = (g(q, 1, 2) * ry(q) + g(q, 2, 2) * sy(q) + g(q, 3, 2) * ty(q)) * ji
       d23 = (g(q, 1, 2) * rz(q) + g(q, 2, 2) * sz(q) + g(q, 3, 2) * tz(q)) * ji
       d31 = (g(q, 1, 3) * rx(q) + g(q, 2, 3) * sx(q) + g(q, 3, 3) * tx(q)) * ji
       d32 = (g(q, 1, 3) * ry(q) + g(q, 2, 3) * sy(q) + g(q, 3, 3) * ty(q)) * ji
       d33 = (g(q, 1, 3) * rz(q) + g(q, 2, 3) * sz(q) + g(q, 3, 3) * tz(q)) * ji

       tr = lambda * (d11 + d22 + d33)
       p11 = mu2 * d11 + tr
       p22 = mu2 * d22 + tr
       p33 = mu2 * d33 + tr
       p12 = mu * (d12 + d21)
       p13 = mu * (d13 + d31)
       p23 = mu * (d23 + d32)

       t(q, 1, 1) = w3(q) * (p11 * rx(q) + p12 * ry(q) + p13 * rz(q))
       t(q, 2, 1) = w3(q) * (p11 * sx(q) + p12 * sy(q) + p13 * sz(q))
       t(q, 3, 1) = w3(q) * (p11 * tx(q) + p12 * ty(q) + p13 * tz(q))
       t(q, 1, 2) = w3(q) * (p12 * rx(q) + p22 * ry(q) + p23 * rz(q))
       t(q, 2, 2) = w3(q) * (p12 * sx(q) + p22 * sy(q) + p23 * sz(q))
       t(q, 3, 2) = w3(q) * (p12 * tx(q) + p22 * ty(q) + p23 * tz(q))
       t(q, 1, 3) = w3(q) * (p13 * rx(q) + p23 * ry(q) + p33 * rz(q))
       t(q, 2, 3) = w3(q) * (p13 * sx(q) + p23 * sy(q) + p33 * sz(q))
       t(q, 3, 3) = w3(q) * (p13 * tx(q) + p23 * ty(q) + p33 * tz(q))
    end do
  end subroutine element_tangent_linear

  !> Tangent of any material at the n nodes of one element, with the
  !! pointwise `solid_material_tangent`, see `element_tangent_stvk` for
  !! the arguments.
  pure subroutine element_tangent_material(t, g, H, mat, rx, ry, rz, &
       sx, sy, sz, tx, ty, tz, jacinv, w3, n)
    integer, intent(in) :: n
    real(kind=rp), intent(out) :: t(n, 3, 3)
    real(kind=rp), intent(in) :: g(n, 3, 3)
    real(kind=rp), intent(in) :: H(3, 3, n)
    type(solid_material_t), intent(in) :: mat
    real(kind=rp), intent(in), dimension(n) :: rx, ry, rz, sx, sy, sz, &
         tx, ty, tz, jacinv, w3
    real(kind=rp) :: d(3, 3), p(3, 3)
    integer :: q, a

    do q = 1, n
       ! Gradient of the increment, d(a, j) = d u_a / d X_j
       do a = 1, 3
          d(a, 1) = (g(q, 1, a) * rx(q) + g(q, 2, a) * sx(q) + &
               g(q, 3, a) * tx(q)) * jacinv(q)
          d(a, 2) = (g(q, 1, a) * ry(q) + g(q, 2, a) * sy(q) + &
               g(q, 3, a) * ty(q)) * jacinv(q)
          d(a, 3) = (g(q, 1, a) * rz(q) + g(q, 2, a) * sz(q) + &
               g(q, 3, a) * tz(q)) * jacinv(q)
       end do
       call solid_material_tangent(mat, H(:, :, q), d, p)
       ! Fluxes along r, s, t
       do a = 1, 3
          t(q, 1, a) = w3(q) * (p(a, 1) * rx(q) + p(a, 2) * ry(q) + &
               p(a, 3) * rz(q))
          t(q, 2, a) = w3(q) * (p(a, 1) * sx(q) + p(a, 2) * sy(q) + &
               p(a, 3) * sz(q))
          t(q, 3, a) = w3(q) * (p(a, 1) * tx(q) + p(a, 2) * ty(q) + &
               p(a, 3) * tz(q))
       end do
    end do
  end subroutine element_tangent_material

  !> Add the viscous stress of `solid_material_viscous` at the n nodes of
  !! one element to the fluxes t, see `element_tangent_stvk` for the
  !! arguments. g holds the reference derivatives of the velocity, or of
  !! the displacement increment with eta the viscosity times the velocity
  !! change per displacement change.
  pure subroutine element_viscous_add(t, g, H, law, eta, rx, ry, rz, &
       sx, sy, sz, tx, ty, tz, jacinv, w3, n)
    integer, intent(in) :: n
    real(kind=rp), intent(inout) :: t(n, 3, 3)
    real(kind=rp), intent(in) :: g(n, 3, 3)
    real(kind=rp), intent(in) :: H(3, 3, n)
    integer, intent(in) :: law
    real(kind=rp), intent(in) :: eta
    real(kind=rp), intent(in), dimension(n) :: rx, ry, rz, sx, sy, sz, &
         tx, ty, tz, jacinv, w3
    real(kind=rp) :: d(3, 3), p(3, 3)
    integer :: q, a

    do q = 1, n
       do a = 1, 3
          d(a, 1) = (g(q, 1, a) * rx(q) + g(q, 2, a) * sx(q) + &
               g(q, 3, a) * tx(q)) * jacinv(q)
          d(a, 2) = (g(q, 1, a) * ry(q) + g(q, 2, a) * sy(q) + &
               g(q, 3, a) * ty(q)) * jacinv(q)
          d(a, 3) = (g(q, 1, a) * rz(q) + g(q, 2, a) * sz(q) + &
               g(q, 3, a) * tz(q)) * jacinv(q)
       end do
       p = 0.0_rp
       call solid_material_viscous(law, eta, H(:, :, q), d, p)
       do a = 1, 3
          t(q, 1, a) = t(q, 1, a) + w3(q) * (p(a, 1) * rx(q) + &
               p(a, 2) * ry(q) + p(a, 3) * rz(q))
          t(q, 2, a) = t(q, 2, a) + w3(q) * (p(a, 1) * sx(q) + &
               p(a, 2) * sy(q) + p(a, 3) * sz(q))
          t(q, 3, a) = t(q, 3, a) + w3(q) * (p(a, 1) * tx(q) + &
               p(a, 2) * ty(q) + p(a, 3) * tz(q))
       end do
    end do
  end subroutine element_viscous_add

  !> Add the pressure part of an incompressible material at the n nodes of
  !! one element to the fluxes t, and give the pressure part c of the
  !! operator, see `element_tangent_stvk` for the other arguments.
  !! @param c Minus the increment of the volume change times the mass
  !! matrix.
  !! @param p Pressure of the linearisation state.
  !! @param q Pressure increment.
  pure subroutine element_pressure_add(t, c, g, H, p, q, rx, ry, rz, &
       sx, sy, sz, tx, ty, tz, jacinv, w3, n)
    integer, intent(in) :: n
    real(kind=rp), intent(inout) :: t(n, 3, 3)
    real(kind=rp), intent(out) :: c(n)
    real(kind=rp), intent(in) :: g(n, 3, 3)
    real(kind=rp), intent(in) :: H(3, 3, n)
    real(kind=rp), intent(in), dimension(n) :: p, q
    real(kind=rp), intent(in), dimension(n) :: rx, ry, rz, sx, sy, sz, &
         tx, ty, tz, jacinv, w3
    real(kind=rp) :: d(3, 3), s(3, 3), dc
    integer :: m, a

    do m = 1, n
       do a = 1, 3
          d(a, 1) = (g(m, 1, a) * rx(m) + g(m, 2, a) * sx(m) + &
               g(m, 3, a) * tx(m)) * jacinv(m)
          d(a, 2) = (g(m, 1, a) * ry(m) + g(m, 2, a) * sy(m) + &
               g(m, 3, a) * ty(m)) * jacinv(m)
          d(a, 3) = (g(m, 1, a) * rz(m) + g(m, 2, a) * sz(m) + &
               g(m, 3, a) * tz(m)) * jacinv(m)
       end do
       s = 0.0_rp
       call solid_material_pressure_tangent(H(:, :, m), p(m), d, q(m), s, dc)
       c(m) = -w3(m) / jacinv(m) * dc
       do a = 1, 3
          t(m, 1, a) = t(m, 1, a) + w3(m) * (s(a, 1) * rx(m) + &
               s(a, 2) * ry(m) + s(a, 3) * rz(m))
          t(m, 2, a) = t(m, 2, a) + w3(m) * (s(a, 1) * sx(m) + &
               s(a, 2) * sy(m) + s(a, 3) * sz(m))
          t(m, 3, a) = t(m, 3, a) + w3(m) * (s(a, 1) * tx(m) + &
               s(a, 2) * ty(m) + s(a, 3) * tz(m))
       end do
    end do
  end subroutine element_pressure_add

  !> Smallest determinant of the deformation gradient F = I + H at the n
  !! nodes of one element.
  pure function element_min_det(H, n) result(det)
    integer, intent(in) :: n
    real(kind=rp), intent(in) :: H(3, 3, n)
    real(kind=rp) :: det, f11, f22, f33
    integer :: q

    det = huge(0.0_rp)
    do q = 1, n
       f11 = H(1, 1, q) + 1.0_rp
       f22 = H(2, 2, q) + 1.0_rp
       f33 = H(3, 3, q) + 1.0_rp
       det = min(det, f11 * (f22 * f33 - H(2, 3, q) * H(3, 2, q)) - &
            H(1, 2, q) * (H(2, 1, q) * f33 - H(2, 3, q) * H(3, 1, q)) + &
            H(1, 3, q) * (H(2, 1, q) * H(3, 2, q) - f22 * H(3, 1, q)))
    end do
  end function element_min_det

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

  !> First step of a Chebyshev smoother on the three components at once,
  !! \f$ d = b D^{-1} r \f$ and \f$ z = z + d \f$.
  subroutine solid_cheby_start(z1, z2, z3, d1, d2, d3, r1, r2, r3, &
       dinv1, dinv2, dinv3, b, n)
    integer, intent(in) :: n
    real(kind=rp), dimension(n), intent(inout) :: z1, z2, z3
    real(kind=rp), dimension(n), intent(inout) :: d1, d2, d3
    real(kind=rp), dimension(n), intent(in) :: r1, r2, r3
    real(kind=rp), dimension(n), intent(in) :: dinv1, dinv2, dinv3
    real(kind=rp), intent(in) :: b
    integer :: i

    do i = 1, n
       d1(i) = b * dinv1(i) * r1(i)
       d2(i) = b * dinv2(i) * r2(i)
       d3(i) = b * dinv3(i) * r3(i)
       z1(i) = z1(i) + d1(i)
       z2(i) = z2(i) + d2(i)
       z3(i) = z3(i) + d3(i)
    end do
  end subroutine solid_cheby_start

  !> Step of a Chebyshev smoother on the three components at once,
  !! \f$ r = r - w \f$, \f$ d = a d + b D^{-1} r \f$ and
  !! \f$ z = z + d \f$.
  subroutine solid_cheby_step(z1, z2, z3, d1, d2, d3, r1, r2, r3, &
       w1, w2, w3, dinv1, dinv2, dinv3, a, b, n)
    integer, intent(in) :: n
    real(kind=rp), dimension(n), intent(inout) :: z1, z2, z3
    real(kind=rp), dimension(n), intent(inout) :: d1, d2, d3
    real(kind=rp), dimension(n), intent(inout) :: r1, r2, r3
    real(kind=rp), dimension(n), intent(in) :: w1, w2, w3
    real(kind=rp), dimension(n), intent(in) :: dinv1, dinv2, dinv3
    real(kind=rp), intent(in) :: a, b
    integer :: i

    do i = 1, n
       r1(i) = r1(i) - w1(i)
       r2(i) = r2(i) - w2(i)
       r3(i) = r3(i) - w3(i)
       d1(i) = a * d1(i) + b * dinv1(i) * r1(i)
       d2(i) = a * d2(i) + b * dinv2(i) * r2(i)
       d3(i) = a * d3(i) + b * dinv3(i) * r3(i)
       z1(i) = z1(i) + d1(i)
       z2(i) = z2(i) + d2(i)
       z3(i) = z3(i) + d3(i)
    end do
  end subroutine solid_cheby_step

end module solid_operators
