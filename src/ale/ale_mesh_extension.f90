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
!> Extension of an interface velocity field to the mesh velocity.
!! @details Solves, for one velocity component at a time,
!! \f$ -\nabla_0 \cdot (k \nabla_0 w) = 0 \f$ on the reference mesh with
!! w given on the moving boundary and w = 0 on the fixed boundaries. k is
!! the mesh stiffness of the ALE manager. The operator lives on a frozen
!! copy of the coefficients, so it never changes during the simulation.
!! CPU only.
module ale_mesh_extension
  use num_types, only : rp
  use json_module, only : json_file
  use json_utils, only : json_get, json_get_or_default
  use field, only : field_t
  use coefs, only : coef_t
  use gather_scatter, only : gs_t, GS_OP_ADD
  use ax_product, only : ax_t, ax_helm_allocator
  use krylov, only : ksp_t, ksp_monitor_t, krylov_solver_factory
  use precon, only : pc_t, precon_factory
  use scalar_bc_projector, only : scalar_bc_projector_t
  use projection, only : projection_t
  use ale_manager, only : ale_manager_t, compute_stiffness_ale
  use field_math, only : field_rzero, field_add2
  use utils, only : neko_error
  use math, only : glsc3, copy
  use neko_config, only : NEKO_BCKND_DEVICE
  use profiler, only : profiler_start_region, profiler_end_region
  implicit none
  private

  type, public :: ale_mesh_extension_t
     !> Coefficients of the reference configuration, with h1 = stiffness.
     type(coef_t) :: coef_ref
     class(ax_t), allocatable :: Ax
     class(ksp_t), allocatable :: ksp
     class(pc_t), allocatable :: pc
     !> Projector that zeroes the moving and the fixed boundary nodes.
     type(scalar_bc_projector_t) :: bc_projector
     type(field_t) :: rhs, corr
     !> Spaces of previous corrections, one per velocity component. The
     !! operator is frozen, so a basis stays orthonormal and is never
     !! recomputed.
     type(projection_t) :: proj(3)
     !> Size of each projection space, 0 for no projection.
     integer :: proj_size
     !> Krylov iterations of the last solve.
     integer :: last_iter = 0
     !> Result of the last solve of each component, for the log. A solve
     !! that the projection made unnecessary has zero iterations.
     type(ksp_monitor_t) :: last_mon(3)
   contains
     procedure, pass(this) :: init => ale_mesh_extension_init
     procedure, pass(this) :: solve => ale_mesh_extension_solve
     procedure, pass(this) :: free => ale_mesh_extension_free
  end type ale_mesh_extension_t

contains

  !> Constructor. Must be called before the mesh has moved.
  !! @param ale The ALE manager, for the stiffness and the boundary marks.
  !! @param gs_h Gather-scatter of the fluid mesh.
  !! @param params The fluid parameters, i.e. `case.fluid`.
  subroutine ale_mesh_extension_init(this, ale, gs_h, params)
    class(ale_mesh_extension_t), intent(inout), target :: this
    type(ale_manager_t), intent(inout), target :: ale
    type(gs_t), intent(inout), target :: gs_h
    type(json_file), intent(inout) :: params
    type(json_file) :: solver_params, precon_params
    character(len=:), allocatable :: precon_type
    integer :: i

    if (NEKO_BCKND_DEVICE .eq. 1) then
       call neko_error("ale_mesh_extension: only the CPU backend is " // &
            "supported")
    end if

    ! Frozen copy of the geometry, with the mesh stiffness in h1
    call this%coef_ref%init(gs_h)
    call compute_stiffness_ale(this%coef_ref, ale%config)

    call this%bc_projector%mark_bc(ale%bc_fixed)
    call this%bc_projector%mark_bc(ale%bc_moving)

    call json_get(params, 'ale.solver', solver_params)
    call json_get(params, 'ale.solver.preconditioner.type', precon_type)
    call json_get(params, 'ale.solver.preconditioner', precon_params)

    call ax_helm_allocator(this%Ax, type_name = "standard")
    call krylov_solver_factory(this%ksp, this%coef_ref%dof%size(), &
         solver_params)
    call precon_factory(this%pc, precon_type, this%coef_ref, ale%bc_list, &
         precon_params)
    call this%ksp%set_pc(this%pc)

    call json_get(params, 'ale.solver.projection_space_size', &
         this%proj_size)
    if (this%proj_size .lt. 0) then
       call neko_error("ale_mesh_extension: " // &
            "ale.solver.projection_space_size must not be negative")
    end if
    do i = 1, 3
       call this%proj(i)%init(this%coef_ref%dof%size(), this%proj_size)
    end do

    call this%rhs%init(this%coef_ref%dof, 'ale_ext_rhs')
    call this%corr%init(this%coef_ref%dof, 'ale_ext_corr')
  end subroutine ale_mesh_extension_init

  !> Extend one component of the interface velocity into the domain.
  !! @param w Mesh velocity component. On entry the previous solution, used
  !! as the starting point; on exit the new extension.
  !! @param vg Interface velocity component, read on the moving boundary.
  !! @param ale The ALE manager, for the boundary masks.
  !! @param comp Index of the component, 1 to 3, selects the projection space.
  subroutine ale_mesh_extension_solve(this, w, vg, ale, comp)
    class(ale_mesh_extension_t), intent(inout) :: this
    type(field_t), intent(inout) :: w
    type(field_t), intent(in) :: vg
    type(ale_manager_t), intent(in) :: ale
    integer, intent(in) :: comp
    type(ksp_monitor_t) :: mon(1)
    character(len=6), parameter :: mon_name(3) = &
         ['Mesh-X', 'Mesh-Y', 'Mesh-Z']
    integer :: i, k, n
    real(kind=rp) :: rnorm

    call profiler_start_region('ALE mesh extension')
    n = this%coef_ref%dof%size()

    ! Lift: the previous solution with the new boundary values. Fixed nodes
    ! are set last, so a node shared with a fixed boundary does not move.
    do i = 1, ale%bc_moving%msk(0)
       k = ale%bc_moving%msk(i)
       w%x(k, 1, 1, 1) = vg%x(k, 1, 1, 1)
    end do
    do i = 1, ale%bc_fixed%msk(0)
       k = ale%bc_fixed%msk(i)
       w%x(k, 1, 1, 1) = 0.0_rp
    end do

    ! A corr = -A w_lift with zero correction on all boundaries
    call this%Ax%compute(this%rhs%x, w%x, this%coef_ref, &
         this%coef_ref%msh, this%coef_ref%Xh)
    this%rhs%x = -this%rhs%x
    call this%coef_ref%gs_h%op(this%rhs, GS_OP_ADD)
    call this%bc_projector%apply(this%rhs%x, n)

    ! Remove the part of the correction that lies in the space of the
    ! previous corrections. What is left is solved for only if it is above
    ! the solver tolerance; a negligible rest is neither solved for nor
    ! added to the space, which keeps the space free of noise.
    call this%proj(comp)%project_on(this%rhs%x, this%coef_ref, n)
    rnorm = sqrt(glsc3(this%rhs%x, this%coef_ref%mult, this%rhs%x, n) / &
         this%coef_ref%volume)

    call field_rzero(this%corr)
    if (rnorm .gt. this%ksp%abs_tol) then
       mon(1) = this%ksp%solve(this%Ax, this%corr, this%rhs%x, n, &
            this%coef_ref, this%bc_projector, this%coef_ref%gs_h)
       this%last_iter = mon(1)%iter
       this%last_mon(comp) = mon(1)
       if (this%proj_size .gt. 0) then
          call this%proj(comp)%project_back(this%corr%x, this%Ax, &
               this%coef_ref, this%bc_projector, this%coef_ref%gs_h, n)
       end if
    else
       this%last_iter = 0
       this%last_mon(comp)%iter = 0
       this%last_mon(comp)%res_start = rnorm
       this%last_mon(comp)%res_final = rnorm
       if (this%proj(comp)%m .gt. 0) then
          call copy(this%corr%x, this%proj(comp)%xbar, n)
       end if
    end if
    this%last_mon(comp)%name = mon_name(comp)
    call field_add2(w, this%corr, n)

    call profiler_end_region('ALE mesh extension')
  end subroutine ale_mesh_extension_solve

  !> Destructor.
  subroutine ale_mesh_extension_free(this)
    class(ale_mesh_extension_t), intent(inout) :: this
    integer :: i

    do i = 1, 3
       call this%proj(i)%free()
    end do
    if (allocated(this%ksp)) then
       call this%ksp%free()
       deallocate(this%ksp)
    end if
    if (allocated(this%pc)) then
       call this%pc%free()
       deallocate(this%pc)
    end if
    if (allocated(this%Ax)) then
       call this%Ax%free()
       deallocate(this%Ax)
    end if
    call this%bc_projector%free()
    call this%rhs%free()
    call this%corr%free()
    call this%coef_ref%free()
  end subroutine ale_mesh_extension_free

end module ale_mesh_extension
