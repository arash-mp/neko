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
!> Elastic solid solver.
!! @details Displacement-based, total Lagrangian spectral element solver on
!! its own mesh. In time Newmark (constant average acceleration), BDF2 or
!! generalized-alpha (Chung and Hulbert, 1993), and a Newton loop around a
!! coupled CG solve in space. Runs on the CPU and on CUDA and HIP devices.
!! An incompressible material also has the semi-implicit scheme: explicit
!! central difference substeps with one pressure solve each.
module solid
  use num_types, only : rp, dp, i8
  use json_module, only : json_file
  use json_utils, only : json_get, json_get_or_default, json_extract_item
  use mesh, only : mesh_t
  use space, only : space_t, GLL
  use dofmap, only : dofmap_t
  use gather_scatter, only : gs_t, GS_OP_ADD, GS_OP_MAX
  use coefs, only : coef_t
  use field, only : field_t
  use checkpoint_payload, only : checkpoint_payload_t
  use file, only : file_t
  use zero_dirichlet, only : zero_dirichlet_t
  use bc_list, only : bc_list_t
  use vector_bc_projector, only : segregated_vector_bc_projector_t
  use precon, only : pc_t, precon_factory
  use math, only : vlsc3, glsc3, rzero, cfill, masked_gather_copy_0, pi
  use field_math, only : field_rzero, field_copy, field_cmult, field_cmult2, &
       field_add2, field_add3, field_sub2, field_sub3, field_add2s1, &
       field_add2s2, field_add3s2, field_addcol3, field_addcol3s2, &
       field_col2, field_col3, field_invcol3, field_glmin, field_glmax, &
       field_masked_scatter_copy_0
  use utils, only : neko_error, nonlinear_index
  use vector, only : vector_t
  use logger, only : neko_log, LOG_SIZE
  use neko_config, only : NEKO_BCKND_DEVICE, NEKO_BCKND_CUDA, NEKO_BCKND_HIP
  use device, only : device_map, device_unmap, device_memcpy, &
       HOST_TO_DEVICE, DEVICE_TO_HOST
  use device_math, only : device_rzero, device_cmult, device_vdot3, &
       device_glsc2, device_glsc3, device_masked_gather_copy_0
  use, intrinsic :: iso_c_binding, only : c_ptr, c_null_ptr, c_associated
  use comm, only : NEKO_COMM, pe_rank, MPI_REAL_PRECISION
  use mpi_f08, only : MPI_Allreduce, MPI_IN_PLACE, MPI_MIN, MPI_MAX, &
       MPI_INTEGER, MPI_SUM
  use solid_material, only : solid_material_t, SOLID_MATERIAL_LINEAR, &
       SOLID_MATERIAL_STVK, SOLID_MATERIAL_NEO_HOOKEAN, &
       SOLID_MATERIAL_MOONEY_RIVLIN, solid_material_mean_pressure
  use solid_operators, only : solid_internal_force, solid_viscous_force, &
       solid_internal_force_mixed, solid_tangent_apply_mixed, &
       solid_volume_change, solid_pressure_force, solid_volume_rate
  use solid_mixed, only : solid_mixed_t, solid_mixed_vec_t
  use solid_operators_device, only : device_solid_internal_force, &
       device_solid_viscous_force, device_solid_internal_force_mixed, &
       device_solid_tangent_apply_mixed, device_solid_volume_ratio, &
       device_solid_pressure_force, device_solid_volume_rate, &
       device_solid_volume_change
  use ax_solid, only : ax_solid_t
  use solid_pmg, only : solid_pmg_t
  use user_intf, only : user_t
  use time_state, only : time_state_t
  implicit none
  private

  !> Time schemes of the dynamic solve.
  integer, parameter, public :: SOLID_NEWMARK = 1
  integer, parameter, public :: SOLID_BDF2 = 2
  integer, parameter, public :: SOLID_GENALPHA = 3
  integer, parameter, public :: SOLID_SEMI_IMPLICIT = 4

  !> Holder of one scalar preconditioner.
  type :: solid_pc_t
     class(pc_t), allocatable :: pc
  end type solid_pc_t

  !> Elastic solid on its own mesh.
  type, public :: solid_t
     type(mesh_t) :: msh
     type(space_t) :: Xh
     type(dofmap_t) :: dm
     type(gs_t) :: gs
     type(coef_t) :: coef
     type(solid_material_t) :: mat

     !> Trial state at the new time level: displacement, velocity,
     !! acceleration.
     type(field_t) :: dx, dy, dz
     type(field_t) :: vx, vy, vz
     type(field_t) :: acx, acy, acz
     !> Committed state at the old time level.
     type(field_t) :: dx_n, dy_n, dz_n
     type(field_t) :: vx_n, vy_n, vz_n
     type(field_t) :: acx_n, acy_n, acz_n
     !> Time scheme: SOLID_NEWMARK, SOLID_BDF2, SOLID_GENALPHA or
     !! SOLID_SEMI_IMPLICIT.
     integer :: time_scheme = SOLID_NEWMARK
     !> Spectral radius at infinite frequency of the generalized-alpha
     !! scheme, 1 for no damping, 0 for the strongest.
     real(kind=rp) :: rho_inf = 1.0_rp
     !> The velocity handed to the fluid and the mesh position follow BDF2
     !! of the displacement (BDF2 and generalized-alpha) instead of the
     !! Newmark velocity with a Crank-Nicolson position.
     logical :: bdf_kinematics = .false.
     !> Velocity of the trial state handed to the fluid.
     type(field_t) :: vfx, vfy, vfz
     !> Impedance of the solid surface at the interface facet nodes, zero
     !! elsewhere, see interface_impedance; or its compliance, see
     !! interface_compliance.
     type(field_t) :: imp
     !> Committed displacement and velocity one level older, the time step
     !! of the last trial and of the last committed step, and the number of
     !! committed steps.
     type(field_t) :: dx_nm, dy_nm, dz_nm
     type(field_t) :: vx_nm, vy_nm, vz_nm
     real(kind=rp) :: dt_trial = 0.0_rp
     real(kind=rp) :: dt_prev = 0.0_rp
     integer :: n_commit = 0
     !> dt_prev, n_commit and the time scheme as reals, the form in which a
     !! checkpoint holds them.
     real(kind=rp) :: chkp_state(3) = 0.0_rp
     !> Generalized-alpha: internal force minus load of the trial state and
     !! of the committed state, element-local.
     type(field_t) :: s(3), s_n(3)
     !> Newton increment.
     type(field_t) :: dd(3)
     !> Displacement gradient of the trial state at every node, H_flat is
     !! the same storage as one vector, which is what a device maps.
     real(kind=rp), pointer :: H(:, :, :, :, :, :) => null()
     real(kind=rp), pointer :: H_flat(:) => null()
     type(c_ptr) :: H_d = c_null_ptr

     !> Dead loads (body force and prescribed traction), element-local.
     type(field_t) :: fdead(3)
     !> Load of the fluid on the FSI interface, element-local.
     type(field_t) :: fif(3)
     !> Sum of the dead loads and the interface load.
     type(field_t) :: fext(3)
     !> Robin term on the FSI interface, alpha * area * (v - v_fluid):
     !! alpha * area per node and alpha * area * v_fluid, element-local.
     logical :: robin = .false.
     type(field_t) :: rob_diag
     type(field_t) :: rob_f(3)
     !> Residual.
     type(field_t) :: r(3)
     !> Density times the mass matrix, and a work field.
     type(field_t) :: rhoB
     type(field_t) :: work

     !> Homogeneous Dirichlet conditions, one per component.
     type(zero_dirichlet_t) :: bc_fixed(3)
     type(bc_list_t) :: bclst(3)
     type(segregated_vector_bc_projector_t) :: bc_projector

     !> Marks the FSI interface, used for its facet-node list.
     type(zero_dirichlet_t) :: bc_interface
     !> Number of facet nodes on the FSI interface on this rank.
     integer :: n_if = 0
     !> Reference coordinates of the interface facet nodes.
     real(kind=rp), allocatable :: if_x(:), if_y(:), if_z(:)
     !> Number of nodes on the FSI interface on this rank (the mask of
     !! bc_interface), and the position in it of each interface facet node.
     integer :: n_if_nodes = 0
     integer, allocatable :: if_pos(:)
     !> Positions in H_flat of the displacement gradient of each interface
     !! facet node (nine per node, the count in entry 0), and the buffer
     !! they are gathered to.
     integer, allocatable :: if_hmsk(:)
     type(c_ptr) :: if_hmsk_d = c_null_ptr
     type(vector_t) :: if_hbuf
     !> Buffer for one value per interface node.
     type(vector_t) :: if_buf

     !> Linear and nonlinear solver.
     type(ax_solid_t) :: tangent
     !> Preconditioner of the tangent: one scalar preconditioner per
     !! displacement component, each for the Helmholtz operator
     !! \f$ (\lambda + 2 \mu) A + c_m \rho B \f$ with the Dirichlet
     !! conditions of its component. The type is chosen in the case file.
     type(solid_pc_t) :: pc(3)
     !> Coupled p-multigrid preconditioner, which acts on the three
     !! components together and replaces pc(1:3) for the type coupled_pmg.
     type(solid_pmg_t) :: pmg
     logical :: pc_coupled = .false.
     !> The coupled preconditioner estimates its eigenvalues and tracks its
     !! mode set at its next update. Set by commit, so this happens once
     !! per time step, at its first linear solve; the state and the mass
     !! coefficient change little or not at all within a step.
     logical :: pmg_track = .true.
     !> Order of the start value of the first trial solve of a time step:
     !! 0 the committed displacement, 1 with the committed velocity held
     !! over the step, 2 with the velocity extrapolated linearly through the
     !! last two committed steps, see solve_trial.
     integer :: predictor_order
     !> No trial solve was done since the last commit or restart.
     logical :: predictor_pending = .false.
     character(len=:), allocatable :: pc_type
     type(json_file) :: pc_params
     !> Mass coefficient the preconditioner was built with.
     real(kind=rp) :: pc_mass_coef = -1.0_rp
     integer :: ksp_max_iter
     real(kind=rp) :: ksp_rel_tol
     real(kind=rp) :: ksp_abs_tol
     !> Work fields of the conjugate gradient solver, one per displacement
     !! component.
     type(field_t) :: cg_r(3), cg_z(3), cg_p(3), cg_w(3)
     !> Load of an interface stress and the displacement response of the
     !! trial state to it, see solve_load_response.
     type(field_t) :: zf(3), zl(3)
     integer :: newton_max_iter
     real(kind=rp) :: newton_abs_tol
     real(kind=rp) :: newton_rel_tol
     !> Forcing term of the linear solves chosen by Eisenstat and Walker
     !! (1996), choice 2, instead of the constant ksp_rel_tol.
     logical :: forcing_ew
     real(kind=rp) :: forcing_gamma
     real(kind=rp) :: forcing_exponent
     !> Line search on the Newton increment, and the residual before the
     !! increment.
     logical :: line_search
     integer :: line_search_max_steps
     real(kind=rp) :: line_search_tol
     type(field_t) :: ls_r(3)
     !> Projection space of the linear solves: previous Newton increments
     !! X, orthonormal in the tangent inner product, and B = K_T X. First
     !! index is the displacement component, second the basis vector.
     integer :: proj_size
     integer :: proj_m = 0
     type(field_t), allocatable :: proj_x(:, :), proj_b(:, :)
     type(field_t) :: proj_xbar(3)
     !> Newton and CG iterations of the last solve.
     integer :: last_newton_iter = 0
     integer :: last_ksp_iter = 0
     !> Newton residual at the start and at the end of the last solve.
     real(kind=rp) :: last_res_start = 0.0_rp
     real(kind=rp) :: last_res_final = 0.0_rp
     !> Tolerance the residual norm of the last Newton solve was compared
     !! with.
     real(kind=rp) :: last_tol = 0.0_rp

     !> Incompressible material: the pressure space, the vectors of the
     !! MINRES solver (two each of the Lanczos vectors, the preconditioned
     !! Lanczos vectors and the search directions, used in turns), the
     !! tolerance of the Newton iteration on the root mean square volume
     !! change and that value of the last solve, and the preconditioner of
     !! the Laplacian of the pressure space.
     type(solid_mixed_t) :: mix
     type(solid_mixed_vec_t) :: mr_v(2), mr_z(2), mr_w(2)
     real(kind=rp) :: vol_tol = 0.0_rp
     real(kind=rp) :: last_vol_res = 0.0_rp
     character(len=:), allocatable :: pc_p_type
     type(json_file) :: pc_p_params
     !> Output of an incompressible material at the nodes of the
     !! displacement, see output_pressure: the mean pressure and the
     !! pressure unknown.
     type(field_t) :: p_mean, p_nodes

     !> Semi-implicit scheme of an incompressible material, see
     !! semi_implicit_step. The half-step velocity of the last substep is
     !! kept in vx, vy, vz and their committed copies.
     !> Target of the substep size over the stability limit, the largest
     !! time step over half the shortest period of the solid that a
     !! coupling scheme may take, and the number of power iterations per
     !! time step that follow the two limits.
     real(kind=rp) :: si_cfl = 0.0_rp
     real(kind=rp) :: si_step_cfl = 0.0_rp
     integer :: si_pow_iter = 0
     !> Size of the last substep of the trial step and of the committed
     !! step, zero before the first step. si_state is the committed one in
     !! the form a checkpoint holds it.
     real(kind=rp) :: si_dt = 0.0_rp
     real(kind=rp) :: si_dt_n = 0.0_rp
     real(kind=rp) :: si_state(1) = 0.0_rp
     !> Committed pressure.
     type(field_t) :: si_p_n
     !> Interface load of the two last committed steps, element-local.
     type(field_t) :: fif_n(3), fif_nm(3)
     !> Inverse of the assembled mass matrix times the density.
     type(field_t) :: si_minv
     !> Vectors of the power iterations for the largest eigenvalues of
     !! \f$ M^{-1} K \f$ and \f$ M^{-1} C_v \f$, the eigenvalues, and
     !! what is still to do in this time step and in this run.
     type(field_t) :: si_xk(3), si_xc(3)
     real(kind=rp) :: si_lk = 0.0_rp
     real(kind=rp) :: si_lc = 0.0_rp
     logical :: si_estimate_pending = .true.
     logical :: si_estimate_first = .true.
     !> Work fields of the pressure CG solver.
     type(field_t) :: si_r, si_z, si_d, si_w
     !> Substeps of the last solve, their size over the stability limit,
     !! the time step over half the shortest period of the solid, and the
     !! weight of the interface load of the solve in its substeps.
     integer :: last_substeps = 0
     real(kind=rp) :: last_cfl = 0.0_rp
     real(kind=rp) :: last_step_cfl = 0.0_rp
     real(kind=rp) :: last_load_weight = 0.0_rp

     !> Number of load increments of a static solve.
     integer :: load_steps = 1

     !> Monitored points: for each one the owner rank and the linear index
     !! of the nearest node.
     integer :: n_monitor = 0
     integer, allocatable :: monitor_rank(:)
     integer, allocatable :: monitor_idx(:)
   contains
     procedure, pass(this) :: init => solid_init
     procedure, pass(this) :: free => solid_free
     procedure, pass(this) :: solve_trial => solid_solve_trial
     procedure, pass(this) :: solve_static => solid_solve_static
     procedure, pass(this) :: commit => solid_commit
     procedure, pass(this) :: bdf_coeffs => solid_bdf_coeffs
     procedure, pass(this) :: register_checkpoint => &
          solid_register_checkpoint
     procedure, pass(this) :: restart => solid_restart
     procedure, pass(this) :: set_interface_stress => &
          solid_set_interface_stress
     procedure, pass(this) :: set_interface_robin => &
          solid_set_interface_robin
     procedure, pass(this) :: solve_load_response => &
          solid_solve_load_response
     procedure, pass(this) :: add_load_response => solid_add_load_response
     procedure, pass(this) :: velocity_per_displacement => &
          solid_velocity_per_displacement
     procedure, pass(this) :: interface_impedance => &
          solid_interface_impedance
     procedure, pass(this) :: interface_compliance => &
          solid_interface_compliance
     procedure, pass(this) :: monitor_value => solid_monitor_value
     procedure, pass(this) :: output_pressure => solid_output_pressure
     procedure, pass(this) :: volume_ratio_range => solid_volume_ratio_range
     procedure, pass(this), private :: newton => solid_newton
     procedure, pass(this), private :: semi_implicit_step => &
          solid_semi_implicit_step
     procedure, pass(this), private :: si_substep => solid_si_substep
     procedure, pass(this), private :: si_stability_estimate => &
          solid_si_stability_estimate
     procedure, pass(this), private :: si_power_iteration => &
          solid_si_power_iteration
     procedure, pass(this), private :: si_boundary_block => &
          solid_si_boundary_block
     procedure, pass(this), private :: si_schur_apply => &
          solid_si_schur_apply
     procedure, pass(this), private :: si_pressure_cg => &
          solid_si_pressure_cg
     procedure, pass(this), private :: si_pdot => solid_si_pdot
     procedure, pass(this), private :: residual => solid_residual
     procedure, pass(this), private :: internal_force => solid_internal_force_bcknd
     procedure, pass(this), private :: bdf_derivative => solid_bdf_derivative
     procedure, pass(this), private :: pc_build => solid_pc_build
     procedure, pass(this), private :: pcg => solid_pcg
     procedure, pass(this), private :: minres => solid_minres
     procedure, pass(this), private :: mixed_apply => solid_mixed_apply
     procedure, pass(this), private :: mixed_precon => solid_mixed_precon
     procedure, pass(this), private :: mixed_boundary_block => &
          solid_mixed_boundary_block
     procedure, pass(this), private :: norm => solid_norm
     procedure, pass(this), private :: proj_dot => solid_proj_dot
     procedure, pass(this), private :: proj_orthonormalize => &
          solid_proj_orthonormalize
     procedure, pass(this), private :: proj_refresh => solid_proj_refresh
     procedure, pass(this), private :: proj_on => solid_proj_on
     procedure, pass(this), private :: proj_add => solid_proj_add
     procedure, pass(this), private :: setup_bcs => solid_setup_bcs
     procedure, pass(this), private :: setup_monitor => solid_setup_monitor
  end type solid_t

contains

  !> Read the mesh and the parameters and set up the solver.
  !! @param params The solid parameters, i.e. the `solid` block.
  !! @param lx Number of GLL points in each direction.
  !! @param user User routines; solid_mesh_setup may deform the solid mesh.
  !! @param time The time state.
  subroutine solid_init(this, params, lx, user, time)
    class(solid_t), intent(inout), target :: this
    type(json_file), intent(inout) :: params
    integer, intent(in) :: lx
    type(user_t), intent(in) :: user
    type(time_state_t), intent(in) :: time
    type(file_t) :: msh_file
    character(len=:), allocatable :: str, material
    character(len=LOG_SIZE) :: log_buf
    real(kind=rp) :: E, nu
    real(kind=rp), allocatable :: vec(:)
    integer :: n, c, j

    if (NEKO_BCKND_DEVICE .eq. 1 .and. NEKO_BCKND_CUDA .eq. 0 .and. &
         NEKO_BCKND_HIP .eq. 0) then
       call neko_error("solid: the device backend must be CUDA or HIP")
    end if

    call neko_log%section("Solid")

    call json_get(params, 'mesh_file', str)
    call msh_file%init(str)
    call msh_file%read(this%msh)
    if (this%msh%gdim .ne. 3) then
       call neko_error("solid: the mesh must be three-dimensional")
    end if
    call user%solid_mesh_setup(this%msh, time)

    call this%Xh%init(GLL, lx, lx, lx)
    call this%dm%init(this%msh, this%Xh)
    call this%gs%init(this%dm)
    call this%coef%init(this%gs)
    n = this%dm%size()

    ! Material
    call json_get(params, 'material.type', str)
    call json_get(params, 'material.density', this%mat%rho)
    select case (trim(str))
    case ('linear')
       this%mat%law = SOLID_MATERIAL_LINEAR
    case ('stvk')
       this%mat%law = SOLID_MATERIAL_STVK
    case ('neo_hookean')
       this%mat%law = SOLID_MATERIAL_NEO_HOOKEAN
    case ('mooney_rivlin')
       this%mat%law = SOLID_MATERIAL_MOONEY_RIVLIN
    case default
       call neko_error("solid: material.type must be 'linear', 'stvk', " // &
            "'neo_hookean' or 'mooney_rivlin'")
    end select
    if (this%mat%law .eq. SOLID_MATERIAL_MOONEY_RIVLIN) then
       call json_get(params, 'material.c1', this%mat%c1)
       call json_get(params, 'material.c2', this%mat%c2)
       call json_get(params, 'material.bulk_modulus', this%mat%kappa)
       ! Lame parameters of the small strain limit
       this%mat%mu = 2.0_rp * (this%mat%c1 + this%mat%c2)
       this%mat%lambda = this%mat%kappa - 2.0_rp * this%mat%mu / 3.0_rp
    else
       call json_get(params, 'material.young_modulus', E)
       call json_get(params, 'material.poisson_ratio', nu)
       this%mat%mu = E / (2.0_rp * (1.0_rp + nu))
       ! A Poisson ratio of exactly 0.5 is the incompressible material: the
       ! pressure is an unknown and the law has no volumetric term
       this%mat%incompressible = nu .eq. 0.5_rp
       if (this%mat%incompressible) then
          if (this%mat%law .ne. SOLID_MATERIAL_NEO_HOOKEAN) then
             call neko_error("solid: material.poisson_ratio 0.5 " // &
                  "(incompressible) needs the material type 'neo_hookean'")
          end if
          this%mat%lambda = 0.0_rp
       else
          this%mat%lambda = E * nu / ((1.0_rp + nu) * (1.0_rp - 2.0_rp * nu))
       end if
    end if
    call json_get_or_default(params, 'material.viscosity', this%mat%visc, &
         0.0_rp)
    if (this%mat%visc .lt. 0.0_rp) then
       call neko_error("solid: 'material.viscosity' must not be negative")
    end if

    material = trim(str)

    ! Fields
    call this%dx%init(this%dm, 'solid_dx')
    call this%dy%init(this%dm, 'solid_dy')
    call this%dz%init(this%dm, 'solid_dz')
    call this%vx%init(this%dm, 'solid_vx')
    call this%vy%init(this%dm, 'solid_vy')
    call this%vz%init(this%dm, 'solid_vz')
    call this%acx%init(this%dm, 'solid_acx')
    call this%acy%init(this%dm, 'solid_acy')
    call this%acz%init(this%dm, 'solid_acz')
    call this%dx_n%init(this%dm, 'solid_dx_n')
    call this%dy_n%init(this%dm, 'solid_dy_n')
    call this%dz_n%init(this%dm, 'solid_dz_n')
    call this%vx_n%init(this%dm, 'solid_vx_n')
    call this%vy_n%init(this%dm, 'solid_vy_n')
    call this%vz_n%init(this%dm, 'solid_vz_n')
    call this%acx_n%init(this%dm, 'solid_acx_n')
    call this%vfx%init(this%dm, 'solid_vfx')
    call this%imp%init(this%dm, 'solid_impedance')
    call this%vfy%init(this%dm, 'solid_vfy')
    call this%vfz%init(this%dm, 'solid_vfz')
    call this%dx_nm%init(this%dm, 'solid_dx_nm')
    call this%dy_nm%init(this%dm, 'solid_dy_nm')
    call this%dz_nm%init(this%dm, 'solid_dz_nm')
    call this%vx_nm%init(this%dm, 'solid_vx_nm')
    call this%vy_nm%init(this%dm, 'solid_vy_nm')
    call this%vz_nm%init(this%dm, 'solid_vz_nm')
    call this%acy_n%init(this%dm, 'solid_acy_n')
    call this%acz_n%init(this%dm, 'solid_acz_n')
    ! Fields are zero after init, on the host and on the device
    do c = 1, 3
       call this%dd(c)%init(this%dm, 'solid_dd')
       call this%fdead(c)%init(this%dm, 'solid_fdead')
       call this%fif(c)%init(this%dm, 'solid_fif')
       call this%fext(c)%init(this%dm, 'solid_fext')
       call this%rob_f(c)%init(this%dm, 'solid_rob_f')
       call this%r(c)%init(this%dm, 'solid_r')
       call this%cg_r(c)%init(this%dm, 'solid_cg_r')
       call this%cg_z(c)%init(this%dm, 'solid_cg_z')
       call this%cg_p(c)%init(this%dm, 'solid_cg_p')
       call this%cg_w(c)%init(this%dm, 'solid_cg_w')
       call this%zl(c)%init(this%dm, 'solid_zl')
       call this%zf(c)%init(this%dm, 'solid_zf')
       call this%proj_xbar(c)%init(this%dm, 'solid_proj_xbar')
    end do
    call this%rob_diag%init(this%dm, 'solid_rob_diag')
    call this%rhoB%init(this%dm, 'solid_rhoB')
    call this%work%init(this%dm, 'solid_work')

    allocate(this%H_flat(9 * n))
    this%H_flat = 0.0_rp
    this%H(1:3, 1:3, 1:lx, 1:lx, 1:lx, 1:this%msh%nelv) => this%H_flat
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_map(this%H_flat, this%H_d, 9 * n)
       call device_rzero(this%H_d, 9 * n)
    end if

    this%rhoB%x = this%mat%rho * this%coef%B
    call this%rhoB%copy_from(HOST_TO_DEVICE, .false.)

    ! Body force, a dead load per unit reference volume: rho * b * B
    if (params%valid_path('body_force')) then
       call json_get(params, 'body_force', vec, expected_size = 3)
       do c = 1, 3
          this%fdead(c)%x = this%mat%rho * vec(c) * this%coef%B
       end do
    end if

    if (this%mat%incompressible) then
       ! Polynomial order of the pressure, relative to the order N of the
       ! displacement
       call json_get(params, 'pressure_order', str)
       select case (trim(str))
       case ('N-1')
          call this%mix%init(this%msh, this%coef, 1)
       case ('N-2')
          call this%mix%init(this%msh, this%coef, 2)
       case default
          call neko_error("solid: pressure_order must be 'N-1' or 'N-2'")
       end select
       call this%p_mean%init(this%dm, 'solid_p_mean')
       call this%p_nodes%init(this%dm, 'solid_p_nodes')
    end if
    call this%setup_bcs(params)
    do c = 1, 3
       call this%fdead(c)%copy_from(HOST_TO_DEVICE, c .eq. 3)
    end do

    ! Solver
    call json_get_or_default(params, 'solver.max_iterations', &
         this%ksp_max_iter, 5000)
    call json_get_or_default(params, 'solver.relative_tolerance', &
         this%ksp_rel_tol, 1.0e-6_rp)
    call json_get(params, 'solver.preconditioner.type', this%pc_type)
    call json_get(params, 'solver.preconditioner', this%pc_params)
    if (trim(this%pc_type) .eq. 'hsmg') then
       call neko_error('solid: the linear solver does not converge with ' // &
            'the hsmg preconditioner, which is built for the pressure ' // &
            'Poisson problem. Use phmg or jacobi')
    end if
    call json_get(params, 'solver.projection_space_size', this%proj_size)
    if (this%proj_size .lt. 0) then
       call neko_error('solid: solver.projection_space_size must not ' // &
            'be negative')
    end if
    allocate(this%proj_x(3, this%proj_size))
    allocate(this%proj_b(3, this%proj_size))
    do j = 1, this%proj_size
       do c = 1, 3
          call this%proj_x(c, j)%init(this%dm, 'solid_proj_x')
          call this%proj_b(c, j)%init(this%dm, 'solid_proj_b')
       end do
    end do
    call json_get_or_default(params, 'newton.max_iterations', &
         this%newton_max_iter, 30)
    call json_get_or_default(params, 'newton.absolute_tolerance', &
         this%newton_abs_tol, 1.0e-12_rp)
    call json_get_or_default(params, 'newton.relative_tolerance', &
         this%newton_rel_tol, 1.0e-8_rp)
    call json_get(params, 'newton.predictor_order', this%predictor_order)
    if (this%predictor_order .lt. 0 .or. this%predictor_order .gt. 2) then
       call neko_error('solid: newton.predictor_order must be 0, 1 or 2')
    end if
    call json_get_or_default(params, 'solver.forcing', str, 'constant')
    select case (str)
    case ('constant')
       this%forcing_ew = .false.
    case ('eisenstat_walker')
       this%forcing_ew = .true.
       call json_get_or_default(params, 'solver.forcing_gamma', &
            this%forcing_gamma, 0.9_rp)
       call json_get_or_default(params, 'solver.forcing_exponent', &
            this%forcing_exponent, 2.0_rp)
    case default
       call neko_error('solid: unknown solver.forcing ' // trim(str))
    end select
    call json_get_or_default(params, 'newton.line_search', str, 'none')
    select case (str)
    case ('none')
       this%line_search = .false.
    case ('critical_point')
       this%line_search = .true.
       call json_get_or_default(params, 'newton.line_search_max_steps', &
            this%line_search_max_steps, 8)
       call json_get_or_default(params, 'newton.line_search_tolerance', &
            this%line_search_tol, 0.5_rp)
       do c = 1, 3
          call this%ls_r(c)%init(this%dm, 'solid_ls_r')
       end do
    case default
       call neko_error('solid: unknown newton.line_search ' // trim(str))
    end select
    call json_get_or_default(params, 'load_steps', this%load_steps, 1)
    call json_get_or_default(params, 'time_scheme', str, 'newmark')
    select case (str)
    case ('newmark')
       this%time_scheme = SOLID_NEWMARK
    case ('bdf2')
       this%time_scheme = SOLID_BDF2
    case ('generalized_alpha')
       this%time_scheme = SOLID_GENALPHA
       call json_get(params, 'rho_infinity', this%rho_inf)
       if (this%rho_inf .lt. 0.0_rp .or. this%rho_inf .gt. 1.0_rp) then
          call neko_error('solid: rho_infinity must be between 0 and 1')
       end if
       do c = 1, 3
          call this%s(c)%init(this%dm, 'solid_s')
          call this%s_n(c)%init(this%dm, 'solid_s_n')
       end do
    case ('semi_implicit')
       this%time_scheme = SOLID_SEMI_IMPLICIT
       if (.not. this%mat%incompressible) then
          call neko_error("solid: time_scheme 'semi_implicit' needs " // &
               "material.poisson_ratio 0.5 (incompressible)")
       end if
       if (this%predictor_order .ne. 0) then
          call neko_error("solid: time_scheme 'semi_implicit' has no " // &
               "start value, set newton.predictor_order to 0")
       end if
       call json_get(params, 'semi_implicit.cfl', this%si_cfl)
       call json_get(params, 'semi_implicit.step_cfl', this%si_step_cfl)
       call json_get(params, 'semi_implicit.stability_iterations', &
            this%si_pow_iter)
       if (this%si_cfl .le. 0.0_rp .or. this%si_cfl .gt. 1.0_rp) then
          call neko_error('solid: semi_implicit.cfl must be above 0 ' // &
               'and at most 1')
       end if
       if (this%si_step_cfl .le. 0.0_rp .or. this%si_step_cfl .gt. 1.0_rp) then
          call neko_error('solid: semi_implicit.step_cfl must be above 0 ' // &
               'and at most 1')
       end if
       if (this%si_pow_iter .lt. 1) then
          call neko_error('solid: semi_implicit.stability_iterations ' // &
               'must be at least 1')
       end if
       do c = 1, 3
          call this%fif_n(c)%init(this%dm, 'solid_fif_n')
          call this%fif_nm(c)%init(this%dm, 'solid_fif_nm')
          call this%si_xk(c)%init(this%dm, 'solid_si_xk')
          call this%si_xc(c)%init(this%dm, 'solid_si_xc')
       end do
       call this%si_minv%init(this%dm, 'solid_si_minv')
       this%si_minv%x = this%coef%Binv / this%mat%rho
       call this%si_minv%copy_from(HOST_TO_DEVICE, .true.)
       call this%si_p_n%init(this%mix%dm, 'solid_si_p_n')
       call this%si_r%init(this%mix%dm, 'solid_si_r')
       call this%si_z%init(this%mix%dm, 'solid_si_z')
       call this%si_d%init(this%mix%dm, 'solid_si_d')
       call this%si_w%init(this%mix%dm, 'solid_si_w')
    case default
       call neko_error('solid: unknown time_scheme ' // trim(str))
    end select
    this%bdf_kinematics = this%time_scheme .ne. SOLID_NEWMARK

    if (this%mat%incompressible) then
       ! The linear system is symmetric and indefinite, which rules out
       ! what relies on a positive definite tangent
       if (this%proj_size .gt. 0) then
          call neko_error('solid: material.poisson_ratio 0.5 ' // &
               '(incompressible) needs solver.projection_space_size 0')
       end if
       if (this%forcing_ew) then
          call neko_error("solid: material.poisson_ratio 0.5 " // &
               "(incompressible) needs solver.forcing 'constant'")
       end if
       if (this%line_search) then
          call neko_error("solid: material.poisson_ratio 0.5 " // &
               "(incompressible) needs newton.line_search 'none'")
       end if
       if (trim(this%pc_type) .eq. 'coupled_pmg') then
          call neko_error('solid: material.poisson_ratio 0.5 ' // &
               '(incompressible) needs the preconditioner jacobi or ' // &
               'phmg, coupled_pmg is not available for it')
       end if
       if (.not. params%valid_path('solver.pressure_preconditioner')) then
          call neko_error('solid: material.poisson_ratio 0.5 ' // &
               '(incompressible) needs solver.pressure_preconditioner')
       end if
       call json_get(params, 'newton.volume_tolerance', this%vol_tol)
       call json_get(params, 'solver.pressure_preconditioner.type', &
            this%pc_p_type)
       call json_get(params, 'solver.pressure_preconditioner', &
            this%pc_p_params)
       call this%mix%finalize_bcs(this%pc_p_type, this%pc_p_params)
       do j = 1, 2
          call this%mix%vec_init(this%mr_v(j))
          call this%mix%vec_init(this%mr_z(j))
          call this%mix%vec_init(this%mr_w(j))
       end do
    end if

    ! Coefficients of the scalar Helmholtz operator that the preconditioner
    ! approximates. The mass term is set when the preconditioner is built.
    call cfill(this%coef%h1, this%mat%lambda + 2.0_rp * this%mat%mu, n)
    call rzero(this%coef%h2, n)
    this%coef%ifh2 = .true.
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(this%coef%h1, this%coef%h1_d, n, HOST_TO_DEVICE, &
            .false.)
       call device_memcpy(this%coef%h2, this%coef%h2_d, n, HOST_TO_DEVICE, &
            .true.)
    end if

    this%tangent%H => this%H
    this%tangent%H_d = this%H_d
    this%tangent%mat => this%mat

    ! Settings
    write(log_buf, '(A,A)') 'Material        : ', material
    call neko_log%message(log_buf)
    write(log_buf, '(A,ES13.6,A,ES13.6,A,ES13.6)') 'rho             : ', &
         this%mat%rho, '  lambda: ', this%mat%lambda, '  mu: ', this%mat%mu
    call neko_log%message(log_buf)
    write(log_buf, '(A,ES13.6)') 'viscosity       : ', this%mat%visc
    call neko_log%message(log_buf)
    if (this%mat%incompressible) then
       write(log_buf, '(A,I0,A,ES10.3)') &
            'Incompressible  : pressure lx: ', this%mix%Xp%lx, &
            '   volume tol: ', this%vol_tol
       call neko_log%message(log_buf)
    end if
    if (this%mat%law .eq. SOLID_MATERIAL_MOONEY_RIVLIN) then
       write(log_buf, '(A,ES13.6,A,ES13.6,A,ES13.6)') 'c1              : ', &
            this%mat%c1, '  c2: ', this%mat%c2, '  kappa: ', this%mat%kappa
       call neko_log%message(log_buf)
    end if
    write(log_buf, '(A,I0,A,I0)') 'Elements        : ', &
         this%msh%glb_nelv, '   lx: ', lx
    call neko_log%message(log_buf)
    if (this%time_scheme .eq. SOLID_GENALPHA) then
       write(log_buf, '(A,A,A,F5.3)') 'Time scheme     : ', trim(str), &
            '   rho_infinity: ', this%rho_inf
    else if (this%time_scheme .eq. SOLID_SEMI_IMPLICIT) then
       write(log_buf, '(A,A,A,F5.3,A,F5.3,A,I0)') 'Time scheme     : ', &
            trim(str), '  cfl: ', this%si_cfl, '  step cfl: ', &
            this%si_step_cfl, '  stab. its: ', this%si_pow_iter
    else
       write(log_buf, '(A,A)') 'Time scheme     : ', trim(str)
    end if
    call neko_log%message(log_buf)
    if (this%time_scheme .eq. SOLID_SEMI_IMPLICIT) then
       write(log_buf, '(A,A)') &
            'Linear solver   : cg on the pressure   preconditioner: ', &
            trim(this%pc_p_type)
    else if (this%mat%incompressible) then
       write(log_buf, '(A,A,A,A)') &
            'Linear solver   : minres   preconditioner: ', &
            trim(this%pc_type), '   pressure: ', trim(this%pc_p_type)
    else
       write(log_buf, '(A,A,A,I0)') &
            'Linear solver   : cg   preconditioner: ', &
            trim(this%pc_type), '   projection space: ', this%proj_size
    end if
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,ES10.3)') '                  max its: ', &
         this%ksp_max_iter, '   rel. tol: ', this%ksp_rel_tol
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,ES10.3,A,ES10.3)') &
         'Newton          : max its: ', this%newton_max_iter, &
         '   abs. tol: ', this%newton_abs_tol, '   rel. tol: ', &
         this%newton_rel_tol
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0)') '                  predictor order: ', &
         this%predictor_order
    call neko_log%message(log_buf)
    if (this%forcing_ew) then
       write(log_buf, '(A,ES10.3,A,ES10.3)') &
            'Forcing         : eisenstat_walker   gamma: ', &
            this%forcing_gamma, '   exponent: ', this%forcing_exponent
       call neko_log%message(log_buf)
    end if
    if (this%line_search) then
       write(log_buf, '(A,I0,A,ES10.3)') &
            'Line search     : critical_point   max steps: ', &
            this%line_search_max_steps, '   tol: ', this%line_search_tol
       call neko_log%message(log_buf)
    end if

    if (params%valid_path('monitor_points')) then
       call this%setup_monitor(params)
    end if

    this%pc_coupled = trim(this%pc_type) .eq. 'coupled_pmg'
    if (this%pc_coupled) then
       call this%pmg%init(this%pc_params, this%msh, this%Xh, this%dm, &
            this%gs, this%coef, this%bc_fixed, this%bc_projector, &
            this%tangent, this%mat)
    end if

    call neko_log%end_section()
  end subroutine solid_init

  !> Read the boundary conditions: `fixed`, `traction` and `fsi_interface`.
  subroutine solid_setup_bcs(this, params)
    class(solid_t), intent(inout), target :: this
    type(json_file), intent(inout) :: params
    type(json_file) :: bc_json
    type(zero_dirichlet_t) :: bc_traction
    character(len=:), allocatable :: bc_type
    integer, allocatable :: zones(:), components(:)
    real(kind=rp), allocatable :: value(:)
    real(kind=rp) :: area
    integer :: i, j, c, m, k, idx(4), n_bcs, lx
    integer, allocatable :: pos(:)
    logical :: has_interface

    lx = this%Xh%lx
    call this%coef%require_facets('solid')

    do c = 1, 3
       call this%bc_fixed(c)%init_from_components(this%coef)
    end do
    call this%bc_interface%init_from_components(this%coef)
    has_interface = .false.

    if (.not. params%valid_path('boundary_conditions')) then
       call neko_error("solid: 'boundary_conditions' is missing")
    end if
    call params%info('boundary_conditions', n_children = n_bcs)

    do i = 1, n_bcs
       call json_extract_item(params, 'boundary_conditions', i, bc_json)
       call json_get(bc_json, 'type', bc_type)
       call json_get(bc_json, 'zone_indices', zones)

       select case (trim(bc_type))
       case ('fixed')
          ! components(c) = 1 fixes displacement component c
          call json_get(bc_json, 'components', components, expected_size = 3)
          do c = 1, 3
             if (components(c) .eq. 1) then
                do j = 1, size(zones)
                   call this%bc_fixed(c)%mark_zone( &
                        this%msh%labeled_zones(zones(j)))
                end do
             end if
          end do
       case ('traction')
          ! Dead load per unit reference area
          call json_get(bc_json, 'value', value, expected_size = 3)
          call bc_traction%init_from_components(this%coef)
          do j = 1, size(zones)
             call bc_traction%mark_zone(this%msh%labeled_zones(zones(j)))
             if (this%mat%incompressible) then
                call this%mix%bc_free%mark_zone( &
                     this%msh%labeled_zones(zones(j)))
             end if
          end do
          call bc_traction%finalize()
          do m = 1, bc_traction%facet_node_msk(0)
             k = bc_traction%facet_node_msk(m)
             idx = nonlinear_index(k, lx, lx, lx)
             area = this%coef%get_area(idx(1), idx(2), idx(3), idx(4), &
                  bc_traction%facet(m))
             do c = 1, 3
                this%fdead(c)%x(k, 1, 1, 1) = this%fdead(c)%x(k, 1, 1, 1) + &
                     value(c) * area
             end do
          end do
          call bc_traction%free()
       case ('fsi_interface')
          do j = 1, size(zones)
             call this%bc_interface%mark_zone( &
                  this%msh%labeled_zones(zones(j)))
             if (this%mat%incompressible) then
                call this%mix%bc_free%mark_zone( &
                     this%msh%labeled_zones(zones(j)))
             end if
          end do
          has_interface = .true.
       case default
          call neko_error("solid: unknown boundary condition type '" // &
               trim(bc_type) // "'")
       end select
    end do

    do c = 1, 3
       call this%bc_fixed(c)%finalize()
       call this%bclst(c)%init()
       call this%bclst(c)%append(this%bc_fixed(c))
    end do
    call this%bc_projector%init(this%coef)
    call this%bc_projector%mark_bc_list_component(this%bclst(1), 'x')
    call this%bc_projector%mark_bc_list_component(this%bclst(2), 'y')
    call this%bc_projector%mark_bc_list_component(this%bclst(3), 'z')
    call this%bc_projector%finalize(.true.)

    call this%bc_interface%finalize()
    this%n_if = 0
    if (has_interface) this%n_if = this%bc_interface%facet_node_msk(0)
    allocate(this%if_x(this%n_if), this%if_y(this%n_if), this%if_z(this%n_if))
    do m = 1, this%n_if
       k = this%bc_interface%facet_node_msk(m)
       this%if_x(m) = this%dm%x%x(k, 1, 1, 1)
       this%if_y(m) = this%dm%y%x(k, 1, 1, 1)
       this%if_z(m) = this%dm%z%x(k, 1, 1, 1)
    end do

    allocate(this%if_pos(this%n_if))
    allocate(this%if_hmsk(0:9 * this%n_if))
    this%if_hmsk(0) = 9 * this%n_if
    this%n_if_nodes = 0
    if (this%n_if .eq. 0) return

    this%n_if_nodes = this%bc_interface%msk(0)
    allocate(pos(this%dm%size()))
    pos = 0
    do m = 1, this%n_if_nodes
       pos(this%bc_interface%msk(m)) = m
    end do
    do m = 1, this%n_if
       k = this%bc_interface%facet_node_msk(m)
       if (pos(k) .eq. 0) then
          call neko_error('solid: interface facet node not in the mask')
       end if
       this%if_pos(m) = pos(k)
       do c = 1, 9
          this%if_hmsk(9 * (m - 1) + c) = 9 * (k - 1) + c
       end do
    end do
    deallocate(pos)
    call this%if_hbuf%init(9 * this%n_if)
    call this%if_buf%init(this%n_if_nodes)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_map(this%if_hmsk, this%if_hmsk_d, 9 * this%n_if + 1)
       call device_memcpy(this%if_hmsk, this%if_hmsk_d, 9 * this%n_if + 1, &
            HOST_TO_DEVICE, sync = .true.)
    end if
  end subroutine solid_setup_bcs

  !> Find the node nearest to each point of `monitor_points`, to monitor
  !! its displacement, and list the points and the nodes found.
  !! @param params The solid parameters, i.e. the `solid` block.
  subroutine solid_setup_monitor(this, params)
    class(solid_t), intent(inout) :: this
    type(json_file), intent(inout) :: params
    real(kind=rp), allocatable :: point(:)
    real(kind=rp) :: dist, dmin, dmin_glb, node(3)
    integer :: i, p, imin, ierr, rank_glb
    character(len=LOG_SIZE) :: log_buf
    character(len=32) :: path
    character(len=6) :: p_str

    call params%info('monitor_points', n_children = this%n_monitor)
    allocate(this%monitor_rank(this%n_monitor))
    allocate(this%monitor_idx(this%n_monitor))

    call neko_log%message('------Solid monitor points-----')
    write(log_buf, '(A6,A3,A9,3(3x,A14))') 'Point ', ' | ', '', &
         'x:', 'y:', 'z:'
    call neko_log%message(log_buf)

    do p = 1, this%n_monitor
       write(path, '(A,I0,A)') 'monitor_points(', p, ')'
       call json_get(params, trim(path), point, expected_size = 3)

       dmin = huge(0.0_rp)
       imin = 0
       do i = 1, this%dm%size()
          dist = (this%dm%x%x(i, 1, 1, 1) - point(1))**2 + &
               (this%dm%y%x(i, 1, 1, 1) - point(2))**2 + &
               (this%dm%z%x(i, 1, 1, 1) - point(3))**2
          if (dist .lt. dmin) then
             dmin = dist
             imin = i
          end if
       end do

       call MPI_Allreduce(dmin, dmin_glb, 1, MPI_REAL_PRECISION, MPI_MIN, &
            NEKO_COMM, ierr)
       ! Lowest rank among the ones that hold a nearest node
       rank_glb = huge(0)
       if (dmin .le. dmin_glb) rank_glb = pe_rank
       call MPI_Allreduce(MPI_IN_PLACE, rank_glb, 1, MPI_INTEGER, MPI_MIN, &
            NEKO_COMM, ierr)

       this%monitor_rank(p) = rank_glb
       this%monitor_idx(p) = imin

       ! Undeformed position of the node found
       node = 0.0_rp
       if (pe_rank .eq. rank_glb) then
          node(1) = this%dm%x%x(imin, 1, 1, 1)
          node(2) = this%dm%y%x(imin, 1, 1, 1)
          node(3) = this%dm%z%x(imin, 1, 1, 1)
       end if
       call MPI_Allreduce(MPI_IN_PLACE, node, 3, MPI_REAL_PRECISION, MPI_SUM, &
            NEKO_COMM, ierr)

       write(p_str, '(I6)') p
       p_str = adjustl(p_str)
       write(log_buf, '(A6,A3,A9,3(3x,ES14.7))') p_str, ' | ', 'requested', &
            point
       call neko_log%message(log_buf)
       write(log_buf, '(A6,A3,A9,3(3x,ES14.7))') p_str, ' | ', 'nearest  ', node
       call neko_log%message(log_buf)
    end do
  end subroutine solid_setup_monitor

  !> Trial displacement of the monitored points, one column per point.
  function solid_monitor_value(this) result(d)
    class(solid_t), intent(inout) :: this
    real(kind=rp) :: d(3, this%n_monitor)
    integer :: p, ierr

    if (this%n_monitor .eq. 0) then
       call neko_error("solid: no 'monitor_points' in the case file")
    end if
    call this%dx%copy_from(DEVICE_TO_HOST, .false.)
    call this%dy%copy_from(DEVICE_TO_HOST, .false.)
    call this%dz%copy_from(DEVICE_TO_HOST, .true.)
    d = 0.0_rp
    do p = 1, this%n_monitor
       if (pe_rank .eq. this%monitor_rank(p)) then
          d(1, p) = this%dx%x(this%monitor_idx(p), 1, 1, 1)
          d(2, p) = this%dy%x(this%monitor_idx(p), 1, 1, 1)
          d(3, p) = this%dz%x(this%monitor_idx(p), 1, 1, 1)
       end if
    end do
    call MPI_Allreduce(MPI_IN_PLACE, d, 3 * this%n_monitor, &
         MPI_REAL_PRECISION, MPI_SUM, NEKO_COMM, ierr)
  end function solid_monitor_value

  !> Scaled L2 norm of an assembled vector field.
  !! @param a The three components.
  function solid_norm(this, a) result(nrm)
    class(solid_t), intent(inout) :: this
    type(field_t), intent(in) :: a(3)
    real(kind=rp) :: nrm

    nrm = sqrt(this%proj_dot(a, a) / this%coef%volume)
  end function solid_norm

  !> Inner product of two vector fields, each node counted once. On a
  !! device the work field is overwritten.
  function solid_proj_dot(this, a, b) result(res)
    class(solid_t), intent(inout) :: this
    type(field_t), intent(in) :: a(3), b(3)
    real(kind=rp) :: res
    integer :: n

    n = this%dm%size()
    if (NEKO_BCKND_DEVICE .eq. 1) then
       ! One reduction: the pointwise product of the three components in
       ! the work field, then its sum with the multiplicity
       call device_vdot3(this%work%x_d, a(1)%x_d, a(2)%x_d, a(3)%x_d, &
            b(1)%x_d, b(2)%x_d, b(3)%x_d, n)
       res = device_glsc2(this%work%x_d, this%coef%mult_d, n)
    else
       ! Local sums of the three components, then one global sum
       res = vlsc3(a(1)%x, b(1)%x, this%coef%mult, n) + &
            vlsc3(a(2)%x, b(2)%x, this%coef%mult, n) + &
            vlsc3(a(3)%x, b(3)%x, this%coef%mult, n)
       call MPI_Allreduce(MPI_IN_PLACE, res, 1, MPI_REAL_PRECISION, &
            MPI_SUM, NEKO_COMM)
    end if
  end function solid_proj_dot

  !> Make basis vector i orthonormal to the vectors before it in the tangent
  !! inner product, given B(i) = K_T X(i). A vector that is linearly
  !! dependent on the earlier ones is removed.
  subroutine solid_proj_orthonormalize(this, i)
    class(solid_t), intent(inout) :: this
    integer, intent(in) :: i
    real(kind=rp), parameter :: dep_tol = 1.0e-10_rp
    real(kind=rp) :: alpha, s, s0
    integer :: j, c, n

    n = this%dm%size()
    associate (px => this%proj_x, pb => this%proj_b)
      s0 = this%proj_dot(px(:, i), pb(:, i))
      do j = 1, i - 1
         alpha = this%proj_dot(px(:, i), pb(:, j))
         do c = 1, 3
            call field_add2s2(px(c, i), px(c, j), -alpha, n)
            call field_add2s2(pb(c, i), pb(c, j), -alpha, n)
         end do
      end do
      s = this%proj_dot(px(:, i), pb(:, i))
      if (s .gt. dep_tol * s0) then
         do c = 1, 3
            if (NEKO_BCKND_DEVICE .eq. 1) then
               call device_cmult(px(c, i)%x_d, 1.0_rp / sqrt(s), n)
               call device_cmult(pb(c, i)%x_d, 1.0_rp / sqrt(s), n)
            else
               px(c, i)%x = px(c, i)%x / sqrt(s)
               pb(c, i)%x = pb(c, i)%x / sqrt(s)
            end if
         end do
      else
         ! Dependent: move the last vector into its place
         if (i .ne. this%proj_m) then
            do c = 1, 3
               call field_copy(px(c, i), px(c, this%proj_m), n)
               call field_copy(pb(c, i), pb(c, this%proj_m), n)
            end do
         end if
         this%proj_m = this%proj_m - 1
      end if
    end associate
  end subroutine solid_proj_orthonormalize

  !> Recompute B = K_T X with the current tangent and make the basis
  !! orthonormal for it again. The tangent changes with the deformation and
  !! with the time step, so this is done before every linear solve.
  subroutine solid_proj_refresh(this)
    class(solid_t), intent(inout) :: this
    integer :: i, c, n, m_old

    n = this%dm%size()
    do i = 1, this%proj_m
       call this%tangent%compute_vector(this%proj_b(1, i)%x, &
            this%proj_b(2, i)%x, this%proj_b(3, i)%x, &
            this%proj_x(1, i)%x, this%proj_x(2, i)%x, &
            this%proj_x(3, i)%x, this%coef, this%msh, this%Xh)
       do c = 1, 3
          call this%gs%op(this%proj_b(c, i), GS_OP_ADD)
       end do
       call this%bc_projector%apply(this%proj_b(1, i)%x, &
            this%proj_b(2, i)%x, this%proj_b(3, i)%x, n)
    end do
    i = 1
    do while (i .le. this%proj_m)
       m_old = this%proj_m
       call this%proj_orthonormalize(i)
       ! A removed vector was replaced by the last one: redo this index
       if (this%proj_m .eq. m_old) i = i + 1
    end do
  end subroutine solid_proj_refresh

  !> Split the right-hand side: xbar is the part of the solution in the
  !! projection space, and K_T xbar is removed from the residual r.
  subroutine solid_proj_on(this)
    class(solid_t), intent(inout) :: this
    real(kind=rp) :: alpha
    integer :: i, c, n

    n = this%dm%size()
    do c = 1, 3
       call field_rzero(this%proj_xbar(c), n)
    end do
    do i = 1, this%proj_m
       alpha = this%proj_dot(this%proj_x(:, i), this%r)
       do c = 1, 3
          call field_add2s2(this%proj_xbar(c), this%proj_x(c, i), alpha, n)
          call field_add2s2(this%r(c), this%proj_b(c, i), -alpha, n)
       end do
    end do
  end subroutine solid_proj_on

  !> Add the solved increment dd to the projection space. A full
  !! space is emptied first.
  subroutine solid_proj_add(this)
    class(solid_t), intent(inout) :: this
    integer :: m, c, n

    n = this%dm%size()
    if (this%proj_m .eq. this%proj_size) this%proj_m = 0
    this%proj_m = this%proj_m + 1
    m = this%proj_m
    do c = 1, 3
       call field_copy(this%proj_x(c, m), this%dd(c), n)
    end do
    call this%tangent%compute_vector(this%proj_b(1, m)%x, &
         this%proj_b(2, m)%x, this%proj_b(3, m)%x, &
         this%proj_x(1, m)%x, this%proj_x(2, m)%x, &
         this%proj_x(3, m)%x, this%coef, this%msh, this%Xh)
    do c = 1, 3
       call this%gs%op(this%proj_b(c, m), GS_OP_ADD)
    end do
    call this%bc_projector%apply(this%proj_b(1, m)%x, &
         this%proj_b(2, m)%x, this%proj_b(3, m)%x, n)
    call this%proj_orthonormalize(m)
  end subroutine solid_proj_add

  !> Assembled residual of the trial state,
  !! R = c_m rho B a + F_int(d) + F_visc(d, v)
  !! - load_factor * (F_dead + F_interface),
  !! with zeros at the fixed nodes, in r. The viscous force is part of a
  !! dynamic residual only. Updates the displacement gradient
  !! H. The loads are taken from fext.
  !! @param dynamic Include the inertia term.
  !! @param load_factor Scaling of the external loads.
  subroutine solid_residual(this, dynamic, load_factor)
    class(solid_t), intent(inout) :: this
    logical, intent(in) :: dynamic
    real(kind=rp), intent(in) :: load_factor
    integer :: n, c

    n = this%dm%size()
    call this%internal_force()
    if (dynamic .and. this%mat%visc .gt. 0.0_rp) then
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_solid_viscous_force(this%r(1)%x_d, this%r(2)%x_d, &
               this%r(3)%x_d, this%vx%x_d, this%vy%x_d, this%vz%x_d, &
               this%H_d, this%mat, this%coef)
       else
          call solid_viscous_force(this%r(1)%x, this%r(2)%x, this%r(3)%x, &
               this%vx%x, this%vy%x, this%vz%x, this%H, this%mat, this%coef)
       end if
    end if

    if (dynamic .and. this%time_scheme .eq. SOLID_GENALPHA) then
       ! Generalized-alpha, divided by 1 - alpha_f:
       ! M ((2 - rho_inf) a^{n+1} + (2 rho_inf - 1) a^n)
       ! + (P - f)^{n+1} + rho_inf (P - f)^n = 0
       do c = 1, 3
          call field_copy(this%s(c), this%r(c), n)
          call field_add2s2(this%s(c), this%fext(c), -load_factor, n)
          call field_add2s2(this%r(c), this%s_n(c), this%rho_inf, n)
       end do
       call field_add3s2(this%work, this%acx, this%acx_n, &
            2.0_rp - this%rho_inf, 2.0_rp * this%rho_inf - 1.0_rp, n)
       call field_addcol3(this%r(1), this%rhoB, this%work, n)
       call field_add3s2(this%work, this%acy, this%acy_n, &
            2.0_rp - this%rho_inf, 2.0_rp * this%rho_inf - 1.0_rp, n)
       call field_addcol3(this%r(2), this%rhoB, this%work, n)
       call field_add3s2(this%work, this%acz, this%acz_n, &
            2.0_rp - this%rho_inf, 2.0_rp * this%rho_inf - 1.0_rp, n)
       call field_addcol3(this%r(3), this%rhoB, this%work, n)
    else if (dynamic) then
       call field_addcol3(this%r(1), this%rhoB, this%acx, n)
       call field_addcol3(this%r(2), this%rhoB, this%acy, n)
       call field_addcol3(this%r(3), this%rhoB, this%acz, n)
    end if

    do c = 1, 3
       call field_add2s2(this%r(c), this%fext(c), -load_factor, n)
    end do

    if (dynamic .and. this%robin) then
       call field_addcol3(this%r(1), this%rob_diag, this%vx, n)
       call field_addcol3(this%r(2), this%rob_diag, this%vy, n)
       call field_addcol3(this%r(3), this%rob_diag, this%vz, n)
       do c = 1, 3
          call field_sub2(this%r(c), this%rob_f(c), n)
       end do
    end if

    call this%gs%op(this%r(1)%x, this%r(2)%x, this%r(3)%x, n, GS_OP_ADD)
    call this%bc_projector%apply(this%r(1)%x, this%r(2)%x, this%r(3)%x, n)

    ! Volume constraint of an incompressible material, tested with the
    ! pressure space: minus the integral of (J - 1) q
    if (this%mat%incompressible) then
       call this%mix%from_nodes(this%mix%rc, this%mix%cq%x)
    end if
  end subroutine solid_residual

  !> Element-local internal force of the trial displacement in r, and its
  !! displacement gradient in H.
  subroutine solid_internal_force_bcknd(this)
    class(solid_t), intent(inout) :: this

    if (this%mat%incompressible) then
       call this%mix%to_nodes(this%mix%pq%x, this%mix%p)
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_solid_internal_force_mixed(this%r(1)%x_d, &
               this%r(2)%x_d, this%r(3)%x_d, this%mix%cq%x_d, this%H_d, &
               this%dx%x_d, this%dy%x_d, this%dz%x_d, this%mix%pq%x_d, &
               this%mat, this%coef)
       else
          call solid_internal_force_mixed(this%r(1)%x, this%r(2)%x, &
               this%r(3)%x, this%mix%cq%x, this%H, this%dx%x, this%dy%x, &
               this%dz%x, this%mix%pq%x, this%mat, this%coef)
       end if
    else if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_solid_internal_force(this%r(1)%x_d, this%r(2)%x_d, &
            this%r(3)%x_d, this%H_d, this%dx%x_d, this%dy%x_d, this%dz%x_d, &
            this%mat, this%coef)
    else
       call solid_internal_force(this%r(1)%x, this%r(2)%x, this%r(3)%x, &
            this%H, this%dx%x, this%dy%x, this%dz%x, this%mat, this%coef)
    end if
  end subroutine solid_internal_force_bcknd

  !> Time derivative at the new level,
  !! dy = (b_0 y + b_1 y_n + b_2 y_nm) / dt.
  subroutine solid_bdf_derivative(this, dy, y, y_n, y_nm, b, dt)
    class(solid_t), intent(in) :: this
    type(field_t), intent(inout) :: dy
    type(field_t), intent(inout) :: y, y_n, y_nm
    real(kind=rp), intent(in) :: b(0:2), dt
    integer :: n

    n = this%dm%size()
    call field_cmult2(dy, y, b(0), n)
    call field_add2s2(dy, y_n, b(1), n)
    call field_add2s2(dy, y_nm, b(2), n)
    call field_cmult(dy, 1.0_rp / dt, n)
  end subroutine solid_bdf_derivative

  !> Build the preconditioner for a given mass coefficient and the
  !! viscous coefficient of the tangent. It is built again whenever the
  !! mass coefficient changes, that is when the time step changes, and the
  !! viscous coefficient changes only with it.
  !! @param c0 Coefficient of the mass term of the tangent.
  subroutine solid_pc_build(this, c0)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: c0
    integer :: c

    this%pc_mass_coef = c0
    if (this%pc_coupled) then
       call this%pmg%set_mass(c0, this%tangent%visc_coef)
       return
    end if

    call cfill(this%coef%h1, this%mat%lambda + 2.0_rp * this%mat%mu + &
         2.0_rp * this%tangent%visc_coef, this%dm%size())
    call cfill(this%coef%h2, c0 * this%mat%rho, this%dm%size())
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(this%coef%h1, this%coef%h1_d, this%dm%size(), &
            HOST_TO_DEVICE, .false.)
       call device_memcpy(this%coef%h2, this%coef%h2_d, this%dm%size(), &
            HOST_TO_DEVICE, .true.)
    end if
    do c = 1, 3
       call precon_factory(this%pc(c)%pc, this%pc_type, this%coef, &
            this%bclst(c), this%pc_params)
    end do
  end subroutine solid_pc_build

  !> Preconditioned conjugate gradient solve of K_T delta = r for the Newton
  !! increment dd, with the right-hand side in r and a zero initial guess. Stops when the residual norm is below
  !! ksp_abs_tol.
  !! @param iter Number of iterations taken.
  subroutine solid_pcg(this, iter)
    class(solid_t), intent(inout), target :: this
    integer, intent(out) :: iter
    real(kind=rp) :: rtz, rtz_old, pap, alpha, beta, rnorm
    integer :: n, c
    character(len=LOG_SIZE) :: log_buf

    n = this%dm%size()
    associate (r => this%cg_r, z => this%cg_z, p => this%cg_p, &
         w => this%cg_w)
      do c = 1, 3
         call field_copy(r(c), this%r(c), n)
         call field_rzero(p(c), n)
      end do
      rtz = 1.0_rp
      do iter = 1, this%ksp_max_iter
         if (this%pc_coupled) then
            call this%pmg%solve(z, r)
         else
            do c = 1, 3
               call this%pc(c)%pc%solve(z(c)%x, r(c)%x, n)
            end do
         end if
         rtz_old = rtz
         rtz = this%proj_dot(r, z)
         beta = rtz / rtz_old
         if (iter .eq. 1) beta = 0.0_rp
         do c = 1, 3
            call field_add2s1(p(c), z(c), beta, n)
         end do

         call this%tangent%compute_vector(w(1)%x, w(2)%x, w(3)%x, &
              p(1)%x, p(2)%x, p(3)%x, this%coef, this%msh, this%Xh)
         call this%gs%op(w(1)%x, w(2)%x, w(3)%x, n, GS_OP_ADD)
         call this%bc_projector%apply(w(1)%x, w(2)%x, w(3)%x, n)

         pap = this%proj_dot(p, w)
         if (.not. (rtz .gt. 0.0_rp .and. pap .gt. 0.0_rp)) then
            write(log_buf, '(A,ES12.5,A,ES12.5)') &
                 'solid: conjugate gradient breakdown, r.z = ', rtz, &
                 ', p.Kp = ', pap
            call neko_error(trim(log_buf))
         end if
         alpha = rtz / pap
         do c = 1, 3
            call field_add2s2(this%dd(c), p(c), alpha, n)
            call field_add2s2(r(c), w(c), -alpha, n)
         end do

         rnorm = this%norm(r)
         if (rnorm .le. this%ksp_abs_tol) return
      end do
    end associate

    write(log_buf, '(A,I0,A,ES12.5)') &
         'solid: linear solve not converged after ', this%ksp_max_iter, &
         ' iterations, residual ', rnorm
    call neko_error(trim(log_buf))
  end subroutine solid_pcg

  !> Tangent of an incompressible material applied to an increment of the
  !! displacement and of the pressure, assembled and with the fixed nodes
  !! of the displacement set to zero. The linearisation state is the one
  !! of the last residual.
  !! @param y The result.
  !! @param x The increment.
  subroutine solid_mixed_apply(this, y, x)
    class(solid_t), intent(inout) :: this
    type(solid_mixed_vec_t), intent(inout) :: y
    type(solid_mixed_vec_t), intent(inout) :: x
    integer :: n, i

    n = this%dm%size()
    call this%mix%to_nodes(this%mix%qq%x, x%p)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_solid_tangent_apply_mixed(y%u(1)%x_d, y%u(2)%x_d, &
            y%u(3)%x_d, this%mix%cq%x_d, x%u(1)%x_d, x%u(2)%x_d, &
            x%u(3)%x_d, this%mix%qq%x_d, this%H_d, this%mix%pq%x_d, &
            this%mat, this%coef, this%tangent%visc_coef, &
            this%tangent%mass_coef * this%mat%rho)
    else
       call solid_tangent_apply_mixed(y%u(1)%x, y%u(2)%x, y%u(3)%x, &
            this%mix%cq%x, x%u(1)%x, x%u(2)%x, x%u(3)%x, this%mix%qq%x, &
            this%H, this%mix%pq%x, this%mat, this%coef, &
            this%tangent%visc_coef)
       ! Mass term, which the device kernel adds itself
       do i = 1, 3
          call field_addcol3s2(y%u(i), this%rhoB, x%u(i), &
               this%tangent%mass_coef, n)
       end do
    end if

    ! Robin term, whose diagonal tangent%bdry points to
    if (associated(this%tangent%bdry)) then
       do i = 1, 3
          call field_addcol3s2(y%u(i), this%rob_diag, x%u(i), &
               this%tangent%bdry_coef, n)
       end do
    end if

    call this%gs%op(y%u(1)%x, y%u(2)%x, y%u(3)%x, n, GS_OP_ADD)
    call this%bc_projector%apply(y%u(1)%x, y%u(2)%x, y%u(3)%x, n)
    call this%mix%from_nodes(y%p, this%mix%cq%x)
  end subroutine solid_mixed_apply

  !> Boundary block of the pressure preconditioner: the inverse of the
  !! lumped Schur complement \f$ B \hat K^{-1} B^T \f$ at the pressure
  !! nodes of the traction boundaries, with the preconditioner of the
  !! displacement block for \f$ \hat K^{-1} \f$ and the row sums over the
  !! boundary nodes, at the current linearisation state.
  subroutine solid_mixed_boundary_block(this)
    class(solid_t), intent(inout), target :: this
    integer :: c, n, np

    n = this%dm%size()
    np = this%mix%dm%size()
    associate (x => this%mr_v(1), y => this%mr_z(1), mix => this%mix)
      do c = 1, 3
         call field_rzero(x%u(c), n)
      end do
      call field_copy(x%p, mix%msk, np)
      call this%mixed_apply(y, x)
      do c = 1, 3
         call this%pc(c)%pc%solve(x%u(c)%x, y%u(c)%x, n)
      end do
      call field_rzero(x%p, np)
      call this%mixed_apply(y, x)

      ! The row sums at the boundary nodes and one elsewhere, so that the
      ! inverse exists at every node
      call field_col3(mix%work, y%p, mix%msk, np)
      call field_add2(mix%work, mix%omsk, np)
      call field_invcol3(mix%sbi, mix%msk, mix%work, np)
      if (field_glmin(mix%work, np) .le. 0.0_rp) then
         call neko_error('solid: the lumped pressure Schur complement ' // &
              'on the traction boundaries is not positive')
      end if
    end associate
  end subroutine solid_mixed_boundary_block

  !> Block diagonal preconditioner of the tangent of an incompressible
  !! material: the scalar preconditioners on the displacement components
  !! and the pressure preconditioner of the pressure space.
  subroutine solid_mixed_precon(this, z, r)
    class(solid_t), intent(inout) :: this
    type(solid_mixed_vec_t), intent(inout) :: z
    type(solid_mixed_vec_t), intent(inout) :: r
    integer :: c

    do c = 1, 3
       call this%pc(c)%pc%solve(z%u(c)%x, r%u(c)%x, this%dm%size())
    end do
    call this%mix%precon(z%p, r%p)
  end subroutine solid_mixed_precon

  !> Preconditioned MINRES solve (Paige and Saunders, 1975) of the
  !! symmetric indefinite system of an incompressible material for the
  !! Newton increments dd and mix%dp, with the right-hand side in r and
  !! mix%rc and a zero initial guess. Stops when the residual in the norm
  !! of the preconditioner has dropped by rel_tol.
  !! @param rel_tol Relative tolerance.
  !! @param iter Number of iterations taken.
  subroutine solid_minres(this, rel_tol, iter)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: rel_tol
    integer, intent(out) :: iter
    real(kind=rp) :: gam, gam_old, gam_new, eta, eta0, delta
    real(kind=rp) :: s_old, s_cur, s_new, c_old, c_cur, c_new
    real(kind=rp) :: a0, a1, a2, a3, scl
    integer :: n, np, c, ic, io
    character(len=LOG_SIZE) :: log_buf

    n = this%dm%size()
    np = this%mix%dm%size()
    associate (v => this%mr_v, z => this%mr_z, w => this%mr_w, &
         mix => this%mix)
      ! Index of the current vector of each pair, and of the other one,
      ! which holds the previous vector and takes the next one
      ic = 1
      io = 2
      do c = 1, 3
         call field_rzero(this%dd(c), n)
         call field_copy(v(ic)%u(c), this%r(c), n)
         call field_rzero(v(io)%u(c), n)
         call field_rzero(w(ic)%u(c), n)
         call field_rzero(w(io)%u(c), n)
      end do
      call field_rzero(mix%dp, np)
      call field_copy(v(ic)%p, mix%rc, np)
      call field_rzero(v(io)%p, np)
      call field_rzero(w(ic)%p, np)
      call field_rzero(w(io)%p, np)

      call this%mixed_precon(z(ic), v(ic))
      gam = mix%dot(z(ic), v(ic))
      iter = 0
      if (gam .eq. 0.0_rp) return
      if (gam .lt. 0.0_rp) call neko_error('solid: minres, the ' // &
           'preconditioner is not positive definite')
      gam = sqrt(gam)
      eta = gam
      eta0 = gam
      gam_old = 1.0_rp
      s_old = 0.0_rp
      s_cur = 0.0_rp
      c_old = 1.0_rp
      c_cur = 1.0_rp

      call mix%scale(z(ic), 1.0_rp / gam)
      do iter = 1, this%ksp_max_iter
         ! Lanczos step, with the scaled vector z(ic)
         call this%mixed_apply(z(io), z(ic))
         delta = mix%dot(z(io), z(ic))
         call mix%lanczos(v(io), z(io), v(ic), -gam / gam_old, -delta / gam)
         call this%mixed_precon(z(io), v(io))
         gam_new = mix%dot(z(io), v(io))
         if (gam_new .lt. 0.0_rp) call neko_error('solid: minres, the ' // &
              'preconditioner is not positive definite')
         gam_new = sqrt(gam_new)

         ! Givens rotations of the tridiagonal matrix
         a0 = c_cur * delta - c_old * s_cur * gam
         a1 = sqrt(a0**2 + gam_new**2)
         a2 = s_cur * delta + c_old * c_cur * gam
         a3 = s_old * gam
         c_new = a0 / a1
         s_new = gam_new / a1

         ! Search direction, update of the solution and scaling of the next
         ! Lanczos vector. With gam_new zero the solve has converged, eta
         ! becomes zero below, and the next vector is not used.
         scl = 0.0_rp
         if (gam_new .gt. 0.0_rp) scl = 1.0_rp / gam_new
         call mix%update(this%dd, mix%dp, w(io), w(ic), z(ic), z(io), &
              a1, a2, a3, c_new * eta, scl)
         eta = -s_new * eta

         c = ic
         ic = io
         io = c
         gam_old = gam
         gam = gam_new
         c_old = c_cur
         c_cur = c_new
         s_old = s_cur
         s_cur = s_new
         if (abs(eta) .le. rel_tol * eta0) return
      end do
    end associate

    write(log_buf, '(A,I0,A,ES10.3)') &
         'solid: minres not converged, iterations ', this%ksp_max_iter, &
         ', residual drop ', abs(eta) / eta0
    call neko_error(trim(log_buf))
  end subroutine solid_minres

  !> Newton iteration on the trial displacement.
  !! @param dt Time step, unused for a static problem.
  !! @param dynamic Dynamics with the time scheme if true, statics otherwise.
  !! @param load_factor Scaling of the external loads.
  subroutine solid_newton(this, dt, dynamic, load_factor)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: dt
    logical, intent(in) :: dynamic
    real(kind=rp), intent(in) :: load_factor
    real(kind=rp) :: rnorm, fnorm, c0, cv, newton_tol, b(0:2), beta, gamma
    real(kind=rp) :: rnorm_old, eta, eta_old, safeguard, reduction
    real(kind=rp) :: step, step_new, lo, hi, g, g_lo, g_hi, g_tol
    integer :: it, n, c, cg_iter, ls
    logical :: converged
    character(len=LOG_SIZE) :: log_buf

    n = this%dm%size()

    ! Reference norm: the assembled external load
    do c = 1, 3
       call field_add3(this%fext(c), this%fdead(c), this%fif(c), n)
       call field_cmult2(this%r(c), this%fext(c), load_factor, n)
       call this%gs%op(this%r(c), GS_OP_ADD)
    end do
    call this%bc_projector%apply(this%r(1)%x, this%r(2)%x, this%r(3)%x, n)
    fnorm = this%norm(this%r)

    ! Acceleration and velocity change per displacement change
    c0 = 0.0_rp
    cv = 0.0_rp
    if (dynamic) then
       this%dt_trial = dt
       b = this%bdf_coeffs(dt)
       select case (this%time_scheme)
       case (SOLID_NEWMARK)
          c0 = 4.0_rp / dt**2
          cv = 2.0_rp / dt
       case (SOLID_BDF2)
          c0 = (b(0) / dt)**2
          cv = b(0) / dt
       case (SOLID_GENALPHA)
          ! Chung and Hulbert (1993), written with rho_infinity
          beta = 1.0_rp / (1.0_rp + this%rho_inf)**2
          gamma = (3.0_rp - this%rho_inf) / (2.0_rp * (1.0_rp + this%rho_inf))
          c0 = (2.0_rp - this%rho_inf) / (beta * dt**2)
          cv = gamma / (beta * dt)
          if (this%robin) call neko_error('solid: the Robin interface ' // &
               'term is not available with generalized_alpha')
       end select
    end if

    ! Tangent operator and its preconditioner
    this%tangent%mass_coef = c0
    ! Viscous term: the part of its derivative that comes from the velocity
    ! change, which is symmetric. The part from the change of the geometry
    ! in the viscous stress is left out, it is smaller by the strain
    ! increment of the time step.
    this%tangent%visc_coef = this%mat%visc * cv
    ! Robin term: dv/dd = 2 / dt for the Newmark scheme, b0 / dt for BDF2
    nullify(this%tangent%bdry)
    if (dynamic .and. this%robin) then
       this%tangent%bdry => this%rob_diag%x
       this%tangent%bdry_coef = 2.0_rp / dt
       if (this%time_scheme .eq. SOLID_BDF2) then
          this%tangent%bdry_coef = b(0) / dt
       end if
    end if
    if (c0 .ne. this%pc_mass_coef) call this%pc_build(c0)
    ! Pressure block of an incompressible material: the inverse of its
    ! Schur complement is close to 2 (mu + eta c_v) / B + c_m rho / L
    if (this%mat%incompressible) then
       this%mix%a_mass = 2.0_rp * (this%mat%mu + this%tangent%visc_coef)
       this%mix%a_lap = c0 * this%mat%rho
    end if

    this%last_ksp_iter = 0
    converged = .false.
    newton_tol = max(this%newton_abs_tol, this%newton_rel_tol * fnorm)
    this%last_tol = newton_tol
    call trial_residual()
    this%last_res_start = rnorm
    if (this%mat%incompressible) call this%mixed_boundary_block()
    do it = 0, this%newton_max_iter
       if (rnorm .le. newton_tol .and. &
            this%last_vol_res .le. this%vol_tol) then
          converged = .true.
          this%last_newton_iter = it
          this%last_res_final = rnorm
          exit
       end if
       if (it .eq. this%newton_max_iter) exit

       ! K_T delta = -R, solved to a tolerance relative to the residual, but
       ! not further than a tenth of what Newton itself has to reach
       do c = 1, 3
          if (this%line_search) call field_copy(this%ls_r(c), this%r(c), n)
          call field_cmult(this%r(c), -1.0_rp, n)
       end do
       if (this%mat%incompressible) then
          call field_cmult(this%mix%rc, -1.0_rp, this%mix%dm%size())
       end if
       eta = this%ksp_rel_tol
       if (this%forcing_ew .and. it .gt. 0) then
          ! Eisenstat and Walker (1996), choice 2 with its safeguard, never
          ! looser than the given relative tolerance
          eta = this%forcing_gamma * (rnorm / rnorm_old)**this%forcing_exponent
          safeguard = this%forcing_gamma * eta_old**this%forcing_exponent
          if (safeguard .gt. 0.1_rp) eta = max(eta, safeguard)
          eta = min(eta, this%ksp_rel_tol)
       end if
       eta_old = eta
       rnorm_old = rnorm
       this%ksp_abs_tol = max(eta * rnorm, 0.1_rp * newton_tol)
       if (this%mat%incompressible) then
          ! The same rule as a reduction factor, for the residual that is
          ! further from a tenth of its tolerance
          reduction = huge(0.0_rp)
          if (rnorm .gt. 0.0_rp) reduction = 0.1_rp * newton_tol / rnorm
          if (this%last_vol_res .gt. 0.0_rp) then
             reduction = min(reduction, &
                  0.1_rp * this%vol_tol / this%last_vol_res)
          end if
          eta = max(eta, reduction)
       end if
       ! Take the part of the increment that lies in the space of the
       ! previous increments, and solve only for the rest, if it is above
       ! the tolerance
       if (this%proj_size .gt. 0) then
          call this%proj_refresh()
          call this%proj_on()
          rnorm = this%norm(this%r)
       end if

       do c = 1, 3
          call field_rzero(this%dd(c), n)
       end do
       if (this%mat%incompressible) then
          ! Displacement and pressure increments together
          call this%minres(eta, cg_iter)
          this%last_ksp_iter = this%last_ksp_iter + cg_iter
          call field_add2(this%mix%p, this%mix%dp, this%mix%dm%size())
       else if (rnorm .gt. this%ksp_abs_tol) then
          ! The coupled preconditioner follows the linearisation state
          if (this%pc_coupled) then
             call this%pmg%update(this%dx, this%dy, this%dz, &
                  this%pmg_track)
             this%pmg_track = .false.
          end if
          call this%pcg(cg_iter)
          this%last_ksp_iter = this%last_ksp_iter + cg_iter
          if (this%proj_size .gt. 0) call this%proj_add()
       end if
       if (this%proj_size .gt. 0) then
          do c = 1, 3
             call field_add2(this%dd(c), this%proj_xbar(c), n)
          end do
       end if

       call field_add2(this%dx, this%dd(1), n)
       call field_add2(this%dy, this%dd(2), n)
       call field_add2(this%dz, this%dd(3), n)
       call trial_residual()

       if (this%line_search) then
          ! Step length at which the residual is orthogonal to the
          ! increment, g(step) = dd . R(d + step dd) = 0, which is the
          ! minimum of the energy along the increment. Bracketed secant
          ! iteration on g, starting from the full step and never beyond it.
          g_lo = this%proj_dot(this%ls_r, this%dd)
          if (g_lo .ge. 0.0_rp) then
             call neko_error('solid: line search, the Newton increment ' // &
                  'is not a descent direction')
          end if
          g_tol = this%line_search_tol * abs(g_lo)
          lo = 0.0_rp
          hi = 1.0_rp
          step = 1.0_rp
          do ls = 0, this%line_search_max_steps
             g = this%proj_dot(this%r, this%dd)
             if (abs(g) .le. g_tol .or. rnorm .le. newton_tol) exit
             if (g .lt. 0.0_rp) then
                if (step .eq. 1.0_rp) exit
                lo = step
                g_lo = g
             else
                hi = step
                g_hi = g
             end if
             if (ls .eq. this%line_search_max_steps) then
                write(log_buf, '(A,ES12.5,A,ES12.5)') &
                     'solid: line search failed, bracket ', lo, ' to ', hi
                call neko_error(trim(log_buf))
             end if
             step_new = lo - g_lo * (hi - lo) / (g_hi - g_lo)
             step_new = min(max(step_new, lo + 0.1_rp * (hi - lo)), &
                  hi - 0.1_rp * (hi - lo))
             call field_add2s2(this%dx, this%dd(1), step_new - step, n)
             call field_add2s2(this%dy, this%dd(2), step_new - step, n)
             call field_add2s2(this%dz, this%dd(3), step_new - step, n)
             step = step_new
             call trial_residual()
          end do
          if (step .lt. 1.0_rp) then
             write(log_buf, '(A,ES10.3)') 'solid: line search step ', step
             call neko_log%message(log_buf)
          end if
       end if
    end do

    if (.not. converged) then
       write(log_buf, '(A,ES12.5,A,ES12.5)') &
            'solid: Newton not converged, residual ', rnorm, &
            ' load norm ', fnorm
       if (this%mat%incompressible) then
          write(log_buf, '(A,ES10.3,A,ES10.3,A,ES10.3)') &
               'solid: Newton not converged, res. ', rnorm, &
               ' load ', fnorm, ' volume ', this%last_vol_res
       end if
       call neko_error(trim(log_buf))
    end if

    ! Velocity handed to the fluid
    if (dynamic .and. this%time_scheme .eq. SOLID_GENALPHA) then
       call this%bdf_derivative(this%vfx, this%dx, this%dx_n, this%dx_nm, &
            b, dt)
       call this%bdf_derivative(this%vfy, this%dy, this%dy_n, this%dy_nm, &
            b, dt)
       call this%bdf_derivative(this%vfz, this%dz, this%dz_n, this%dz_nm, &
            b, dt)
    else if (dynamic) then
       call field_copy(this%vfx, this%vx, n)
       call field_copy(this%vfy, this%vy, n)
       call field_copy(this%vfz, this%vz, n)
    end if

  contains

    !> Kinematics of the time scheme for the trial displacement, the
    !! residual in r and its norm in rnorm.
    subroutine trial_residual()

      if (dynamic .and. this%time_scheme .eq. SOLID_GENALPHA) then
         ! Newmark relations with the beta and gamma of generalized-alpha
         call genalpha_kinematics(this%acx, this%vx, this%dx, this%dx_n, &
              this%vx_n, this%acx_n)
         call genalpha_kinematics(this%acy, this%vy, this%dy, this%dy_n, &
              this%vy_n, this%acy_n)
         call genalpha_kinematics(this%acz, this%vz, this%dz, this%dz_n, &
              this%vz_n, this%acz_n)
      else if (dynamic .and. this%time_scheme .eq. SOLID_BDF2) then
         ! BDF2 for the velocity and for the acceleration
         call this%bdf_derivative(this%vx, this%dx, this%dx_n, this%dx_nm, &
              b, dt)
         call this%bdf_derivative(this%vy, this%dy, this%dy_n, this%dy_nm, &
              b, dt)
         call this%bdf_derivative(this%vz, this%dz, this%dz_n, this%dz_nm, &
              b, dt)
         call this%bdf_derivative(this%acx, this%vx, this%vx_n, this%vx_nm, &
              b, dt)
         call this%bdf_derivative(this%acy, this%vy, this%vy_n, this%vy_nm, &
              b, dt)
         call this%bdf_derivative(this%acz, this%vz, this%vz_n, this%vz_nm, &
              b, dt)
      else if (dynamic) then
         ! Newmark, beta = 1/4, gamma = 1/2
         call newmark_kinematics(this%acx, this%vx, this%dx, this%dx_n, &
              this%vx_n, this%acx_n)
         call newmark_kinematics(this%acy, this%vy, this%dy, this%dy_n, &
              this%vy_n, this%acy_n)
         call newmark_kinematics(this%acz, this%vz, this%dz, this%dz_n, &
              this%vz_n, this%acz_n)
      end if

      call this%residual(dynamic, load_factor)
      rnorm = this%norm(this%r)
      if (this%mat%incompressible) then
         this%last_vol_res = this%mix%volume_error(this%mix%rc)
      end if
    end subroutine trial_residual

    !> Newmark relations of one component, beta = 1/4 and gamma = 1/2:
    !! a = c0 (d - d_n) - 4 / dt v_n - a_n, v = v_n + dt / 2 (a_n + a).
    subroutine newmark_kinematics(a, v, d, d_n, v_n, a_n)
      type(field_t), intent(inout) :: a, v
      type(field_t), intent(inout) :: d, d_n, v_n, a_n

      call field_sub3(a, d, d_n, n)
      call field_cmult(a, c0, n)
      call field_add2s2(a, v_n, -4.0_rp / dt, n)
      call field_sub2(a, a_n, n)
      call field_add3(v, a_n, a, n)
      call field_cmult(v, 0.5_rp * dt, n)
      call field_add2(v, v_n, n)
    end subroutine newmark_kinematics

    !> Newmark relations of one component with the beta and gamma of
    !! generalized-alpha:
    !! a = (d - d_n - dt v_n) / (beta dt^2) - (1 / (2 beta) - 1) a_n,
    !! v = v_n + dt ((1 - gamma) a_n + gamma a).
    subroutine genalpha_kinematics(a, v, d, d_n, v_n, a_n)
      type(field_t), intent(inout) :: a, v
      type(field_t), intent(inout) :: d, d_n, v_n, a_n

      call field_sub3(a, d, d_n, n)
      call field_add2s2(a, v_n, -dt, n)
      call field_cmult(a, 1.0_rp / (beta * dt**2), n)
      call field_add2s2(a, a_n, -(0.5_rp / beta - 1.0_rp), n)
      call field_add3s2(v, a_n, a, 1.0_rp - gamma, gamma, n)
      call field_cmult(v, dt, n)
      call field_add2(v, v_n, n)
    end subroutine genalpha_kinematics
  end subroutine solid_newton

  !> One time step of the semi-implicit scheme of an incompressible
  !! material, from the committed state to the trial state.
  !! @details The scheme of Kadapa (Acta Mech. 232, 2021) in its undamped
  !! member, the central difference scheme, written with the velocity at
  !! the half steps: the shear and viscous forces are explicit, and one
  !! symmetric positive definite pressure solve per substep puts the new
  !! displacement on the constraint J = 1, see si_substep.
  !!
  !! The time step is divided into the smallest number of equal substeps
  !! that are not longer than `semi_implicit.cfl` times the stability
  !! limit \f$ (-\lambda_C + \sqrt{\lambda_C^2 + 4 \lambda_K}) /
  !! \lambda_K \f$, with the largest eigenvalues of \f$ M^{-1} K \f$ and
  !! \f$ M^{-1} C_v \f$ of the committed state, see si_stability_estimate.
  !!
  !! The interface load is the same in all substeps. It is the load at
  !! the mean time of the substep forces, \f$ t_n + \tau \Delta t \f$ with
  !! \f$ \tau = (n_s - 1) / (2 n_s) \f$ for \f$ n_s \f$ substeps, on the
  !! straight line that fits the load of this solve and the loads of the
  !! two last committed steps in the least-squares sense: the load of this
  !! solve has the weight \f$ \theta = 1/3 + \tau / 2 \f$, and the two
  !! other weights make the rule exact for a load that is linear in time.
  !! With the added mass of a fluid on the interface, the rule needs
  !! \f$ \theta > (1 + 2 \tau) / 4 \f$ to be stable; this one is 1/12
  !! above for every number of substeps. The first two steps of a run use
  !! the load of the solve alone.
  !!
  !! Because the load changes once per time step, a mode of the solid that
  !! passes half a period in a time step is driven in resonance through the
  !! added mass of a fluid, with any number of substeps. `last_step_cfl`
  !! is the time step over half the shortest period,
  !! \f$ \Delta t \sqrt{\lambda_K} / \pi \f$, which the coupling scheme
  !! checks against `semi_implicit.step_cfl`.
  !! @param dt Time step.
  subroutine solid_semi_implicit_step(this, dt)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: dt
    real(kind=rp) :: dt_crit, dts, dt_old, tau, theta, w_n, w_nm, b(0:2)
    integer :: n, c, k, nsub

    if (this%robin) then
       call neko_error("solid: the Robin interface term is not " // &
            "available with time_scheme 'semi_implicit'")
    end if
    n = this%dm%size()
    this%dt_trial = dt

    ! Every solve of a time step starts from the committed state
    call field_copy(this%dx, this%dx_n, n)
    call field_copy(this%dy, this%dy_n, n)
    call field_copy(this%dz, this%dz_n, n)
    call field_copy(this%vx, this%vx_n, n)
    call field_copy(this%vy, this%vy_n, n)
    call field_copy(this%vz, this%vz_n, n)
    call field_copy(this%mix%p, this%si_p_n, this%mix%dm%size())

    ! Stability limit and boundary block of the pressure preconditioner,
    ! once per time step with the displacement gradient of the committed
    ! state
    if (this%si_estimate_pending) then
       call this%internal_force()
       call this%si_stability_estimate()
       call this%si_boundary_block()
       this%si_estimate_pending = .false.
    end if
    dt_crit = (-this%si_lc + sqrt(this%si_lc**2 + 4.0_rp * this%si_lk)) / &
         this%si_lk
    nsub = ceiling(dt / (this%si_cfl * dt_crit))
    dts = dt / real(nsub, kind=rp)

    do c = 1, 3
       call field_add3(this%fext(c), this%fdead(c), this%fif(c), n)
    end do
    theta = 1.0_rp
    if (this%n_commit .ge. 2) then
       tau = real(nsub - 1, kind=rp) / real(2 * nsub, kind=rp)
       theta = 1.0_rp / 3.0_rp + 0.5_rp * tau
       w_nm = (theta - tau) * dt / this%dt_prev
       w_n = 1.0_rp - theta - w_nm
       do c = 1, 3
          call field_add2s2(this%fext(c), this%fif(c), theta - 1.0_rp, n)
          call field_add2s2(this%fext(c), this%fif_n(c), w_n, n)
          call field_add2s2(this%fext(c), this%fif_nm(c), w_nm, n)
       end do
    end if

    this%last_newton_iter = 0
    this%last_ksp_iter = 0
    dt_old = this%si_dt_n
    do k = 1, nsub
       call this%si_substep(dts, dt_old)
       dt_old = dts
    end do
    this%si_dt = dts
    this%last_substeps = nsub
    this%last_cfl = dts / dt_crit
    this%last_step_cfl = sqrt(this%si_lk) * dt / pi
    this%last_load_weight = theta

    ! Velocity handed to the fluid
    b = this%bdf_coeffs(dt)
    call this%bdf_derivative(this%vfx, this%dx, this%dx_n, this%dx_nm, b, dt)
    call this%bdf_derivative(this%vfy, this%dy, this%dy_n, this%dy_nm, b, dt)
    call this%bdf_derivative(this%vfz, this%dz, this%dz_n, this%dz_nm, b, dt)
  end subroutine solid_semi_implicit_step

  !> One substep of the semi-implicit scheme on the trial state.
  !! @details With the displacement \f$ d_n \f$, the pressure p and the
  !! velocity \f$ v_{n-1/2} \f$ of the last half step:
  !! \f[ v_{n+1/2} = v_{n-1/2} + \frac{\Delta t_{old} + \Delta t}{2} M^{-1}
  !! \left( f_{ext} - f_{shear}(d_n) - f_{visc}(d_n, v_{n-1/2})
  !! + B(d_n)^T p \right), \quad d^* = d_n + \Delta t \, v_{n+1/2} \f]
  !! and then the pressure correction
  !! \f[ B M^{-1} B^T \delta p = -\frac{C(d^*)}{\Delta t (\Delta t_{old}
  !! + \Delta t) / 2} \f]
  !! with the weak volume change C and its derivative B at the displacement
  !! it corrects; p, v and d take \f$ \delta p \f$ and the force
  !! \f$ B^T \delta p \f$. The correction is repeated until the root mean
  !! square volume change is below `newton.volume_tolerance`, and each
  !! pressure solve runs to a tenth of it.
  !! The viscous force uses the velocity of the last half step: with a
  !! velocity extrapolated to the full step the scheme is not stable.
  !! @param dt Size of the substep.
  !! @param dt_old Size of the substep before it, zero in the first step.
  subroutine solid_si_substep(this, dt, dt_old)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: dt, dt_old
    real(kind=rp) :: hv, verr
    integer :: n, np, c, it, iter
    logical :: converged
    character(len=LOG_SIZE) :: log_buf

    n = this%dm%size()
    np = this%mix%dm%size()
    hv = 0.5_rp * (dt_old + dt)

    ! Internal force with the pressure, viscous force, load
    call this%internal_force()
    if (this%mat%visc .gt. 0.0_rp) then
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_solid_viscous_force(this%r(1)%x_d, this%r(2)%x_d, &
               this%r(3)%x_d, this%vx%x_d, this%vy%x_d, this%vz%x_d, &
               this%H_d, this%mat, this%coef)
       else
          call solid_viscous_force(this%r(1)%x, this%r(2)%x, this%r(3)%x, &
               this%vx%x, this%vy%x, this%vz%x, this%H, this%mat, this%coef)
       end if
    end if
    do c = 1, 3
       call field_cmult(this%r(c), -1.0_rp, n)
       call field_add2(this%r(c), this%fext(c), n)
    end do
    call this%gs%op(this%r(1)%x, this%r(2)%x, this%r(3)%x, n, GS_OP_ADD)
    call this%bc_projector%apply(this%r(1)%x, this%r(2)%x, this%r(3)%x, n)

    call field_addcol3s2(this%vx, this%r(1), this%si_minv, hv, n)
    call field_addcol3s2(this%vy, this%r(2), this%si_minv, hv, n)
    call field_addcol3s2(this%vz, this%r(3), this%si_minv, hv, n)
    call field_add2s2(this%dx, this%vx, dt, n)
    call field_add2s2(this%dy, this%vy, dt, n)
    call field_add2s2(this%dz, this%vz, dt, n)

    ! Pressure correction
    converged = .false.
    do it = 0, this%newton_max_iter
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_solid_volume_change(this%mix%cq%x_d, this%H_d, &
               this%dx%x_d, this%dy%x_d, this%dz%x_d, this%coef)
       else
          call solid_volume_change(this%mix%cq%x, this%H, this%dx%x, &
               this%dy%x, this%dz%x, this%coef)
       end if
       call this%mix%from_nodes(this%mix%rc, this%mix%cq%x)
       verr = this%mix%volume_error(this%mix%rc)
       if (verr .le. this%vol_tol) then
          converged = .true.
          exit
       end if
       if (it .eq. this%newton_max_iter) exit

       call field_cmult(this%mix%rc, -1.0_rp / (dt * hv), np)
       call this%si_pressure_cg(0.1_rp * this%vol_tol / (dt * hv), iter)
       this%last_ksp_iter = this%last_ksp_iter + iter
       call field_add2(this%mix%p, this%mix%dp, np)

       call this%mix%to_nodes(this%mix%qq%x, this%mix%dp)
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_solid_pressure_force(this%dd(1)%x_d, this%dd(2)%x_d, &
               this%dd(3)%x_d, this%mix%qq%x_d, this%H_d, this%coef)
       else
          call solid_pressure_force(this%dd(1)%x, this%dd(2)%x, &
               this%dd(3)%x, this%mix%qq%x, this%H, this%coef)
       end if
       call this%gs%op(this%dd(1)%x, this%dd(2)%x, this%dd(3)%x, n, &
            GS_OP_ADD)
       call this%bc_projector%apply(this%dd(1)%x, this%dd(2)%x, &
            this%dd(3)%x, n)
       call field_addcol3s2(this%vx, this%dd(1), this%si_minv, hv, n)
       call field_addcol3s2(this%vy, this%dd(2), this%si_minv, hv, n)
       call field_addcol3s2(this%vz, this%dd(3), this%si_minv, hv, n)
       call field_addcol3s2(this%dx, this%dd(1), this%si_minv, dt * hv, n)
       call field_addcol3s2(this%dy, this%dd(2), this%si_minv, dt * hv, n)
       call field_addcol3s2(this%dz, this%dd(3), this%si_minv, dt * hv, n)
    end do
    if (.not. converged) then
       write(log_buf, '(A,ES10.3)') 'solid: semi-implicit volume ' // &
            'correction not converged, volume ', verr
       call neko_error(trim(log_buf))
    end if
    this%last_newton_iter = this%last_newton_iter + it
    this%last_vol_res = verr
  end subroutine solid_si_substep

  !> Largest eigenvalues of \f$ M^{-1} K \f$ and \f$ M^{-1} C_v \f$ for
  !! the stability limit of the semi-implicit scheme: K is the tangent of
  !! the internal force at fixed pressure and \f$ C_v \f$ the viscous
  !! operator, both at the state of the stored displacement gradient and
  !! pressure (internal_force must have been called).
  !! @details Power iterations that continue from the vectors of the last
  !! call, so the estimate follows the deformation with a few iterations
  !! per time step. The first call of a run starts from a vector without
  !! structure and iterates until the eigenvalue has settled.
  subroutine solid_si_stability_estimate(this)
    class(solid_t), intent(inout), target :: this
    real(kind=rp) :: xmx
    integer :: n, c

    n = this%dm%size()
    if (this%si_estimate_first) then
       ! Start vector: a hash of the coordinates, the same on any number
       ! of ranks, made continuous and scaled to a unit mass norm.
       ! Device port: set on the host once per run, then copied.
       associate (x => this%dm%x%x, y => this%dm%y%x, z => this%dm%z%x, &
            w => this%cg_w)
         this%si_xk(1)%x = this%coef%mult * sin(1.0e4_rp * &
              sin(12.9898_rp * x + 78.233_rp * y + 37.719_rp * z))
         this%si_xk(2)%x = this%coef%mult * sin(1.0e4_rp * &
              sin(39.3468_rp * x + 11.135_rp * y + 83.155_rp * z))
         this%si_xk(3)%x = this%coef%mult * sin(1.0e4_rp * &
              sin(73.156_rp * x + 52.235_rp * y + 9.151_rp * z))
         do c = 1, 3
            call this%si_xk(c)%copy_from(HOST_TO_DEVICE, c .eq. 3)
         end do
         call this%gs%op(this%si_xk(1)%x, this%si_xk(2)%x, &
              this%si_xk(3)%x, n, GS_OP_ADD)
         call this%bc_projector%apply(this%si_xk(1)%x, this%si_xk(2)%x, &
              this%si_xk(3)%x, n)
         do c = 1, 3
            call field_invcol3(w(c), this%si_xk(c), this%si_minv, n)
         end do
         xmx = this%proj_dot(this%si_xk, w)
         do c = 1, 3
            call field_cmult(this%si_xk(c), 1.0_rp / sqrt(xmx), n)
            call field_copy(this%si_xc(c), this%si_xk(c), n)
         end do
       end associate
    end if

    call this%si_power_iteration(this%si_lk, this%si_xk, .false.)
    this%si_lc = 0.0_rp
    if (this%mat%visc .gt. 0.0_rp) then
       call this%si_power_iteration(this%si_lc, this%si_xc, .true.)
    end if
    this%si_estimate_first = .false.
  end subroutine solid_si_stability_estimate

  !> Power iterations for the largest eigenvalue of \f$ M^{-1} K \f$ or
  !! \f$ M^{-1} C_v \f$: `semi_implicit.stability_iterations` of them, or
  !! in the first estimate of a run as many as it takes for the eigenvalue
  !! to change by less than one percent in an iteration.
  !! @param lambda The eigenvalue, the Rayleigh quotient of the vector
  !! before the last iteration.
  !! @param x The vector, of unit mass norm, updated.
  !! @param viscous Take the viscous operator instead of the tangent.
  subroutine solid_si_power_iteration(this, lambda, x, viscous)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(out) :: lambda
    type(field_t), intent(inout) :: x(3)
    logical, intent(in) :: viscous
    real(kind=rp), parameter :: first_tol = 1.0e-2_rp
    real(kind=rp) :: lambda_old, ymy
    integer :: n, c, k, max_iter
    logical :: settled

    n = this%dm%size()
    max_iter = this%si_pow_iter
    if (this%si_estimate_first) max_iter = this%ksp_max_iter
    settled = .not. this%si_estimate_first
    lambda = 0.0_rp
    call field_rzero(this%mix%qq, n)
    associate (y => this%cg_w)
      do k = 1, max_iter
         lambda_old = lambda
         if (viscous) then
            do c = 1, 3
               call field_rzero(y(c), n)
            end do
            if (NEKO_BCKND_DEVICE .eq. 1) then
               call device_solid_viscous_force(y(1)%x_d, y(2)%x_d, &
                    y(3)%x_d, x(1)%x_d, x(2)%x_d, x(3)%x_d, this%H_d, &
                    this%mat, this%coef)
            else
               call solid_viscous_force(y(1)%x, y(2)%x, y(3)%x, x(1)%x, &
                    x(2)%x, x(3)%x, this%H, this%mat, this%coef)
            end if
         else if (NEKO_BCKND_DEVICE .eq. 1) then
            call device_solid_tangent_apply_mixed(y(1)%x_d, y(2)%x_d, &
                 y(3)%x_d, this%mix%cq%x_d, x(1)%x_d, x(2)%x_d, x(3)%x_d, &
                 this%mix%qq%x_d, this%H_d, this%mix%pq%x_d, this%mat, &
                 this%coef, 0.0_rp, 0.0_rp)
         else
            call solid_tangent_apply_mixed(y(1)%x, y(2)%x, y(3)%x, &
                 this%mix%cq%x, x(1)%x, x(2)%x, x(3)%x, this%mix%qq%x, &
                 this%H, this%mix%pq%x, this%mat, this%coef, 0.0_rp)
         end if
         call this%gs%op(y(1)%x, y(2)%x, y(3)%x, n, GS_OP_ADD)
         call this%bc_projector%apply(y(1)%x, y(2)%x, y(3)%x, n)
         lambda = this%proj_dot(x, y)
         if (lambda .le. 0.0_rp) then
            call neko_error('solid: the stability estimate of the ' // &
                 'semi-implicit scheme is not positive')
         end if
         ! x = M^-1 y, scaled to a unit mass norm
         do c = 1, 3
            call field_col3(x(c), y(c), this%si_minv, n)
         end do
         ymy = this%proj_dot(x, y)
         do c = 1, 3
            call field_cmult(x(c), 1.0_rp / sqrt(ymy), n)
         end do
         if (this%si_estimate_first .and. &
              abs(lambda - lambda_old) .le. first_tol * lambda) then
            settled = .true.
            exit
         end if
      end do
    end associate
    if (.not. settled) then
       call neko_error('solid: the first stability estimate of the ' // &
            'semi-implicit scheme did not settle')
    end if
  end subroutine solid_si_power_iteration

  !> Preconditioner of the pressure solve of the semi-implicit scheme:
  !! \f$ (B M^{-1} B^T)^{-1} \f$ is close to \f$ \rho L^{-1} \f$ with the
  !! Laplacian L of the pressure space and a zero pressure on the traction
  !! boundaries, and at the pressure nodes of those boundaries the inverse
  !! of the row sums of the operator over the boundary nodes, at the state
  !! of the stored displacement gradient.
  subroutine solid_si_boundary_block(this)
    class(solid_t), intent(inout), target :: this
    integer :: np

    np = this%mix%dm%size()
    associate (mix => this%mix)
      call this%si_schur_apply(this%si_w, mix%msk)
      ! The row sums at the boundary nodes and one elsewhere, so that the
      ! inverse exists at every node
      call field_col3(this%si_z, this%si_w, mix%msk, np)
      call field_add2(this%si_z, mix%omsk, np)
      call field_invcol3(mix%sbi, mix%msk, this%si_z, np)
      if (field_glmin(this%si_z, np) .le. 0.0_rp) then
         call neko_error('solid: the lumped pressure operator on the ' // &
              'traction boundaries is not positive')
      end if
      mix%a_mass = 0.0_rp
      mix%a_lap = this%mat%rho
    end associate
  end subroutine solid_si_boundary_block

  !> Pressure operator of the semi-implicit scheme,
  !! \f$ y = B M^{-1} B^T x \f$ at the state of the stored displacement
  !! gradient: the volume rate of the acceleration that the pressure x
  !! gives. Symmetric positive definite.
  !! @param y Assembled vector of the pressure space.
  !! @param x Pressure.
  subroutine solid_si_schur_apply(this, y, x)
    class(solid_t), intent(inout), target :: this
    type(field_t), intent(inout) :: y
    type(field_t), intent(in) :: x
    integer :: n, c

    n = this%dm%size()
    associate (w => this%cg_w)
      call this%mix%to_nodes(this%mix%qq%x, x)
      if (NEKO_BCKND_DEVICE .eq. 1) then
         call device_solid_pressure_force(w(1)%x_d, w(2)%x_d, w(3)%x_d, &
              this%mix%qq%x_d, this%H_d, this%coef)
      else
         call solid_pressure_force(w(1)%x, w(2)%x, w(3)%x, this%mix%qq%x, &
              this%H, this%coef)
      end if
      call this%gs%op(w(1)%x, w(2)%x, w(3)%x, n, GS_OP_ADD)
      call this%bc_projector%apply(w(1)%x, w(2)%x, w(3)%x, n)
      do c = 1, 3
         call field_col2(w(c), this%si_minv, n)
      end do
      if (NEKO_BCKND_DEVICE .eq. 1) then
         call device_solid_volume_rate(this%mix%cq%x_d, w(1)%x_d, &
              w(2)%x_d, w(3)%x_d, this%H_d, this%coef)
      else
         call solid_volume_rate(this%mix%cq%x, w(1)%x, w(2)%x, w(3)%x, &
              this%H, this%coef)
      end if
      call this%mix%from_nodes(y, this%mix%cq%x)
    end associate
  end subroutine solid_si_schur_apply

  !> Preconditioned CG solve of the pressure correction of the
  !! semi-implicit scheme, \f$ B M^{-1} B^T \delta p = r_c \f$, for mix%dp
  !! with the right-hand side in mix%rc and a zero initial guess. Stops
  !! when the root mean square volume change that the residual stands for
  !! is below abs_tol.
  !! @param abs_tol Tolerance.
  !! @param iter Number of iterations taken.
  subroutine solid_si_pressure_cg(this, abs_tol, iter)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: abs_tol
    integer, intent(out) :: iter
    real(kind=rp) :: rz, rz_old, alpha, rnorm
    integer :: np
    character(len=LOG_SIZE) :: log_buf

    np = this%mix%dm%size()
    associate (x => this%mix%dp, r => this%si_r, z => this%si_z, &
         d => this%si_d, w => this%si_w)
      call field_rzero(x, np)
      call field_copy(r, this%mix%rc, np)
      rz = 0.0_rp
      do iter = 1, this%ksp_max_iter
         call this%mix%precon(z, r)
         rz_old = rz
         rz = this%si_pdot(r, z)
         if (iter .eq. 1) then
            call field_copy(d, z, np)
         else
            call field_add2s1(d, z, rz / rz_old, np)
         end if
         call this%si_schur_apply(w, d)
         alpha = rz / this%si_pdot(d, w)
         call field_add2s2(x, d, alpha, np)
         call field_add2s2(r, w, -alpha, np)
         rnorm = this%mix%volume_error(r)
         if (rnorm .le. abs_tol) return
      end do
    end associate
    write(log_buf, '(A,ES10.3,A,ES10.3)') 'solid: semi-implicit pressure ' // &
         'CG not converged, residual ', rnorm, ' tolerance ', abs_tol
    call neko_error(trim(log_buf))
  end subroutine solid_si_pressure_cg

  !> Inner product of an assembled vector and a field of the pressure
  !! space, each node counted once.
  function solid_si_pdot(this, a, b) result(res)
    class(solid_t), intent(in) :: this
    type(field_t), intent(in) :: a, b
    real(kind=rp) :: res
    integer :: np

    np = this%mix%dm%size()
    if (NEKO_BCKND_DEVICE .eq. 1) then
       res = device_glsc3(a%x_d, b%x_d, this%mix%coef%mult_d, np)
    else
       res = glsc3(a%x, b%x, this%mix%coef%mult, np)
    end if
  end function solid_si_pdot

  !> Solve for the trial state at the new time level, starting from the
  !! current trial displacement. The first solve after a commit starts from
  !! d = d_n + dt v_n + dt^2 / (2 dt_n) (v_n - v_{n-1}), cut after the term
  !! of newton.predictor_order: the committed velocity, extrapolated
  !! linearly through the last two steps (time step dt_n between them),
  !! integrated over the step. The velocity difference stands for the
  !! acceleration, since the acceleration of the trapezoidal Newmark scheme
  !! alternates from step to step. The first two steps of a run have no
  !! such difference and take order 1. The committed state is not changed.
  !! @param dt Time step.
  subroutine solid_solve_trial(this, dt)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: dt
    real(kind=rp) :: c
    integer :: n

    if (this%time_scheme .eq. SOLID_SEMI_IMPLICIT) then
       call this%semi_implicit_step(dt)
    else
       if (this%predictor_pending) then
          n = this%dm%size()
          if (this%predictor_order .ge. 1) then
             call field_add3s2(this%dx, this%dx_n, this%vx_n, 1.0_rp, dt, n)
             call field_add3s2(this%dy, this%dy_n, this%vy_n, 1.0_rp, dt, n)
             call field_add3s2(this%dz, this%dz_n, this%vz_n, 1.0_rp, dt, n)
          end if
          if (this%predictor_order .eq. 2 .and. this%n_commit .ge. 2) then
             c = 0.5_rp * dt**2 / this%dt_prev
             call field_add2s2(this%dx, this%vx_n, c, n)
             call field_add2s2(this%dy, this%vy_n, c, n)
             call field_add2s2(this%dz, this%vz_n, c, n)
             call field_add2s2(this%dx, this%vx_nm, -c, n)
             call field_add2s2(this%dy, this%vy_nm, -c, n)
             call field_add2s2(this%dz, this%vz_nm, -c, n)
          end if
          this%predictor_pending = .false.
       end if
       call this%newton(dt, .true., 1.0_rp)
    end if
  end subroutine solid_solve_trial

  !> Linear response of the trial state to an interface stress:
  !! K_T zl = F_interface(sig), with the tangent of the last trial solve
  !! (solve_trial must have been called in this time step), solved to the
  !! relative tolerance of the Newton iteration, starting from the response
  !! zl of the last call (the tangent changes little from step to step and
  !! the callers ask for the same stress). The load of the stress is
  !! kept in zf. The trial state and the interface load that is set are not
  !! changed.
  !! @param sig Stress at the interface facet nodes, as in
  !! set_interface_stress.
  !! @param iter Number of CG iterations taken.
  subroutine solid_solve_load_response(this, sig, iter)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: sig(6, this%n_if)
    integer, intent(out) :: iter
    integer :: n, c

    if (this%mat%incompressible) then
       call neko_error('solid: material.poisson_ratio 0.5 ' // &
            '(incompressible) does not answer a uniform pressure, set ' // &
            'fsi.volume_constraint to false')
    end if
    n = this%dm%size()
    ! The load of sig in zf, the load that was set back in fif
    do c = 1, 3
       call field_copy(this%cg_w(c), this%fif(c), n)
    end do
    call this%set_interface_stress(sig)
    do c = 1, 3
       call field_copy(this%zf(c), this%fif(c), n)
       call field_copy(this%fif(c), this%cg_w(c), n)
       call field_copy(this%r(c), this%zf(c), n)
       ! Start from the response of the last call
       call field_copy(this%dd(c), this%zl(c), n)
    end do
    call this%gs%op(this%r(1)%x, this%r(2)%x, this%r(3)%x, n, GS_OP_ADD)
    call this%bc_projector%apply(this%r(1)%x, this%r(2)%x, this%r(3)%x, n)
    ! The tolerance is relative to the load
    this%ksp_abs_tol = this%newton_rel_tol * this%norm(this%r)
    call this%tangent%compute_vector(this%cg_w(1)%x, this%cg_w(2)%x, &
         this%cg_w(3)%x, this%dd(1)%x, this%dd(2)%x, this%dd(3)%x, &
         this%coef, this%msh, this%Xh)
    call this%gs%op(this%cg_w(1)%x, this%cg_w(2)%x, this%cg_w(3)%x, n, &
         GS_OP_ADD)
    call this%bc_projector%apply(this%cg_w(1)%x, this%cg_w(2)%x, &
         this%cg_w(3)%x, n)
    do c = 1, 3
       call field_sub2(this%r(c), this%cg_w(c), n)
    end do
    if (this%pc_coupled) then
       call this%pmg%update(this%dx, this%dy, this%dz, this%pmg_track)
       this%pmg_track = .false.
    end if
    call this%pcg(iter)
    do c = 1, 3
       call field_copy(this%zl(c), this%dd(c), n)
    end do
  end subroutine solid_solve_load_response

  !> Add a multiple of the stress of solve_load_response to the interface
  !! load, and the same multiple of its response zl to the trial
  !! displacement. The next solve_trial starts from there.
  !! @param alpha The factor.
  subroutine solid_add_load_response(this, alpha)
    class(solid_t), intent(inout) :: this
    real(kind=rp), intent(in) :: alpha
    integer :: n, c

    n = this%dm%size()
    call field_add2s2(this%dx, this%zl(1), alpha, n)
    call field_add2s2(this%dy, this%zl(2), alpha, n)
    call field_add2s2(this%dz, this%zl(3), alpha, n)
    do c = 1, 3
       call field_add2s2(this%fif(c), this%zf(c), alpha, n)
    end do
  end subroutine solid_add_load_response

  !> Change of the velocity handed to the fluid per change of the trial
  !! displacement, for the time step dt.
  function solid_velocity_per_displacement(this, dt) result(res)
    class(solid_t), intent(in) :: this
    real(kind=rp), intent(in) :: dt
    real(kind=rp) :: res
    real(kind=rp) :: b(0:2)

    if (this%bdf_kinematics) then
       b = this%bdf_coeffs(dt)
       res = b(0) / dt
    else
       res = 2.0_rp / dt
    end if
  end function solid_velocity_per_displacement

  !> Impedance of the solid surface, traction change per velocity change,
  !! at the nodes of the interface facets, in the field `imp`.
  !! @details The estimate is local: the diagonal of the operator of the
  !! time step, \f$ (\lambda + 2 \mu + 2 \eta c_v) A + c_m \rho B \f$
  !! with the mass coefficient \f$ c_m \f$ and the viscous coefficient
  !! \f$ \eta c_v \f$ of the last solve, over the surface weight of
  !! the node and the velocity change per displacement change of the time
  !! scheme. A diagonal entry is never below the true stiffness of the
  !! node with its neighbours free, so the estimate is on the stiff side.
  !! solve_trial must have been called before.
  !! @param dt Time step.
  !! @note Device port: computed on the host once per time step from the
  !! host copies of the geometry of the (fixed) solid mesh, then copied.
  subroutine solid_interface_impedance(this, dt)
    class(solid_t), intent(inout) :: this
    real(kind=rp), intent(in) :: dt
    real(kind=rp) :: d, area, vpd, c_mass, c_stiff, hs
    integer :: m, k, q, lx, idx(4)

    if (this%time_scheme .eq. SOLID_SEMI_IMPLICIT) then
       if (this%last_substeps .eq. 0) then
          call neko_error('solid: interface_impedance needs a dynamic ' // &
               'solve first')
       end if
       ! The displacement at the end of the step answers a nodal load f,
       ! the same in the n substeps of size h, with
       ! f theta h (n h_1 + h n (n - 1) / 2) / (rho B): theta is the weight
       ! of the load of the solve and h_1 the velocity step of the first
       ! substep. No stiffness term.
       hs = dt / real(this%last_substeps, kind=rp)
       c_mass = 1.0_rp / (this%last_load_weight * hs * &
            (real(this%last_substeps, kind=rp) * 0.5_rp * (this%si_dt_n + hs) &
            + hs * real(this%last_substeps * (this%last_substeps - 1), &
            kind=rp) / 2.0_rp))
       c_stiff = 0.0_rp
    else
       if (this%pc_mass_coef .lt. 0.0_rp) then
          call neko_error('solid: interface_impedance needs a dynamic ' // &
               'solve first')
       end if
       c_mass = this%pc_mass_coef
       c_stiff = this%mat%lambda + 2.0_rp * this%mat%mu + &
            2.0_rp * this%tangent%visc_coef
    end if
    lx = this%Xh%lx
    vpd = this%velocity_per_displacement(dt)
    this%imp%x = 0.0_rp
    do m = 1, this%n_if
       k = this%bc_interface%facet_node_msk(m)
       idx = nonlinear_index(k, lx, lx, lx)
       d = 0.0_rp
       do q = 1, lx
          d = d + &
               this%coef%G11(q, idx(2), idx(3), idx(4)) * &
               this%Xh%dxt(idx(1), q)**2 + &
               this%coef%G22(idx(1), q, idx(3), idx(4)) * &
               this%Xh%dyt(idx(2), q)**2 + &
               this%coef%G33(idx(1), idx(2), q, idx(4)) * &
               this%Xh%dzt(idx(3), q)**2
       end do
       area = this%coef%get_area(idx(1), idx(2), idx(3), idx(4), &
            this%bc_interface%facet(m))
       ! A node on two interface facets of one element takes the softer one
       d = (c_stiff * d + c_mass * this%mat%rho * &
            this%coef%B(idx(1), idx(2), idx(3), idx(4))) / (area * vpd)
       if (this%imp%x(k, 1, 1, 1) .gt. 0.0_rp) then
          d = min(d, this%imp%x(k, 1, 1, 1))
       end if
       this%imp%x(k, 1, 1, 1) = d
    end do
    call this%imp%copy_from(HOST_TO_DEVICE, .true.)
  end subroutine solid_interface_impedance

  !> Compliance of the solid surface, change of the velocity into the
  !! solid per change of a pressure on the interface, at the nodes of the
  !! interface, in the field `imp`.
  !! @details From the response of the solid to a uniform unit pressure,
  !! with the tangent of the last trial solve (solve_trial must have been
  !! called in this time step): the exact answer of the time step to a
  !! pressure that varies slowly along the surface, with the neighbours
  !! and the fixed boundaries, where it goes to zero. A node where the
  !! surface moves towards the pressure gets zero. The response and its
  !! load are left in zl and zf as by solve_load_response.
  !! @param dt Time step.
  !! @param solve Solve the response. If false, the response that
  !! solve_load_response left in zl for a uniform unit pressure is used.
  !! @param iter Number of CG iterations taken.
  !! @note Device port: the response is solved on the device, the normal
  !! component is taken on the host from the host copies of the geometry
  !! of the (fixed) solid mesh, then copied.
  subroutine solid_interface_compliance(this, dt, solve, iter)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: dt
    logical, intent(in) :: solve
    integer, intent(out) :: iter
    real(kind=rp) :: sig(6, this%n_if), nrm(3), c, vpd
    integer :: m, k, lx, idx(4)

    ! Stress of a uniform unit pressure
    sig(1:3, :) = -1.0_rp
    sig(4:6, :) = 0.0_rp
    iter = 0
    if (solve) call this%solve_load_response(sig, iter)
    call this%zl(1)%copy_from(DEVICE_TO_HOST, .false.)
    call this%zl(2)%copy_from(DEVICE_TO_HOST, .false.)
    call this%zl(3)%copy_from(DEVICE_TO_HOST, .true.)

    lx = this%Xh%lx
    vpd = this%velocity_per_displacement(dt)
    this%imp%x = 0.0_rp
    do m = 1, this%n_if
       k = this%bc_interface%facet_node_msk(m)
       idx = nonlinear_index(k, lx, lx, lx)
       nrm = this%coef%get_normal(idx(1), idx(2), idx(3), idx(4), &
            this%bc_interface%facet(m))
       c = -vpd * (this%zl(1)%x(k, 1, 1, 1) * nrm(1) + &
            this%zl(2)%x(k, 1, 1, 1) * nrm(2) + &
            this%zl(3)%x(k, 1, 1, 1) * nrm(3))
       this%imp%x(k, 1, 1, 1) = max(c, this%imp%x(k, 1, 1, 1))
    end do
    call this%imp%copy_from(HOST_TO_DEVICE, .true.)
    ! The same value at all copies of a node
    call this%gs%op(this%imp, GS_OP_MAX)
  end subroutine solid_interface_compliance

  !> Solve the static problem with incremental loading.
  subroutine solid_solve_static(this)
    class(solid_t), intent(inout), target :: this
    integer :: i
    character(len=LOG_SIZE) :: log_buf

    do i = 1, this%load_steps
       call this%newton(0.0_rp, .false., &
            real(i, kind=rp) / real(this%load_steps, kind=rp))
       write(log_buf, '(A,I0,A,I0,A,I0,A,1x,I0)') 'Solid static load step ', &
            i, '/', this%load_steps, ': Newton ', this%last_newton_iter, &
            trim(merge(', MINRES', ', CG    ', this%mat%incompressible)), &
            this%last_ksp_iter
       call neko_log%message(log_buf)
    end do
  end subroutine solid_solve_static

  !> Coefficients of the time derivative at the new level,
  !! \f$ \dot y^{n+1} = (b_0 y^{n+1} + b_1 y^n + b_2 y^{n-1}) / \Delta t \f$,
  !! second order for a time step that may differ from the last one, first
  !! order in the first step.
  !! @param dt Time step to the new level.
  function solid_bdf_coeffs(this, dt) result(b)
    class(solid_t), intent(in) :: this
    real(kind=rp), intent(in) :: dt
    real(kind=rp) :: b(0:2), r

    if (this%n_commit .eq. 0) then
       b = [1.0_rp, -1.0_rp, 0.0_rp]
    else
       r = dt / this%dt_prev
       b(0) = (1.0_rp + 2.0_rp * r) / (1.0_rp + r)
       b(1) = -(1.0_rp + r)
       b(2) = r**2 / (1.0_rp + r)
    end if
  end function solid_bdf_coeffs

  !> Accept the trial state as the new committed state.
  subroutine solid_commit(this)
    class(solid_t), intent(inout) :: this
    integer :: n, c

    n = this%dm%size()
    call field_copy(this%dx_nm, this%dx_n, n)
    call field_copy(this%dy_nm, this%dy_n, n)
    call field_copy(this%dz_nm, this%dz_n, n)
    call field_copy(this%vx_nm, this%vx_n, n)
    call field_copy(this%vy_nm, this%vy_n, n)
    call field_copy(this%vz_nm, this%vz_n, n)
    this%dt_prev = this%dt_trial
    this%n_commit = this%n_commit + 1
    this%pmg_track = .true.
    this%predictor_pending = .true.
    if (this%time_scheme .eq. SOLID_GENALPHA) then
       do c = 1, 3
          call field_copy(this%s_n(c), this%s(c), n)
       end do
    end if

    call field_copy(this%dx_n, this%dx, n)
    call field_copy(this%dy_n, this%dy, n)
    call field_copy(this%dz_n, this%dz, n)
    call field_copy(this%vx_n, this%vx, n)
    call field_copy(this%vy_n, this%vy, n)
    call field_copy(this%vz_n, this%vz, n)
    call field_copy(this%acx_n, this%acx, n)
    call field_copy(this%acy_n, this%acy, n)
    call field_copy(this%acz_n, this%acz, n)
    this%chkp_state(1) = this%dt_prev
    this%chkp_state(2) = real(this%n_commit, kind=rp)

    if (this%time_scheme .eq. SOLID_SEMI_IMPLICIT) then
       call field_copy(this%si_p_n, this%mix%p, this%mix%dm%size())
       do c = 1, 3
          call field_copy(this%fif_nm(c), this%fif_n(c), n)
          call field_copy(this%fif_n(c), this%fif(c), n)
       end do
       this%si_dt_n = this%si_dt
       this%si_state(1) = this%si_dt_n
       this%si_estimate_pending = .true.
    end if
  end subroutine solid_commit

  !> Register the committed state for checkpointing.
  !! @details The arrays are distributed over the ranks like the elements
  !! of the solid mesh, so the file is ordered by the global element number
  !! and does not depend on the number of ranks.
  !! @param payload Checkpoint payload that receives the arrays.
  subroutine solid_register_checkpoint(this, payload)
    class(solid_t), target, intent(inout) :: this
    type(checkpoint_payload_t), intent(inout) :: payload
    integer(kind=i8) :: nglb, offset

    nglb = int(this%msh%glb_nelv, i8) * int(this%Xh%lxyz, i8)
    offset = int(this%msh%offset_el, i8) * int(this%Xh%lxyz, i8)

    call payload%add_array('solid_dx_n', this%dx_n%x, nglb, offset, &
         device_ptr = this%dx_n%x_d)
    call payload%add_array('solid_dy_n', this%dy_n%x, nglb, offset, &
         device_ptr = this%dy_n%x_d)
    call payload%add_array('solid_dz_n', this%dz_n%x, nglb, offset, &
         device_ptr = this%dz_n%x_d)
    call payload%add_array('solid_vx_n', this%vx_n%x, nglb, offset, &
         device_ptr = this%vx_n%x_d)
    call payload%add_array('solid_vy_n', this%vy_n%x, nglb, offset, &
         device_ptr = this%vy_n%x_d)
    call payload%add_array('solid_vz_n', this%vz_n%x, nglb, offset, &
         device_ptr = this%vz_n%x_d)
    call payload%add_array('solid_acx_n', this%acx_n%x, nglb, offset, &
         device_ptr = this%acx_n%x_d)
    call payload%add_array('solid_acy_n', this%acy_n%x, nglb, offset, &
         device_ptr = this%acy_n%x_d)
    call payload%add_array('solid_acz_n', this%acz_n%x, nglb, offset, &
         device_ptr = this%acz_n%x_d)
    call payload%add_array('solid_dx_nm', this%dx_nm%x, nglb, offset, &
         device_ptr = this%dx_nm%x_d)
    call payload%add_array('solid_dy_nm', this%dy_nm%x, nglb, offset, &
         device_ptr = this%dy_nm%x_d)
    call payload%add_array('solid_dz_nm', this%dz_nm%x, nglb, offset, &
         device_ptr = this%dz_nm%x_d)
    call payload%add_array('solid_vx_nm', this%vx_nm%x, nglb, offset, &
         device_ptr = this%vx_nm%x_d)
    call payload%add_array('solid_vy_nm', this%vy_nm%x, nglb, offset, &
         device_ptr = this%vy_nm%x_d)
    call payload%add_array('solid_vz_nm', this%vz_nm%x, nglb, offset, &
         device_ptr = this%vz_nm%x_d)
    if (this%time_scheme .eq. SOLID_GENALPHA) then
       call payload%add_array('solid_sx_n', this%s_n(1)%x, nglb, offset, &
            device_ptr = this%s_n(1)%x_d)
       call payload%add_array('solid_sy_n', this%s_n(2)%x, nglb, offset, &
            device_ptr = this%s_n(2)%x_d)
       call payload%add_array('solid_sz_n', this%s_n(3)%x, nglb, offset, &
            device_ptr = this%s_n(3)%x_d)
    end if
    if (this%mat%incompressible) then
       ! The pressure, on its own space
       nglb = int(this%msh%glb_nelv, i8) * int(this%mix%Xp%lxyz, i8)
       offset = int(this%msh%offset_el, i8) * int(this%mix%Xp%lxyz, i8)
       call payload%add_array('solid_p_n', this%mix%p%x, nglb, offset, &
            device_ptr = this%mix%p%x_d)
    end if
    if (this%time_scheme .eq. SOLID_SEMI_IMPLICIT) then
       ! The interface load of the two last steps and the last substep size
       nglb = int(this%msh%glb_nelv, i8) * int(this%Xh%lxyz, i8)
       offset = int(this%msh%offset_el, i8) * int(this%Xh%lxyz, i8)
       call payload%add_array('solid_fifx_n', this%fif_n(1)%x, nglb, &
            offset, device_ptr = this%fif_n(1)%x_d)
       call payload%add_array('solid_fify_n', this%fif_n(2)%x, nglb, &
            offset, device_ptr = this%fif_n(2)%x_d)
       call payload%add_array('solid_fifz_n', this%fif_n(3)%x, nglb, &
            offset, device_ptr = this%fif_n(3)%x_d)
       call payload%add_array('solid_fifx_nm', this%fif_nm(1)%x, nglb, &
            offset, device_ptr = this%fif_nm(1)%x_d)
       call payload%add_array('solid_fify_nm', this%fif_nm(2)%x, nglb, &
            offset, device_ptr = this%fif_nm(2)%x_d)
       call payload%add_array('solid_fifz_nm', this%fif_nm(3)%x, nglb, &
            offset, device_ptr = this%fif_nm(3)%x_d)
       call payload%add_array('solid_si_state', this%si_state, &
            replicated = .true.)
    end if
    this%chkp_state(3) = real(this%time_scheme, kind=rp)
    call payload%add_array('solid_state', this%chkp_state, &
         replicated = .true.)
  end subroutine solid_register_checkpoint

  !> Continue from the committed state read from a checkpoint.
  subroutine solid_restart(this)
    class(solid_t), intent(inout) :: this
    integer :: n, c

    if (nint(this%chkp_state(3)) .ne. this%time_scheme) then
       call neko_error('solid: the checkpoint was written with another ' // &
            'time scheme')
    end if
    this%dt_prev = this%chkp_state(1)
    this%n_commit = nint(this%chkp_state(2))

    ! The checkpoint was read into the host arrays
    call this%dx_n%copy_from(HOST_TO_DEVICE, .false.)
    call this%dy_n%copy_from(HOST_TO_DEVICE, .false.)
    call this%dz_n%copy_from(HOST_TO_DEVICE, .false.)
    call this%vx_n%copy_from(HOST_TO_DEVICE, .false.)
    call this%vy_n%copy_from(HOST_TO_DEVICE, .false.)
    call this%vz_n%copy_from(HOST_TO_DEVICE, .false.)
    call this%acx_n%copy_from(HOST_TO_DEVICE, .false.)
    call this%acy_n%copy_from(HOST_TO_DEVICE, .false.)
    call this%acz_n%copy_from(HOST_TO_DEVICE, .false.)
    call this%dx_nm%copy_from(HOST_TO_DEVICE, .false.)
    call this%dy_nm%copy_from(HOST_TO_DEVICE, .false.)
    call this%dz_nm%copy_from(HOST_TO_DEVICE, .false.)
    call this%vx_nm%copy_from(HOST_TO_DEVICE, .false.)
    call this%vy_nm%copy_from(HOST_TO_DEVICE, .false.)
    call this%vz_nm%copy_from(HOST_TO_DEVICE, .true.)
    if (this%time_scheme .eq. SOLID_GENALPHA) then
       do c = 1, 3
          call this%s_n(c)%copy_from(HOST_TO_DEVICE, .true.)
       end do
    end if
    if (this%mat%incompressible) then
       call this%mix%p%copy_from(HOST_TO_DEVICE, .true.)
    end if
    if (this%time_scheme .eq. SOLID_SEMI_IMPLICIT) then
       do c = 1, 3
          call this%fif_n(c)%copy_from(HOST_TO_DEVICE, .false.)
          call this%fif_nm(c)%copy_from(HOST_TO_DEVICE, .true.)
       end do
       call field_copy(this%si_p_n, this%mix%p, this%mix%dm%size())
       this%si_dt_n = this%si_state(1)
       this%si_estimate_pending = .true.
       this%si_estimate_first = .true.
    end if

    n = this%dm%size()
    call field_copy(this%dx, this%dx_n, n)
    call field_copy(this%dy, this%dy_n, n)
    call field_copy(this%dz, this%dz_n, n)
    call field_copy(this%vx, this%vx_n, n)
    call field_copy(this%vy, this%vy_n, n)
    call field_copy(this%vz, this%vz_n, n)
    call field_copy(this%acx, this%acx_n, n)
    call field_copy(this%acy, this%acy_n, n)
    call field_copy(this%acz, this%acz_n, n)
    this%predictor_pending = .true.

    ! Displacement gradient of this state, which the interface load of the
    ! next solve is formed with
    call this%internal_force()
  end subroutine solid_restart

  !> Pressure fields of an incompressible material for the output, of the
  !! state of the last solve: the pressure unknown interpolated to the
  !! nodes of the displacement in p_nodes, and the mean pressure,
  !! \f$ -\mathrm{tr}\, \sigma / 3 \f$ of the Cauchy stress, in p_mean.
  !! @details The mean pressure is formed node by node with the
  !! displacement gradient of each element, so it is not continuous
  !! across the element faces.
  subroutine solid_output_pressure(this)
    class(solid_t), intent(inout) :: this
    integer :: e, i, j, k

    if (.not. this%mat%incompressible) then
       call neko_error('solid: only an incompressible material has ' // &
            'a pressure')
    end if
    call this%mix%to_nodes(this%p_nodes%x, this%mix%p)
    ! Device port: the mean pressure is formed on the host, with the
    ! displacement gradient and the pressure copied from the device. It
    ! is needed only when the solid file is written.
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call this%p_nodes%copy_from(DEVICE_TO_HOST, .false.)
       call device_memcpy(this%H_flat, this%H_d, 9 * this%dm%size(), &
            DEVICE_TO_HOST, .true.)
    end if
    do e = 1, this%msh%nelv
       do k = 1, this%Xh%lx
          do j = 1, this%Xh%lx
             do i = 1, this%Xh%lx
                this%p_mean%x(i, j, k, e) = solid_material_mean_pressure( &
                     this%mat, this%H(:, :, i, j, k, e), &
                     this%p_nodes%x(i, j, k, e))
             end do
          end do
       end do
    end do
    call this%p_mean%copy_from(HOST_TO_DEVICE, .true.)
  end subroutine solid_output_pressure

  !> Smallest and largest volume ratio \f$ J = \det F \f$ of the trial
  !! state at the nodes.
  !! @note On a device the work field is overwritten.
  function solid_volume_ratio_range(this) result(jr)
    class(solid_t), intent(inout) :: this
    real(kind=rp) :: jr(2), F(3, 3), det
    integer :: i, ierr

    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_solid_volume_ratio(this%work%x_d, this%H_d, &
            this%dm%size())
       jr(1) = field_glmin(this%work, this%dm%size())
       jr(2) = field_glmax(this%work, this%dm%size())
       return
    end if

    jr = [huge(1.0_rp), -huge(1.0_rp)]
    do i = 1, this%dm%size()
       F = reshape(this%H_flat(9 * (i - 1) + 1:9 * i), [3, 3])
       F(1, 1) = F(1, 1) + 1.0_rp
       F(2, 2) = F(2, 2) + 1.0_rp
       F(3, 3) = F(3, 3) + 1.0_rp
       det = F(1, 1) * (F(2, 2) * F(3, 3) - F(2, 3) * F(3, 2)) &
            - F(1, 2) * (F(2, 1) * F(3, 3) - F(2, 3) * F(3, 1)) &
            + F(1, 3) * (F(2, 1) * F(3, 2) - F(2, 2) * F(3, 1))
       jr(1) = min(jr(1), det)
       jr(2) = max(jr(2), det)
    end do
    ! One global minimum for both
    jr(2) = -jr(2)
    call MPI_Allreduce(MPI_IN_PLACE, jr, 2, MPI_REAL_PRECISION, MPI_MIN, &
         NEKO_COMM, ierr)
    jr(2) = -jr(2)
  end function solid_volume_ratio_range

  !> Set the interface load from the Cauchy stress of the fluid.
  !! @details The load on the solid is \f$ \sigma_f \, n \, da \f$ with n
  !! the outward normal of the deformed solid. By Nanson's formula
  !! \f$ n \, da = J F^{-T} N \, dA \f$, evaluated with the trial
  !! deformation gradient. The linear material uses F = I.
  !! @param sig Fluid Cauchy stress at the interface facet nodes,
  !! sig(:, m) = (s11, s22, s33, s12, s13, s23).
  !! @note Device port: the facet loop runs on the host in a device build.
  !! For the nonlinear materials the displacement gradient at the interface
  !! facet nodes is gathered on the device and copied to the host before
  !! it, and the load at the interface nodes is copied to the device and
  !! scattered there after it, in every sub-iteration. Only vectors of the
  !! size of the interface are copied.
  subroutine solid_set_interface_stress(this, sig)
    class(solid_t), intent(inout) :: this
    real(kind=rp), intent(in) :: sig(6, this%n_if)
    real(kind=rp) :: F(3, 3), cof(3, 3), nda(3), nrm(3), area, t(3)
    real(kind=rp) :: f_if(this%n_if_nodes, 3)
    integer :: m, k, idx(4), lx, i, n

    lx = this%Xh%lx
    n = this%dm%size()
    ! The loop below runs on the host and reads the displacement gradient
    if (this%mat%law .ne. SOLID_MATERIAL_LINEAR .and. this%n_if .gt. 0) then
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_masked_gather_copy_0(this%if_hbuf%x_d, this%H_d, &
               this%if_hmsk_d, 9 * n, 9 * this%n_if)
          call device_memcpy(this%if_hbuf%x, this%if_hbuf%x_d, &
               9 * this%n_if, DEVICE_TO_HOST, .true.)
       else
          call masked_gather_copy_0(this%if_hbuf%x, this%H_flat, &
               this%if_hmsk, 9 * n, 9 * this%n_if)
       end if
    end if

    f_if = 0.0_rp
    do m = 1, this%n_if
       k = this%bc_interface%facet_node_msk(m)
       idx = nonlinear_index(k, lx, lx, lx)
       nrm = this%coef%get_normal(idx(1), idx(2), idx(3), idx(4), &
            this%bc_interface%facet(m))
       area = this%coef%get_area(idx(1), idx(2), idx(3), idx(4), &
            this%bc_interface%facet(m))

       if (this%mat%law .eq. SOLID_MATERIAL_LINEAR) then
          nda = nrm * area
       else
          F = reshape(this%if_hbuf%x(9 * (m - 1) + 1:9 * m), [3, 3])
          do i = 1, 3
             F(i, i) = F(i, i) + 1.0_rp
          end do
          ! Cofactor matrix, cof = J F^{-T}
          cof(1, 1) = F(2, 2) * F(3, 3) - F(2, 3) * F(3, 2)
          cof(1, 2) = F(2, 3) * F(3, 1) - F(2, 1) * F(3, 3)
          cof(1, 3) = F(2, 1) * F(3, 2) - F(2, 2) * F(3, 1)
          cof(2, 1) = F(1, 3) * F(3, 2) - F(1, 2) * F(3, 3)
          cof(2, 2) = F(1, 1) * F(3, 3) - F(1, 3) * F(3, 1)
          cof(2, 3) = F(1, 2) * F(3, 1) - F(1, 1) * F(3, 2)
          cof(3, 1) = F(1, 2) * F(2, 3) - F(1, 3) * F(2, 2)
          cof(3, 2) = F(1, 3) * F(2, 1) - F(1, 1) * F(2, 3)
          cof(3, 3) = F(1, 1) * F(2, 2) - F(1, 2) * F(2, 1)
          nda = matmul(cof, nrm) * area
       end if

       t(1) = sig(1, m) * nda(1) + sig(4, m) * nda(2) + sig(5, m) * nda(3)
       t(2) = sig(4, m) * nda(1) + sig(2, m) * nda(2) + sig(6, m) * nda(3)
       t(3) = sig(5, m) * nda(1) + sig(6, m) * nda(2) + sig(3, m) * nda(3)

       f_if(this%if_pos(m), :) = f_if(this%if_pos(m), :) + t
    end do

    do i = 1, 3
       call field_rzero(this%fif(i))
       if (this%n_if_nodes .eq. 0) cycle
       this%if_buf%x = f_if(:, i)
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_memcpy(this%if_buf%x, this%if_buf%x_d, &
               this%n_if_nodes, HOST_TO_DEVICE, .true.)
       end if
       call field_masked_scatter_copy_0(this%fif(i), this%if_buf%x, &
            this%bc_interface%msk, n, this%n_if_nodes)
    end do
  end subroutine solid_set_interface_stress

  !> Robin term on the FSI interface: the solid feels the traction
  !! alpha * (v_fluid - v) in addition to the fluid stress. It vanishes
  !! when the solid and the fluid velocity agree.
  !! @param alpha Coefficient, mass per area and time.
  !! @param vf Fluid velocity at the interface facet nodes.
  !! @note Device port: the facet loop runs on the host in a device build,
  !! with host to device copies of the diagonal and the load in every
  !! sub-iteration. It can be ported together with set_interface_stress.
  !! Needs profiling first.
  subroutine solid_set_interface_robin(this, alpha, vf)
    class(solid_t), intent(inout) :: this
    real(kind=rp), intent(in) :: alpha
    real(kind=rp), intent(in) :: vf(3, this%n_if)
    real(kind=rp) :: area
    integer :: m, k, idx(4), lx, c

    lx = this%Xh%lx
    this%robin = alpha .gt. 0.0_rp
    this%rob_diag%x = 0.0_rp
    do c = 1, 3
       this%rob_f(c)%x = 0.0_rp
    end do
    do m = 1, this%n_if
       k = this%bc_interface%facet_node_msk(m)
       idx = nonlinear_index(k, lx, lx, lx)
       area = this%coef%get_area(idx(1), idx(2), idx(3), idx(4), &
            this%bc_interface%facet(m))
       this%rob_diag%x(idx(1), idx(2), idx(3), idx(4)) = &
            this%rob_diag%x(idx(1), idx(2), idx(3), idx(4)) + alpha * area
       do c = 1, 3
          this%rob_f(c)%x(k, 1, 1, 1) = this%rob_f(c)%x(k, 1, 1, 1) + &
               alpha * area * vf(c, m)
       end do
    end do
    call this%rob_diag%copy_from(HOST_TO_DEVICE, .false.)
    do c = 1, 3
       call this%rob_f(c)%copy_from(HOST_TO_DEVICE, c .eq. 3)
    end do
  end subroutine solid_set_interface_robin

  !> Destructor.
  subroutine solid_free(this)
    class(solid_t), intent(inout) :: this
    integer :: c, j

    call this%pmg%free()
    if (this%mat%incompressible) then
       do j = 1, 2
          do c = 1, 3
             call this%mr_v(j)%u(c)%free()
             call this%mr_z(j)%u(c)%free()
             call this%mr_w(j)%u(c)%free()
          end do
          call this%mr_v(j)%p%free()
          call this%mr_z(j)%p%free()
          call this%mr_w(j)%p%free()
       end do
       call this%mix%free()
       call this%p_mean%free()
       call this%p_nodes%free()
    end if
    do c = 1, 3
       if (allocated(this%pc(c)%pc)) then
          call this%pc(c)%pc%free()
          deallocate(this%pc(c)%pc)
       end if
    end do
    do c = 1, 3
       call this%cg_r(c)%free()
       call this%cg_z(c)%free()
       call this%cg_p(c)%free()
       call this%cg_w(c)%free()
       call this%zl(c)%free()
       call this%zf(c)%free()
       call this%dd(c)%free()
       call this%fdead(c)%free()
       call this%fif(c)%free()
       call this%fext(c)%free()
       call this%rob_f(c)%free()
       call this%r(c)%free()
       call this%s(c)%free()
       call this%ls_r(c)%free()
       call this%s_n(c)%free()
       call this%proj_xbar(c)%free()
       call this%fif_n(c)%free()
       call this%fif_nm(c)%free()
       call this%si_xk(c)%free()
       call this%si_xc(c)%free()
    end do
    call this%rob_diag%free()
    call this%si_minv%free()
    call this%si_p_n%free()
    call this%si_r%free()
    call this%si_z%free()
    call this%si_d%free()
    call this%si_w%free()
    call this%rhoB%free()
    call this%work%free()
    call this%bc_projector%free()
    do c = 1, 3
       call this%bclst(c)%free()
       call this%bc_fixed(c)%free()
    end do
    call this%bc_interface%free()
    if (c_associated(this%if_hmsk_d)) then
       call device_unmap(this%if_hmsk, this%if_hmsk_d)
       this%if_hmsk_d = c_null_ptr
    end if
    if (allocated(this%if_hmsk)) deallocate(this%if_hmsk)
    if (allocated(this%if_pos)) deallocate(this%if_pos)
    call this%if_hbuf%free()
    call this%if_buf%free()
    nullify(this%tangent%H)
    nullify(this%tangent%mat)
    nullify(this%tangent%bdry)
    this%tangent%H_d = c_null_ptr
    nullify(this%H)
    if (associated(this%H_flat)) then
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_unmap(this%H_flat, this%H_d)
       end if
       deallocate(this%H_flat)
    end if
    if (allocated(this%proj_x)) then
       do j = 1, size(this%proj_x, 2)
          do c = 1, 3
             call this%proj_x(c, j)%free()
             call this%proj_b(c, j)%free()
          end do
       end do
       deallocate(this%proj_x)
       deallocate(this%proj_b)
    end if
    call this%dx%free()
    call this%dy%free()
    call this%dz%free()
    call this%vx%free()
    call this%vy%free()
    call this%vz%free()
    call this%acx%free()
    call this%acy%free()
    call this%acz%free()
    call this%dx_n%free()
    call this%dy_n%free()
    call this%dz_n%free()
    call this%vx_n%free()
    call this%vy_n%free()
    call this%vz_n%free()
    call this%acx_n%free()
    call this%vfx%free()
    call this%imp%free()
    call this%vfy%free()
    call this%vfz%free()
    call this%dx_nm%free()
    call this%dy_nm%free()
    call this%dz_nm%free()
    call this%vx_nm%free()
    call this%vy_nm%free()
    call this%vz_nm%free()
    call this%acy_n%free()
    call this%acz_n%free()
    call this%coef%free()
    call this%gs%free()
    call this%dm%free()
    call this%Xh%free()
    call this%msh%free()
  end subroutine solid_free

end module solid
