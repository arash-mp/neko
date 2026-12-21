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
!> PnPn fluid scheme strongly coupled to an elastic solid by sub-iteration.
!! @details Dirichlet-Neumann partitioning. The fluid receives the velocity
!! of the solid on the interface, the solid receives the Cauchy stress of
!! the fluid. The interface velocity is updated with the interface
!! quasi-Newton method IQN-ILS (Degroote, Bathe and Vierendeels, 2009). The
!! mesh is integrated with the rule that gives the velocity the solid hands
!! over, so the fluid interface follows the solid exactly: Crank-Nicolson
!! for the Newmark solid, BDF2 for the BDF2 and generalized-alpha solids.
!! Runs on the CPU and on CUDA and HIP devices; the quasi-Newton update
!! acts on the interface values on the host. Restart from HDF5 checkpoints
!! only.
module fluid_pnpn_fsi_flexible
  use fluid_pnpn, only : fluid_pnpn_t
  use solid, only : solid_t, SOLID_SEMI_IMPLICIT
  use ale_mesh_extension, only : ale_mesh_extension_t, ALE_EXT_ELASTICITY, &
       ALE_EXT_EXPLICIT
  use ale_routines_cpu, only : update_ale_mesh_bdf_cpu
  use ale_routines_device, only : update_ale_mesh_bdf_device
  use global_interpolation, only : global_interpolation_t
  use field, only : field_t
  use field_math, only : field_copy, field_rzero, field_cmult, field_add2, &
       field_sub2, field_col2, field_cadd, field_glsc2, &
       field_masked_scatter_copy_0, field_masked_gather_copy_0
  use device, only : device_memcpy, HOST_TO_DEVICE, DEVICE_TO_HOST
  use operators, only : strain_rate
  use num_types, only : rp, dp, i8
  use neko_config, only : NEKO_BCKND_DEVICE
  use time_state, only : time_state_t
  use time_step_controller, only : time_step_controller_t
  use json_module, only : json_file
  use json_utils, only : json_get, json_get_or_default
  use utils, only : neko_error, nonlinear_index
  use profiler, only : profiler_start_region, profiler_end_region
  use logger, only : neko_log, LOG_SIZE
  use mesh, only : mesh_t
  use user_intf, only : user_t
  use checkpoint, only : chkp_t
  use checkpoint_payload, only : checkpoint_payload_t
  use math, only : copy, glsc3, glsum, glmin, glmax, invcol2, cfill
  use gs_ops, only : GS_OP_ADD
  use krylov, only : ksp_t, ksp_monitor_t
  use precon, only : pc_t, precon_factory
  use device_math, only : device_copy, device_glsc3, device_cfill, &
       device_invcol2
  use comm, only : pe_rank, NEKO_COMM, MPI_REAL_PRECISION
  use file, only : file_t
  use vector, only : vector_t
  use mpi_f08, only : MPI_Wtime, MPI_Exscan, MPI_Allreduce, MPI_INTEGER8, &
       MPI_SUM, MPI_IN_PLACE
  implicit none
  private

  type, public, extends(fluid_pnpn_t) :: fluid_pnpn_fsi_flex_t
     !> The elastic solid of the case, on its own mesh. Set by set_solid.
     type(solid_t), pointer :: solid => null()
     !> Extension of the interface velocity to the mesh velocity.
     type(ale_mesh_extension_t) :: extension

     !> Finds fluid interface nodes in the solid mesh.
     type(global_interpolation_t) :: solid_to_fluid
     !> Finds solid interface facet nodes in the fluid mesh.
     type(global_interpolation_t) :: fluid_to_solid

     !> Interface velocity iterate, used on the moving boundary nodes only.
     type(field_t) :: vg_x, vg_y, vg_z
     !> Interface residual and its previous value, moving boundary nodes.
     real(kind=rp), allocatable :: r(:, :), r_prev(:, :)
     !> Solid velocity at the fluid interface nodes and its previous value.
     real(kind=rp), allocatable :: vs(:, :), vs_prev(:, :)
     real(kind=rp), allocatable :: mr(:, :)
     !> Update of the interface velocity iterate.
     real(kind=rp), allocatable :: dvg(:, :)
     !> IQN-ILS: differences of the residual (V) and of the solid velocity
     !! (W) between consecutive sub-iterations, and the orthonormalised V
     !! (Q). Third index is the column, oldest first: the columns kept from
     !! previous time steps, then the ones of the current step.
     real(kind=rp), allocatable :: iqn_v(:, :, :), iqn_w(:, :, :)
     real(kind=rp), allocatable :: iqn_q(:, :, :)
     !> Dot products of the columns of V with each other, and the number of
     !! columns they are known for. Each sub-iteration adds the products
     !! with its new column only.
     real(kind=rp), allocatable :: iqn_g(:, :)
     integer :: iqn_ng = 0
     !> Number of previous time steps whose columns are kept.
     integer :: iqn_reuse
     !> Number of columns of each kept step, oldest step first, and the
     !! number of kept steps.
     integer, allocatable :: iqn_step_cols(:)
     integer :: iqn_nsteps = 0
     !> Number of columns that passed the filter in the last update, and
     !! the number of columns it had.
     integer :: iqn_nused = 0
     integer :: iqn_nstored = 0
     !> A column is left out if its part orthogonal to the newer columns is
     !! smaller than this fraction of its norm.
     real(kind=rp) :: iqn_filter
     !> Multiplicity weights of the fluid interface nodes.
     real(kind=rp), allocatable :: wgt(:)
     !> Surface weights of the fluid interface nodes on the reference mesh
     !! (their sum over all ranks is the wetted area `if_area`).
     real(kind=rp), allocatable :: wgt_area(:)
     real(kind=rp) :: if_area
     !> Fluid stress at the solid interface facet nodes.
     real(kind=rp), allocatable :: sig(:, :)
     !> Transfer buffers, mapped to the device: values at the fluid
     !! interface nodes and at the solid interface facet nodes.
     type(vector_t) :: buf_f, buf_s
     !> Fluid stress fields.
     type(field_t) :: s11, s22, s33, s12, s13, s23

     !> Sub-iteration settings.
     integer :: max_subiter
     integer :: min_subiter
     !> The interface residual is the surface-weighted RMS, over the wetted
     !! surface, of the solid velocity minus the velocity given to the
     !! fluid. A step is converged when it is at most `tol` ("absolute"),
     !! or at most `tol` times the same RMS of the velocity given to the
     !! fluid ("relative").
     character(len=:), allocatable :: residual_type
     real(kind=rp) :: tol
     !> Stop the run with an error if a step does not converge. If false,
     !! a warning is written and the run continues.
     logical :: stop_unconverged
     !> Relaxation of the first sub-iteration of a step.
     real(kind=rp) :: relax
     !> A sub-iteration is resolved if its pressure solve reduced the
     !! residual by at least this factor. Otherwise the fluid did not see
     !! the change of the interface velocity to the accuracy of its
     !! solver, and no quasi-Newton column is stored. 0 switches the test
     !! off.
     real(kind=rp) :: resolved_reduction
     !> Stagnation: the step ends when this many sub-iterations in a row
     !! were not resolved. 0 switches the test off.
     integer :: stag_iter
     !> Robin term on the solid side of the interface: the solid feels the
     !! extra traction rho_f * am_length / dt * (v_fluid - v_solid), the
     !! inertia of a fluid layer of this thickness. 0 switches it off.
     real(kind=rp) :: am_length
     real(kind=rp), allocatable :: vf(:, :)
     !> Fluid whose boundaries all prescribe the velocity (no outflow or
     !! pressure boundary): the fluid volume can only change by what the
     !! other boundaries let in, so the net flux of the interface velocity
     !! has to balance their net flux (zero for walls and periodic
     !! boundaries). The multiplier of this condition is the uniform
     !! pressure p0, which the fluid cannot determine (its pressure has
     !! zero mean). p0 is added to the fluid pressure in the load of the
     !! solid and set in every sub-iteration so that the solid velocity
     !! satisfies the condition (Kuettler, Foerster and Wall, Comput. Mech.
     !! 38, 2006). One p0: the fluid must be one connected region.
     logical :: volume_constraint
     real(kind=rp) :: p0 = 0.0_rp

     !> Added-mass model in the quasi-Newton update, see added_mass_model.
     logical :: am_model = .false.
     !> Solid impedance from the solid (automatic) or one given value.
     logical :: am_auto = .true.
     !> Solid impedance from the response of the solid to a uniform
     !! pressure, see added_mass_impedance.
     logical :: am_response = .false.
     !> Method 'robin_neumann': the added-mass model is a Robin condition
     !! of the fluid on the interface, see robin_correct. No quasi-Newton
     !! method.
     logical :: robin = .false.
     !> Pressure of the load of the solid at the fluid interface nodes, the
     !! change of the normal interface velocity that the Robin condition
     !! made in the last sub-iteration, and its surface-weighted RMS.
     real(kind=rp), allocatable :: rn_p(:)
     real(kind=rp), allocatable :: rn_dv(:, :)
     real(kind=rp) :: rn_corr = 0.0_rp
     real(kind=rp) :: am_zs_value = 0.0_rp
     !> Relative tolerance and iteration limit of the model solve.
     real(kind=rp) :: am_tol = 1e-2_rp
     integer :: am_max_iter = 100
     !> Solid impedance at the fluid interface nodes, set once per step.
     real(kind=rp), allocatable :: am_zs(:)
     logical :: am_fresh = .false.
     !> Time step of the current step.
     real(kind=rp) :: am_dt = 0.0_rp
     !> Right-hand side and solution of the model, and the sum of the
     !! facet normals at the interface nodes.
     type(field_t) :: am_b, am_phi, am_n(3)
     !> Solver and preconditioner of the model, of the types of the
     !! pressure solve.
     class(ksp_t), allocatable :: am_ksp
     class(pc_t), allocatable :: am_pc
     type(json_file) :: am_pc_params
     character(len=:), allocatable :: am_pc_type
     type(ksp_monitor_t) :: am_mon
     !> Interface node of each node of the interface facets.
     integer, allocatable :: facet_if(:)
     !> Outward normal of the fluid times the surface weight at the
     !! interface nodes, on the trial mesh.
     real(kind=rp), allocatable :: nda(:, :)
     !> Change of the solid velocity at the fluid interface nodes per unit
     !! of p0, and the same for the load of the solid at its facet nodes.
     real(kind=rp), allocatable :: vs_p0(:, :)
     real(kind=rp), allocatable :: sig_p0(:, :)
     !> Outward normal of the fluid times the surface weight at the nodes
     !! of the other boundaries, and the net flux of the fluid velocity
     !! through them in this time step.
     type(field_t) :: bdry_nda(3)
     real(kind=rp) :: flux_bdry = 0.0_rp
     !> Net flux of `vs_p0` through the interface, on the trial mesh.
     real(kind=rp) :: flux_p0 = 0.0_rp
     !> Net flux through all boundaries per interface area, with the solid
     !! velocity on the interface, before and after the last correction of
     !! p0.
     real(kind=rp) :: flux_start = 0.0_rp
     real(kind=rp) :: flux_final = 0.0_rp
     !> Quasi-Newton method: 'iqn_ils' reuses the columns of the last
     !! reuse_steps steps in the least-squares problem, 'iqn_imvj' keeps
     !! the Jacobian of the last reuse_steps steps and corrects it with the
     !! columns of the current step.
     logical :: imvj
     !> Multi-vector Jacobian of the previous steps, M = sum_j w_j z_j^T.
     real(kind=rp), allocatable :: mvj_w(:, :, :), mvj_z(:, :, :)
     integer, allocatable :: mvj_step_cols(:)
     integer :: mvj_nsteps = 0
     !> Order of the time extrapolation of the interface velocity that
     !! starts a step, 0 for the velocity of the previous step.
     integer :: predictor_order
     !> Accepted interface velocities of the last steps, newest first, and
     !! the time steps that led to them.
     real(kind=rp), allocatable :: vs_hist(:, :, :)
     real(kind=rp) :: dt_hist(3) = 0.0_rp
     integer :: n_hist = 0
     !> Use the pressure and velocity projection spaces in all
     !! sub-iterations, not only in the first one of a step.
     logical :: proj_all
     !> From the second sub-iteration on, evaluate the terms that the fluid
     !! scheme extrapolates in time with the current iterate instead.
     logical :: iterate_explicit
     !> Time derivative part of the right-hand side, from the old steps.
     type(field_t) :: fx_bdf, fy_bdf, fz_bdf
     !> Names of the quasi-Newton method and of the time series file, for
     !! the log of the settings.
     character(len=:), allocatable :: method_name, results_name
     !> Time series of the step results, one row per time step.
     type(file_t) :: results_file
     type(vector_t) :: results_row

     !> Fluid reference of the sub-iterations.
     type(field_t) :: u_ref, v_ref, w_ref, p_ref
     type(field_t) :: fx_ref, fy_ref, fz_ref
     type(field_t) :: ue_ref, ve_ref, we_ref
     !> Mesh coordinates at the old time level.
     type(field_t) :: mesh_x_lag(2), mesh_y_lag(2), mesh_z_lag(2)
     !> Checkpoint copies of the data that is not held in a form a
     !! checkpoint can store. chkp_state: the counters and the time steps of
     !! the histories as reals, the same on every rank. chkp_if: the
     !! interface histories (velocities of the last steps and quasi-Newton
     !! columns) with the interface node as the last index. The interface
     !! nodes follow the element order, so the file is ordered by the
     !! global element number and does not depend on the number of ranks.
     real(kind=rp), allocatable :: chkp_state(:)
     real(kind=rp), allocatable :: chkp_if(:, :)
   contains
     procedure, pass(this) :: init => fluid_flex_init
     procedure, pass(this) :: step => fluid_flex_step
     procedure, pass(this) :: free => fluid_flex_free
     procedure, pass(this) :: restart => fluid_flex_restart
     procedure, pass(this) :: set_solid => fluid_flex_set_solid
     procedure, pass(this) :: iqn_qr => flex_iqn_qr
     procedure, pass(this) :: mvj_apply => flex_mvj_apply
     procedure, pass(this) :: mvj_end_step => flex_mvj_end_step
     procedure, pass(this), private :: solve_mesh_velocity => &
          flex_solve_mesh_velocity
     procedure, pass(this), private :: assemble_rhs_iterate => &
          flex_assemble_rhs_iterate
     procedure, pass(this), private :: advance_mesh => flex_advance_mesh
     procedure, pass(this), private :: set_extension_base => &
          flex_set_extension_base
     procedure, pass(this), private :: transfer_stress => flex_transfer_stress
     procedure, pass(this), private :: transfer_velocity => &
          flex_transfer_velocity
     procedure, pass(this), private :: push_interface_velocity => &
          flex_push_interface_velocity
     procedure, pass(this), private :: save_mesh => flex_save_mesh
     procedure, pass(this), private :: log_settings => flex_log_settings
     procedure, pass(this), private :: interface_dot => flex_interface_dot
     procedure, pass(this), private :: interface_rms => flex_interface_rms
     procedure, pass(this), private :: boundary_flux => flex_boundary_flux
     procedure, pass(this), private :: set_boundary_weights => &
          flex_set_boundary_weights
     procedure, pass(this), private :: constrain_volume => &
          flex_constrain_volume
     procedure, pass(this), private :: interface_normals => &
         flex_interface_normals
    procedure, pass(this), private :: robin_start => flex_robin_start
    procedure, pass(this), private :: interface_pressure => &
         flex_interface_pressure
    procedure, pass(this), private :: robin_correct => flex_robin_correct
    procedure, pass(this), private :: remove_iterate_flux => &
          flex_remove_iterate_flux
     procedure, pass(this), private :: iqn_update => flex_iqn_update
     procedure, pass(this), private :: added_mass_model => &
          flex_added_mass_model
     procedure, pass(this), private :: added_mass_impedance => &
          flex_added_mass_impedance
     procedure, pass(this), private :: iqn_end_step => flex_iqn_end_step
     procedure, pass(this), private :: chkp_register => flex_chkp_register
     procedure, pass(this), private :: chkp_pack => flex_chkp_pack
     procedure, pass(this), private :: chkp_unpack => flex_chkp_unpack
  end type fluid_pnpn_fsi_flex_t

contains

  !> Write the settings of the coupling to the log.
  subroutine flex_log_settings(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    character(len=LOG_SIZE) :: log_buf

    call neko_log%section('Sub-iteration')
    write(log_buf, '(A,A)') 'Method          : ', this%method_name
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,I0)') 'Iterations      : min: ', &
         this%min_subiter, '   max: ', this%max_subiter
    call neko_log%message(log_buf)
    write(log_buf, '(A,A)') 'Interface res.  : ', this%residual_type
    call neko_log%message(log_buf)
    write(log_buf, '(A,ES10.3)') 'Tolerance       : ', this%tol
    call neko_log%message(log_buf)
    write(log_buf, '(A,ES14.7)') 'Interface area  : ', this%if_area
    call neko_log%message(log_buf)
    write(log_buf, '(A,ES10.3)') 'Relaxation      : ', this%relax
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,ES10.3)') 'Reuse steps     : ', this%iqn_reuse, &
         '   filter tolerance: ', this%iqn_filter
    call neko_log%message(log_buf)
    if (this%resolved_reduction .gt. 0.0_rp) then
       write(log_buf, '(A,ES10.3,A,I0)') 'Resolved red.   : ', &
            this%resolved_reduction, '   stagnation iterations: ', &
            this%stag_iter
    else
       write(log_buf, '(A)') 'Resolved red.   : off'
    end if
    call neko_log%message(log_buf)
    write(log_buf, '(A,L1)') 'Iterate explicit terms          : ', &
         this%iterate_explicit
    call neko_log%message(log_buf)
    write(log_buf, '(A,L1)') 'Stop if unconverged             : ', &
         this%stop_unconverged
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0)') 'Predictor order                 : ', &
         this%predictor_order
    call neko_log%message(log_buf)
    write(log_buf, '(A,L1)') 'Projection in all sub-iterations: ', &
         this%proj_all
    call neko_log%message(log_buf)
    if (this%am_length .gt. 0.0_rp) then
       write(log_buf, '(A,ES10.3)') 'Added mass length               : ', &
            this%am_length
    else
       write(log_buf, '(A)') 'Added mass length               : off'
    end if
    call neko_log%message(log_buf)
    if (.not. this%am_model) then
       write(log_buf, '(A)') 'Added mass model                : off'
    else if (this%am_auto) then
       write(log_buf, '(A,ES9.2)') 'Added mass model                : ' // &
            'automatic impedance, tolerance ', this%am_tol
    else if (this%am_response) then
       write(log_buf, '(A,ES9.2)') 'Added mass model                : ' // &
            'pressure response, tolerance ', this%am_tol
    else
       write(log_buf, '(A,ES9.2,A,ES9.2)') &
            'Added mass model                : impedance ', &
            this%am_zs_value, ', tolerance ', this%am_tol
    end if
    call neko_log%message(log_buf)
    write(log_buf, '(A,L1)') 'Volume constraint               : ', &
         this%volume_constraint
    call neko_log%message(log_buf)
    if (this%solid%bdf_kinematics) then
       write(log_buf, '(A)') 'Interface velocity / mesh update: BDF2'
    else
       write(log_buf, '(A)') 'Interface velocity / mesh update: ' // &
            'Newmark / Crank-Nicolson'
    end if
    call neko_log%message(log_buf)
    if (this%extension%equation .eq. ALE_EXT_ELASTICITY) then
       write(log_buf, '(A)') 'Mesh extension                  : elasticity'
    else if (this%extension%equation .eq. ALE_EXT_EXPLICIT) then
       write(log_buf, '(A,L1)') 'Mesh extension                  : ' // &
            'explicit, rotation ', this%extension%explicit%rotation
    else
       write(log_buf, '(A)') 'Mesh extension                  : laplace'
    end if
    call neko_log%message(log_buf)
    if (this%extension%equation .ne. ALE_EXT_EXPLICIT) then
       if (this%extension%current_geometry) then
          write(log_buf, '(A)') 'Mesh extension geometry         : current'
       else
          write(log_buf, '(A)') 'Mesh extension geometry         : undeformed'
       end if
       call neko_log%message(log_buf)
    end if
    write(log_buf, '(A,A)') 'Output          : ', this%results_name
    call neko_log%message(log_buf)
    call neko_log%end_section()
  end subroutine flex_log_settings

  !> Initialise the fluid, the mesh extension and the sub-iteration. The
  !! coupling to the solid is set up by set_solid.
  subroutine fluid_flex_init(this, msh, lx, params, numerics_params, user, &
       chkp, output_boundary)
    class(fluid_pnpn_fsi_flex_t), target, intent(inout) :: this
    type(mesh_t), target, intent(inout) :: msh
    integer, intent(in) :: lx
    type(json_file), target, intent(inout) :: params
    type(json_file), target, intent(inout) :: numerics_params
    type(user_t), target, intent(in) :: user
    type(chkp_t), target, intent(inout) :: chkp
    logical, intent(in) :: output_boundary
    real(kind=rp), allocatable :: area(:)
    integer, allocatable :: node_if(:)
    integer :: i, k, n, n_f, idx(4)
    character(len=LOG_SIZE) :: log_buf
    character(len=:), allocatable :: fname, method

    call this%fluid_pnpn_t%init(msh, lx, params, numerics_params, user, &
         chkp, output_boundary)

    if (this%freeze) then
       call neko_error("pnpn_fsi_flexible does not support case.fluid.freeze")
    end if
    if (.not. this%ale%active) then
       call neko_error("pnpn_fsi_flexible needs case.fluid.ale.enabled")
    end if

    call neko_log%section("Flexible fluid-structure interaction")

    call json_get(params, 'fsi.subiteration.max_iterations', this%max_subiter)
    call json_get_or_default(params, 'fsi.subiteration.min_iterations', &
         this%min_subiter, 2)
    call json_get(params, 'fsi.subiteration.interface_residual', &
         this%residual_type)
    if (this%residual_type .ne. 'absolute' .and. &
         this%residual_type .ne. 'relative') then
       call neko_error('fsi.subiteration.interface_residual must be ' // &
            'absolute or relative, got ' // this%residual_type)
    end if
    call json_get(params, 'fsi.subiteration.tolerance', this%tol)
    if (params%valid_path('fsi.subiteration.absolute_tolerance')) then
       call neko_error('fsi.subiteration.absolute_tolerance no longer ' // &
            'exists: set fsi.subiteration.interface_residual and ' // &
            'fsi.subiteration.tolerance')
    end if
    call json_get(params, 'fsi.subiteration.relaxation', this%relax)
    call json_get_or_default(params, 'fsi.subiteration.stop_unconverged', &
         this%stop_unconverged, .false.)
    call json_get(params, 'fsi.subiteration.reuse_steps', this%iqn_reuse)
    if (this%iqn_reuse .lt. 0) then
       call neko_error('fsi.subiteration.reuse_steps must not be negative')
    end if
    call json_get_or_default(params, 'fsi.subiteration.filter_tolerance', &
         this%iqn_filter, 1.0e-2_rp)
    call json_get_or_default(params, 'fsi.subiteration.stagnation_iterations', &
         this%stag_iter, 0)
    call json_get_or_default(params, 'fsi.subiteration.resolved_reduction', &
         this%resolved_reduction, 0.0_rp)
    if (this%stag_iter .gt. 0 .and. this%resolved_reduction .le. 0.0_rp) then
       call neko_error('fsi.subiteration.stagnation_iterations needs ' // &
            'fsi.subiteration.resolved_reduction')
    end if
    call json_get_or_default(params, 'fsi.subiteration.added_mass_length', &
         this%am_length, 0.0_rp)
    call json_get_or_default(params, 'fsi.volume_constraint', &
         this%volume_constraint, .false.)
    call json_get_or_default(params, 'fsi.subiteration.method', method, &
         'iqn_ils')
    if (method .ne. 'iqn_ils' .and. method .ne. 'iqn_imvj' .and. &
         method .ne. 'robin_neumann') then
       call neko_error("fsi.subiteration.method must be 'iqn_ils', " // &
            "'iqn_imvj' or 'robin_neumann'")
    end if
    this%imvj = method .eq. 'iqn_imvj'
    this%robin = method .eq. 'robin_neumann'
    this%method_name = method
    call json_get_or_default(params, &
         'fsi.subiteration.added_mass_model.enabled', this%am_model, .false.)
    if (this%am_model) then
       if (this%imvj) then
          call neko_error('fsi.subiteration.added_mass_model needs ' // &
               "method 'iqn_ils'")
       end if
       call json_get_or_default(params, &
            'fsi.subiteration.added_mass_model.impedance', method, &
            'automatic')
       if (method .ne. 'automatic' .and. method .ne. 'manual' .and. &
            method .ne. 'pressure_response') then
          call neko_error('fsi.subiteration.added_mass_model.impedance ' // &
               "must be 'automatic', 'manual' or 'pressure_response'")
       end if
       this%am_auto = method .eq. 'automatic'
       this%am_response = method .eq. 'pressure_response'
       if (this%am_response .neqv. this%robin) then
          call neko_error("fsi.subiteration.method 'robin_neumann' and " // &
               "added_mass_model.impedance 'pressure_response' need " // &
               'each other')
       end if
       if (method .eq. 'manual') then
          call json_get(params, &
               'fsi.subiteration.added_mass_model.impedance_value', &
               this%am_zs_value)
          if (this%am_zs_value .le. 0.0_rp) then
             call neko_error('fsi.subiteration.added_mass_model.' // &
                  'impedance_value must be positive')
          end if
       end if
       call json_get_or_default(params, &
            'fsi.subiteration.added_mass_model.tolerance', this%am_tol, &
            1e-2_rp)
       call json_get_or_default(params, &
            'fsi.subiteration.added_mass_model.max_iterations', &
            this%am_max_iter, 100)
       ! Solver and preconditioner as for the pressure
       call json_get(params, 'pressure_solver', this%am_pc_params)
       call this%solver_factory(this%am_ksp, this%dm_Xh%size(), &
            this%am_pc_params)
       call json_get(params, 'pressure_solver.preconditioner.type', &
            this%am_pc_type)
       call json_get(params, 'pressure_solver.preconditioner', &
            this%am_pc_params)
       call this%am_b%init(this%dm_Xh, 'fsi_am_b')
       call this%am_phi%init(this%dm_Xh, 'fsi_am_phi')
       call this%am_n(1)%init(this%dm_Xh, 'fsi_am_nx')
       call this%am_n(2)%init(this%dm_Xh, 'fsi_am_ny')
       call this%am_n(3)%init(this%dm_Xh, 'fsi_am_nz')
       allocate(this%am_zs(this%ale%bc_moving%msk(0)))
    end if
    call json_get_or_default(params, 'fsi.subiteration.predictor_order', &
         this%predictor_order, 0)
    if (this%predictor_order .lt. 0 .or. this%predictor_order .gt. 2) then
       call neko_error('fsi.subiteration.predictor_order must be 0, 1 or 2')
    end if
    if (this%robin) then
       if (.not. this%am_model) then
          call neko_error("fsi.subiteration.method 'robin_neumann' needs " // &
               'fsi.subiteration.added_mass_model.enabled')
       end if
       if (this%predictor_order .ne. 0 .or. this%am_length .ne. 0.0_rp) then
          call neko_error("fsi.subiteration.method 'robin_neumann' needs " // &
               'predictor_order 0 and added_mass_length 0')
       end if
       allocate(this%rn_p(this%ale%bc_moving%msk(0)))
       allocate(this%rn_dv(this%ale%bc_moving%msk(0), 3))
       this%rn_dv = 0.0_rp
    end if
    call json_get_or_default(params, &
         'fsi.subiteration.projection_in_all_subiterations', &
         this%proj_all, .false.)
    call json_get_or_default(params, &
         'fsi.subiteration.iterate_explicit_terms', &
         this%iterate_explicit, .false.)
    if (params%valid_path('fsi.solid')) then
       call neko_error('case.fluid.fsi.solid no longer exists: the solid ' // &
            'is set in case.solid')
    end if
    if (params%valid_path('fsi.solid_output_every')) then
       call neko_error('case.fluid.fsi.solid_output_every no longer ' // &
            'exists: set case.solid.output_control and output_value')
    end if

    ! Time series file. The name as given, with the csv suffix added if it
    ! is missing.
    call json_get_or_default(params, 'fsi.output_filename', fname, &
         'FSI_flexible_results')
    k = len(fname)
    if (k .lt. 4) then
       fname = fname // '.csv'
    else if (fname(k-3:k) .ne. '.csv') then
       fname = fname // '.csv'
    end if
    call this%results_file%init(fname)
    call this%results_file%set_overwrite(.true.)

    ! The mesh moves, so the pressure operator changes between solves and a
    ! stored projection basis is no longer orthonormal for it.
    if (this%pr_projection_dim .gt. 0 .and. &
         .not. this%pr_projection_reorthogonalize_basis) then
       call neko_error("pnpn_fsi_flexible: a pressure projection space " // &
            "requires pressure_solver.projection_reorthogonalize_basis")
    end if

    ! Mesh extension, with the mesh stiffness of the undeformed fluid mesh
    call this%extension%init(this%ale, this%gs_Xh, params)

    ! Crank-Nicolson mesh for the Newmark solid; the other solid schemes
    ! use the BDF2 mesh update of advance_mesh
    call this%ale%select_scheme('cn', params)

    n = this%dm_Xh%size()
    n_f = this%ale%bc_moving%msk(0)

    allocate(this%wgt(n_f))
    do i = 1, n_f
       this%wgt(i) = this%c_Xh%mult(this%ale%bc_moving%msk(i), 1, 1, 1)
    end do

    ! Surface weights for the interface residual: each node of an interface
    ! facet carries its share of the facet area (reference mesh). A node
    ! shared by several elements has its area spread over its copies.
    allocate(area(n))
    area = 0.0_rp
    associate (bc => this%ale%bc_moving)
      do i = 1, bc%facet_node_msk(0)
         k = bc%facet_node_msk(i)
         idx = nonlinear_index(k, this%Xh%lx, this%Xh%ly, this%Xh%lz)
         area(k) = area(k) + this%c_Xh%get_area(idx(1), idx(2), idx(3), &
              idx(4), bc%facet(i))
      end do
    end associate
    allocate(this%wgt_area(n_f))
    do i = 1, n_f
       this%wgt_area(i) = area(this%ale%bc_moving%msk(i))
    end do
    deallocate(area)
    this%if_area = glsum(this%wgt_area, n_f)

    ! Interface node of each node of the interface facets
    allocate(node_if(n))
    node_if = 0
    do i = 1, n_f
       node_if(this%ale%bc_moving%msk(i)) = i
    end do
    allocate(this%facet_if(this%ale%bc_moving%facet_node_msk(0)))
    do i = 1, size(this%facet_if)
       this%facet_if(i) = node_if(this%ale%bc_moving%facet_node_msk(i))
    end do
    if (any(this%facet_if .eq. 0)) then
       call neko_error('pnpn_fsi_flexible: an interface facet node is ' // &
            'not an interface node')
    end if
    deallocate(node_if)
    allocate(this%nda(n_f, 3), this%vs_p0(n_f, 3))

    allocate(this%r(n_f, 3), this%r_prev(n_f, 3), this%vs(n_f, 3))
    allocate(this%vs_prev(n_f, 3), this%dvg(n_f, 3))
    allocate(this%vs_hist(n_f, 3, 3))
    allocate(this%mr(n_f, 3))
    if (this%imvj) then
       allocate(this%mvj_w(n_f, 3, this%max_subiter * (this%iqn_reuse + 1)))
       allocate(this%mvj_z(n_f, 3, this%max_subiter * (this%iqn_reuse + 1)))
       allocate(this%mvj_step_cols(this%iqn_reuse + 1))
       this%mvj_step_cols = 0
    end if
    allocate(this%iqn_v(n_f, 3, this%max_subiter * (this%iqn_reuse + 1)))
    allocate(this%iqn_w(n_f, 3, this%max_subiter * (this%iqn_reuse + 1)))
    allocate(this%iqn_q(n_f, 3, this%max_subiter * (this%iqn_reuse + 1)))
    allocate(this%iqn_g(this%max_subiter * (this%iqn_reuse + 1), &
         this%max_subiter * (this%iqn_reuse + 1)))
    allocate(this%iqn_step_cols(this%iqn_reuse + 1))
    this%iqn_step_cols = 0
    this%r = 0.0_rp
    this%r_prev = 0.0_rp
    this%vs = 0.0_rp

    call this%vg_x%init(this%dm_Xh, 'fsi_vg_x')
    call this%vg_y%init(this%dm_Xh, 'fsi_vg_y')
    call this%vg_z%init(this%dm_Xh, 'fsi_vg_z')
    call this%s11%init(this%dm_Xh, 'fsi_s11')
    call this%s22%init(this%dm_Xh, 'fsi_s22')
    call this%s33%init(this%dm_Xh, 'fsi_s33')
    call this%s12%init(this%dm_Xh, 'fsi_s12')
    call this%s13%init(this%dm_Xh, 'fsi_s13')
    call this%s23%init(this%dm_Xh, 'fsi_s23')
    call this%u_ref%init(this%dm_Xh, 'u_ref')
    call this%v_ref%init(this%dm_Xh, 'v_ref')
    call this%w_ref%init(this%dm_Xh, 'w_ref')
    call this%p_ref%init(this%dm_Xh, 'p_ref')
    call this%fx_bdf%init(this%dm_Xh, 'fx_bdf')
    call this%fy_bdf%init(this%dm_Xh, 'fy_bdf')
    call this%fz_bdf%init(this%dm_Xh, 'fz_bdf')
    call this%fx_ref%init(this%dm_Xh, 'fx_ref')
    call this%fy_ref%init(this%dm_Xh, 'fy_ref')
    call this%fz_ref%init(this%dm_Xh, 'fz_ref')
    call this%ue_ref%init(this%dm_Xh, 'ue_ref')
    call this%ve_ref%init(this%dm_Xh, 've_ref')
    call this%we_ref%init(this%dm_Xh, 'we_ref')
    do i = 1, 2
       write(log_buf, '(I0)') i
       call this%mesh_x_lag(i)%init(this%dm_Xh, 'fsi_mesh_x_lag' // &
            trim(log_buf))
       call this%mesh_y_lag(i)%init(this%dm_Xh, 'fsi_mesh_y_lag' // &
            trim(log_buf))
       call this%mesh_z_lag(i)%init(this%dm_Xh, 'fsi_mesh_z_lag' // &
            trim(log_buf))
       call this%save_mesh(i)
    end do
    call this%buf_f%init(n_f)

    this%results_name = fname
    call neko_log%end_section()
  end subroutine fluid_flex_init

  !> Couple the scheme to the solid of the case: the interface transfer in
  !! both directions and the checkpoint of the coupled state.
  !! @param solid The solid, already initialised, with the polynomial order
  !! of the fluid.
  subroutine fluid_flex_set_solid(this, solid)
    class(fluid_pnpn_fsi_flex_t), target, intent(inout) :: this
    type(solid_t), target, intent(inout) :: solid
    real(kind=rp), allocatable :: x(:), y(:), z(:)
    character(len=:), allocatable :: header
    character(len=12) :: p_str
    integer :: i, k, n_f

    call neko_log%section("Flexible fluid-structure interaction")
    if (solid%Xh%lx .ne. this%Xh%lx) then
       call neko_error("pnpn_fsi_flexible: fluid and solid need the same " // &
            "polynomial order")
    end if
    this%solid => solid
    if (this%solid%n_if .eq. 0 .and. pe_rank .eq. 0) then
       call neko_log%message("Note: no solid interface nodes on rank 0")
    end if

    ! Solid velocity at the fluid interface nodes
    n_f = this%ale%bc_moving%msk(0)
    allocate(x(n_f), y(n_f), z(n_f))
    do i = 1, n_f
       k = this%ale%bc_moving%msk(i)
       x(i) = this%dm_Xh%x%x(k, 1, 1, 1)
       y(i) = this%dm_Xh%y%x(k, 1, 1, 1)
       z(i) = this%dm_Xh%z%x(k, 1, 1, 1)
    end do
    call this%solid_to_fluid%init(this%solid%dm)
    call this%solid_to_fluid%find_points(x, y, z, n_f)
    deallocate(x, y, z)

    ! Fluid stress at the solid interface facet nodes
    call this%fluid_to_solid%init(this%dm_Xh)
    call this%fluid_to_solid%find_points(this%solid%if_x, this%solid%if_y, &
         this%solid%if_z, this%solid%n_if)
    allocate(this%sig(6, this%solid%n_if))
    call this%buf_s%init(this%solid%n_if)
    if (this%volume_constraint .and. this%prs_dirichlet) then
       call neko_error("pnpn_fsi_flexible: fsi.volume_constraint is for " // &
            "a fluid without a pressure boundary condition (outflow)")
    end if
    ! An incompressible solid cannot change its volume, so the constraint
    ! is not needed for it
    if (.not. this%volume_constraint .and. .not. this%prs_dirichlet .and. &
         .not. this%solid%mat%incompressible) then
       call neko_log%warning("pnpn_fsi_flexible: the fluid has no " // &
            "pressure boundary condition (outflow). Its volume is only " // &
            "kept with fsi.volume_constraint set to true.")
    end if
    if (this%volume_constraint) call this%set_boundary_weights()
    ! Stress of a uniform unit pressure
    allocate(this%sig_p0(6, this%solid%n_if))
    this%sig_p0(1:3, :) = -1.0_rp
    this%sig_p0(4:6, :) = 0.0_rp
    allocate(this%vf(3, this%solid%n_if))

    ! Time series: the displacement of each monitored point of the solid,
    ! then the sub-iteration columns
    header = 'time,'
    do i = 1, this%solid%n_monitor
       write(p_str, '(I0)') i
       header = header // 'disp_x_' // trim(p_str) // ',disp_y_' // &
            trim(p_str) // ',disp_z_' // trim(p_str) // ','
    end do
    header = header // 'sub_iterations,converged,interface_residual,' // &
         'wall_time,fluid_volume,uniform_pressure'
    call this%results_file%set_header(header)
    call this%results_row%init(3 * this%solid%n_monitor + 6)

    call this%chkp_register()

    call this%log_settings()
    call neko_log%end_section()
  end subroutine fluid_flex_set_solid

  !> Register the state of the coupling for checkpointing, next to what
  !! the fluid scheme and the ALE manager register (fluid fields and their
  !! histories, mesh coordinates, mesh velocity, mass matrix history).
  subroutine flex_chkp_register(this)
    class(fluid_pnpn_fsi_flex_t), target, intent(inout) :: this
    type(checkpoint_payload_t), pointer :: payload
    integer(kind=i8) :: n_f, n_f_before, n_f_glb, m
    integer :: maxcol, ierr

    ! Column sets: quasi-Newton V and W, and with iqn_imvj the Jacobian
    ! columns W and Z
    maxcol = this%max_subiter * (this%iqn_reuse + 1)
    m = 9 + 3 * maxcol * merge(4, 2, this%imvj)
    allocate(this%chkp_if(m, this%ale%bc_moving%msk(0)))
    allocate(this%chkp_state(10 + 2 * this%iqn_reuse))
    this%chkp_if = 0.0_rp
    this%chkp_state = 0.0_rp

    ! Position of the interface nodes of this rank among all of them
    n_f = int(this%ale%bc_moving%msk(0), i8)
    n_f_before = 0_i8
    call MPI_Exscan(n_f, n_f_before, 1, MPI_INTEGER8, MPI_SUM, NEKO_COMM, &
         ierr)
    if (pe_rank .eq. 0) n_f_before = 0_i8
    call MPI_Allreduce(n_f, n_f_glb, 1, MPI_INTEGER8, MPI_SUM, NEKO_COMM, &
         ierr)

    payload => this%chkp%add_payload("fsi_flexible")
    ! x^{n-1}; x^n is the mesh of the ALE payload
    call payload%add_field(this%mesh_x_lag(2))
    call payload%add_field(this%mesh_y_lag(2))
    call payload%add_field(this%mesh_z_lag(2))
    call this%solid%register_checkpoint(payload)
    call payload%add_array('interface_history', this%chkp_if, &
         m * n_f_glb, m * n_f_before)
    call payload%add_array('state', this%chkp_state, replicated = .true.)
  end subroutine flex_chkp_register

  !> Copy the counters and the interface histories to their checkpoint
  !! form. Called at the end of every step.
  subroutine flex_chkp_pack(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer :: i, j, c, o, r, maxcol, ncol

    r = this%iqn_reuse + 1
    maxcol = this%max_subiter * r
    ! Entry 1 is not used (it was the solid output counter)
    this%chkp_state(1) = 0.0_rp
    this%chkp_state(2) = real(this%n_hist, kind=rp)
    this%chkp_state(3:5) = this%dt_hist
    this%chkp_state(6) = real(this%iqn_nsteps, kind=rp)
    this%chkp_state(7:6 + r) = real(this%iqn_step_cols, kind=rp)
    if (this%imvj) then
       this%chkp_state(7 + r) = real(this%mvj_nsteps, kind=rp)
       this%chkp_state(8 + r:7 + 2 * r) = real(this%mvj_step_cols, kind=rp)
    end if

    this%chkp_state(8 + 2 * r) = this%p0

    do i = 1, size(this%chkp_if, 2)
       do j = 1, 3
          this%chkp_if(3 * j - 2:3 * j, i) = this%vs_hist(i, :, j)
       end do
    end do
    ncol = sum(this%iqn_step_cols(1:this%iqn_nsteps))
    do j = 1, ncol
       o = 9 + 3 * (j - 1)
       do c = 1, 3
          this%chkp_if(o + c, :) = this%iqn_v(:, c, j)
          this%chkp_if(o + 3 * maxcol + c, :) = this%iqn_w(:, c, j)
       end do
    end do
    if (this%imvj) then
       ncol = sum(this%mvj_step_cols(1:this%mvj_nsteps))
       do j = 1, ncol
          o = 9 + 6 * maxcol + 3 * (j - 1)
          do c = 1, 3
             this%chkp_if(o + c, :) = this%mvj_w(:, c, j)
             this%chkp_if(o + 3 * maxcol + c, :) = this%mvj_z(:, c, j)
          end do
       end do
    end if
  end subroutine flex_chkp_pack

  !> Inverse of chkp_pack, after a checkpoint was read.
  subroutine flex_chkp_unpack(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer :: i, j, c, o, r, maxcol, ncol

    r = this%iqn_reuse + 1
    maxcol = this%max_subiter * r
    this%n_hist = nint(this%chkp_state(2))
    this%dt_hist = this%chkp_state(3:5)
    this%iqn_nsteps = nint(this%chkp_state(6))
    this%iqn_step_cols = nint(this%chkp_state(7:6 + r))
    if (this%imvj) then
       this%mvj_nsteps = nint(this%chkp_state(7 + r))
       this%mvj_step_cols = nint(this%chkp_state(8 + r:7 + 2 * r))
    end if

    this%p0 = this%chkp_state(8 + 2 * r)

    do i = 1, size(this%chkp_if, 2)
       do j = 1, 3
          this%vs_hist(i, :, j) = this%chkp_if(3 * j - 2:3 * j, i)
       end do
    end do
    ncol = sum(this%iqn_step_cols(1:this%iqn_nsteps))
    do j = 1, ncol
       o = 9 + 3 * (j - 1)
       do c = 1, 3
          this%iqn_v(:, c, j) = this%chkp_if(o + c, :)
          this%iqn_w(:, c, j) = this%chkp_if(o + 3 * maxcol + c, :)
       end do
    end do
    if (this%imvj) then
       ncol = sum(this%mvj_step_cols(1:this%mvj_nsteps))
       do j = 1, ncol
          o = 9 + 6 * maxcol + 3 * (j - 1)
          do c = 1, 3
             this%mvj_w(:, c, j) = this%chkp_if(o + c, :)
             this%mvj_z(:, c, j) = this%chkp_if(o + 3 * maxcol + c, :)
          end do
       end do
    end if
  end subroutine flex_chkp_unpack

  !> Continue from a checkpoint. The fluid scheme restores the fluid and
  !! the mesh with its metrics; the checkpoint reader has filled the arrays
  !! registered in chkp_register.
  subroutine fluid_flex_restart(this, chkp)
    class(fluid_pnpn_fsi_flex_t), target, intent(inout) :: this
    type(chkp_t), intent(inout) :: chkp
    integer :: i, k, n

    call this%fluid_pnpn_t%restart(chkp)

    ! x^n is the mesh of the checkpoint; x^{n-1} was read into the host
    ! arrays
    n = this%dm_Xh%size()
    call this%save_mesh(1)
    call this%mesh_x_lag(2)%copy_from(HOST_TO_DEVICE, .false.)
    call this%mesh_y_lag(2)%copy_from(HOST_TO_DEVICE, .false.)
    call this%mesh_z_lag(2)%copy_from(HOST_TO_DEVICE, .true.)

    call this%solid%restart()
    call this%chkp_unpack()

    ! The interface moves with the solid velocity of the last accepted step
    this%vs = this%vs_hist(:, :, 1)
    do i = 1, this%ale%bc_moving%msk(0)
       k = this%ale%bc_moving%msk(i)
       this%vg_x%x(k, 1, 1, 1) = this%vs(i, 1)
       this%vg_y%x(k, 1, 1, 1) = this%vs(i, 2)
       this%vg_z%x(k, 1, 1, 1) = this%vs(i, 3)
    end do

    ! The time series continues in the existing file
    call this%results_file%set_overwrite(.false.)
    call this%results_file%set_header('')
  end subroutine fluid_flex_restart

  !> Weighted inner product of two interface vectors, each interface node
  !! counted once.
  function flex_interface_dot(this, a, b) result(res)
    class(fluid_pnpn_fsi_flex_t), intent(in) :: this
    real(kind=rp), intent(in) :: a(:, :), b(:, :)
    real(kind=rp) :: res
    integer :: n_f

    n_f = size(this%wgt)
    res = glsc3(a(:, 1), b(:, 1), this%wgt, n_f) + &
         glsc3(a(:, 2), b(:, 2), this%wgt, n_f) + &
         glsc3(a(:, 3), b(:, 3), this%wgt, n_f)
  end function flex_interface_dot

  !> Surface-weighted RMS of the magnitude of an interface vector over the
  !! wetted surface: sqrt(int |a|^2 dS / int dS).
  function flex_interface_rms(this, a) result(res)
    class(fluid_pnpn_fsi_flex_t), intent(in) :: this
    real(kind=rp), intent(in) :: a(:, :)
    real(kind=rp) :: res
    integer :: n_f

    n_f = size(this%wgt_area)
    res = sqrt((glsc3(a(:, 1), a(:, 1), this%wgt_area, n_f) + &
         glsc3(a(:, 2), a(:, 2), this%wgt_area, n_f) + &
         glsc3(a(:, 3), a(:, 3), this%wgt_area, n_f)) / this%if_area)
  end function flex_interface_rms

  !> Net flux of the fluid velocity out of the fluid through the
  !! boundaries other than the interface, int u . n dS. These boundaries do
  !! not move, so their normals and surface weights are the ones of
  !! set_boundary_weights.
  function flex_boundary_flux(this) result(res)
    class(fluid_pnpn_fsi_flex_t), intent(in) :: this
    real(kind=rp) :: res
    integer :: n

    n = this%dm_Xh%size()
    res = field_glsc2(this%u, this%bdry_nda(1), n) + &
         field_glsc2(this%v, this%bdry_nda(2), n) + &
         field_glsc2(this%w, this%bdry_nda(3), n)
  end function flex_boundary_flux

  !> Outward normal times surface weight at the nodes of the fluid
  !! boundaries other than the interface, zero elsewhere, in bdry_nda. A
  !! node on the edge between the interface and another boundary keeps the
  !! part of the other boundary.
  subroutine flex_set_boundary_weights(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer :: z, i, c, e, f, k, lx, idx(4)
    real(kind=rp) :: nda(3)

    lx = this%Xh%lx
    do c = 1, 3
       call this%bdry_nda(c)%init(this%dm_Xh, 'fsi_bdry_nda')
       this%bdry_nda(c)%x = 0.0_rp
    end do
    do z = 1, size(this%msh%labeled_zones)
       do i = 1, this%msh%labeled_zones(z)%size
          f = this%msh%labeled_zones(z)%facet_el(i)%x(1)
          e = this%msh%labeled_zones(z)%facet_el(i)%x(2)
          call add_facet(f, e, 1.0_rp)
       end do
    end do
    ! Without the interface facets
    associate (bc => this%ale%bc_moving)
      do i = 1, size(this%facet_if)
         k = bc%facet_node_msk(i)
         idx = nonlinear_index(k, lx, lx, lx)
         nda = this%c_Xh%get_normal(idx(1), idx(2), idx(3), idx(4), &
              bc%facet(i)) * this%c_Xh%get_area(idx(1), idx(2), idx(3), &
              idx(4), bc%facet(i))
         do c = 1, 3
            this%bdry_nda(c)%x(k, 1, 1, 1) = &
                 this%bdry_nda(c)%x(k, 1, 1, 1) - nda(c)
         end do
      end do
    end associate
    do c = 1, 3
       call this%bdry_nda(c)%copy_from(HOST_TO_DEVICE, c .eq. 3)
    end do

  contains

    !> Add `sgn` times normal times surface weight of the nodes of facet
    !! `f` of element `e`.
    subroutine add_facet(f, e, sgn)
      integer, intent(in) :: f, e
      real(kind=rp), intent(in) :: sgn
      integer :: lo(3), hi(3), i1, i2, i3
      real(kind=rp) :: nda(3)

      lo = 1
      hi = lx
      ! Facets 1, 2: first index 1, lx; 3, 4: second; 5, 6: third
      lo((f + 1) / 2) = merge(1, lx, mod(f, 2) .eq. 1)
      hi((f + 1) / 2) = lo((f + 1) / 2)
      do i3 = lo(3), hi(3)
         do i2 = lo(2), hi(2)
            do i1 = lo(1), hi(1)
               nda = this%c_Xh%get_normal(i1, i2, i3, e, f) * &
                    this%c_Xh%get_area(i1, i2, i3, e, f)
               this%bdry_nda(1)%x(i1, i2, i3, e) = &
                    this%bdry_nda(1)%x(i1, i2, i3, e) + sgn * nda(1)
               this%bdry_nda(2)%x(i1, i2, i3, e) = &
                    this%bdry_nda(2)%x(i1, i2, i3, e) + sgn * nda(2)
               this%bdry_nda(3)%x(i1, i2, i3, e) = &
                    this%bdry_nda(3)%x(i1, i2, i3, e) + sgn * nda(3)
            end do
         end do
      end do
    end subroutine add_facet
  end subroutine flex_set_boundary_weights

  !> Outward normal of the fluid times the surface weight at the interface
  !! nodes of the trial mesh, in nda.
  !! @note Device port: read on the host, the coefficients keep the normals
  !! and the surface weights current there.
  subroutine flex_interface_normals(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    real(kind=rp) :: nrm(3), area
    integer :: i, k, m, idx(4)

    this%nda = 0.0_rp
    associate (bc => this%ale%bc_moving)
      do i = 1, size(this%facet_if)
         k = bc%facet_node_msk(i)
         m = this%facet_if(i)
         idx = nonlinear_index(k, this%Xh%lx, this%Xh%ly, this%Xh%lz)
         nrm = this%c_Xh%get_normal(idx(1), idx(2), idx(3), idx(4), &
              bc%facet(i))
         area = this%c_Xh%get_area(idx(1), idx(2), idx(3), idx(4), &
              bc%facet(i))
         this%nda(m, :) = this%nda(m, :) + area * nrm
      end do
    end associate
  end subroutine flex_interface_normals

  !> Start of a time step with the Robin condition: the solid under the
  !! load of the accepted fluid state gives the first interface velocity,
  !! and the pressure of that load is the reference of the Robin condition.
  !! @details So the interface velocity given to the fluid is always the
  !! answer of the solid to the reference pressure, and both come from the
  !! accepted fluid state: nothing else is kept between the steps.
  !! @param time Time state of the step.
  subroutine flex_robin_start(this, time)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    type(time_state_t), intent(in) :: time
    character(len=LOG_SIZE) :: log_buf
    integer :: i, k

    call this%transfer_stress()
    call this%solid%solve_trial(real(time%dt, kind=rp))
    call this%transfer_velocity()
    if (this%volume_constraint) then
       ! The first interface velocity without net flux, on the accepted mesh
       call this%interface_normals()
       call this%constrain_volume(time, .true.)
    end if
    do i = 1, this%ale%bc_moving%msk(0)
       k = this%ale%bc_moving%msk(i)
       this%vg_x%x(k, 1, 1, 1) = this%vs(i, 1)
       this%vg_y%x(k, 1, 1, 1) = this%vs(i, 2)
       this%vg_z%x(k, 1, 1, 1) = this%vs(i, 3)
    end do
    call this%interface_pressure(this%rn_p)
    write(log_buf, '(A,I0,A,I0)') 'Robin start: solid under the accepted ' // &
         'load, Newton ', this%solid%last_newton_iter, &
         trim(merge(', MINRES ', ', CG     ', &
         this%solid%mat%incompressible)), this%solid%last_ksp_iter
    call neko_log%message(log_buf)
  end subroutine flex_robin_start

  !> Fluid pressure at the fluid interface nodes, on the host.
  subroutine flex_interface_pressure(this, vals)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    real(kind=rp), intent(out) :: vals(:)
    integer :: n_f

    n_f = this%ale%bc_moving%msk(0)
    if (n_f .eq. 0) return
    call field_masked_gather_copy_0(this%buf_f%x, this%p, &
         this%ale%bc_moving%msk, this%dm_Xh%size(), n_f)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_memcpy(this%buf_f%x, this%buf_f%x_d, n_f, &
            DEVICE_TO_HOST, .true.)
    end if
    vals = this%buf_f%x(1:n_f)
  end subroutine flex_interface_pressure

  !> Robin condition of the fluid on the interface, applied to the
  !! pressure of the fluid solve of this sub-iteration.
  !! @details The fluid was solved with the interface velocity
  !! \f$ v \f$, the answer of the solid to the reference pressure
  !! \f$ p_r \f$. Its pressure \f$ p \f$ multiplies an error of
  !! \f$ v \f$ by the inertia of all the fluid that the interface
  !! displaces, which in a long channel with an outflow is far more than
  !! the solid answers. With the compliant wall the fluid has the normal
  !! interface velocity \f$ v_n + (p + \phi - p_r) / Z_s \f$ instead,
  !! and the pressure change \f$ \phi \f$ that goes with it is the
  !! solution of added_mass_model for the normal velocity
  !! \f$ (p - p_r) / Z_s \f$. \f$ \phi \f$ is added to the fluid
  !! pressure, which loads the solid and is the next reference. When the
  !! solid velocity no longer changes and the velocity change
  !! \f$ (p + \phi - p_r) / Z_s \f$ of the condition vanishes,
  !! \f$ \phi \f$ is zero and the fluid and the solid are those of the
  !! Dirichlet-Neumann coupling.
  subroutine flex_robin_correct(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer :: n_f

    n_f = this%ale%bc_moving%msk(0)
    if (.not. this%am_fresh) call this%added_mass_impedance()
    call this%interface_pressure(this%rn_dv(:, 1))
    this%rn_dv(:, 1) = (this%rn_dv(:, 1) - this%rn_p) / this%am_zs
    ! The model starts from zero and leaves zero if there is nothing to do
    call field_rzero(this%am_phi)
    call this%added_mass_model(this%dvg, this%rn_dv(:, 1))
    call field_add2(this%p, this%am_phi, this%dm_Xh%size())
    call this%interface_pressure(this%rn_p)
    this%rn_corr = this%interface_rms(this%rn_dv)
  end subroutine flex_robin_correct

  !> Set the uniform pressure p0 so that the fluid volume can follow the
  !! trial velocity of the solid: its net flux through the interface of
  !! the trial mesh balances the net flux of the fluid velocity through
  !! the other boundaries (zero for walls and periodic boundaries, the
  !! prescribed inflow otherwise). The solid is brought to that pressure.
  !! @details Called after the solid was solved under the fluid load with
  !! the previous p0. The flux is linear in p0 through the response of the
  !! solid to a uniform unit pressure, which is solved once per time step
  !! with the tangent of the solid. The load and the trial displacement of
  !! the solid are moved along that response and the solid is solved again
  !! from there, so its trial state satisfies the solid equations with the
  !! new p0. The Newton and CG iterations of both solves are added up.
  !! @param time Time state of the step.
  !! @param first First sub-iteration of the time step: take the flux
  !! through the other boundaries from the fluid velocity, which holds
  !! their boundary values of this step, and solve the unit pressure
  !! response.
  !! @note Device port: the normals and the surface weights of the
  !! interface are read on the host (the coefficients keep them current
  !! there), the interface vectors are on the host as for the quasi-Newton
  !! method, see iqn_update. The flux through the other boundaries and the
  !! solid response run on the device.
  subroutine flex_constrain_volume(this, time, first)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    type(time_state_t), intent(in) :: time
    logical, intent(in) :: first
    real(kind=rp) :: dp0, res_start, flux(2)
    integer :: newton_iter, ksp_iter, ierr
    character(len=LOG_SIZE) :: log_buf

    if (first) then
       this%flux_bdry = this%boundary_flux()
       call this%solid%solve_load_response(this%sig_p0, ksp_iter)
       call interface_evaluate(this%solid_to_fluid, this%vs_p0(:, 1), &
            this%solid%zl(1), this%buf_f)
       call interface_evaluate(this%solid_to_fluid, this%vs_p0(:, 2), &
            this%solid%zl(2), this%buf_f)
       call interface_evaluate(this%solid_to_fluid, this%vs_p0(:, 3), &
            this%solid%zl(3), this%buf_f)
       this%vs_p0 = this%vs_p0 * &
            this%solid%velocity_per_displacement(real(time%dt, kind=rp))
       write(log_buf, '(A,I0)') 'Uniform pressure response of the solid, ' // &
            'CG iterations: ', ksp_iter
       call neko_log%message(log_buf)
    end if

    ! Flux of the solid velocity and of its change per unit of p0 through
    ! the interface, in one reduction
    flux(1) = sum(this%vs * this%nda)
    flux(2) = sum(this%vs_p0 * this%nda)
    call MPI_Allreduce(MPI_IN_PLACE, flux, 2, MPI_REAL_PRECISION, MPI_SUM, &
         NEKO_COMM, ierr)
    if (flux(2) .eq. 0.0_rp) then
       call neko_error('pnpn_fsi_flexible: a uniform pressure does not ' // &
            'change the fluid volume')
    end if
    this%flux_p0 = flux(2)
    this%flux_start = (flux(1) + this%flux_bdry) / this%if_area
    dp0 = -(flux(1) + this%flux_bdry) / flux(2)
    this%p0 = this%p0 + dp0

    newton_iter = this%solid%last_newton_iter
    ksp_iter = this%solid%last_ksp_iter
    res_start = this%solid%last_res_start
    call this%solid%add_load_response(dp0)
    call this%solid%solve_trial(real(time%dt, kind=rp))
    call this%transfer_velocity()
    this%solid%last_newton_iter = this%solid%last_newton_iter + newton_iter
    this%solid%last_ksp_iter = this%solid%last_ksp_iter + ksp_iter
    this%solid%last_res_start = res_start

    flux(1) = sum(this%vs * this%nda)
    call MPI_Allreduce(MPI_IN_PLACE, flux, 1, MPI_REAL_PRECISION, MPI_SUM, &
         NEKO_COMM, ierr)
    this%flux_final = (flux(1) + this%flux_bdry) / this%if_area
  end subroutine flex_constrain_volume

  !> Remove the net flux of the interface velocity iterate through the
  !! boundary of the enclosed fluid.
  !! @details The incompressible fluid cannot take up a net flux. The
  !! pressure answers the flux \f$ F \f$ of the iterate with a level on the
  !! interface of the order \f$ (H / \Delta t) F / A \f$ (\f$ H \f$ the
  !! extent of the fluid, \f$ A \f$ the interface area), which the solid
  !! turns into a net flux of its own that is far larger than
  !! \f$ F \f$. The solid velocity is free of net flux after
  !! constrain_volume, the update of the iterate is not, so the iterate
  !! is corrected in the same direction as the solid velocity: the
  !! response of the solid to a uniform pressure. The converged state has
  !! no net flux and is not changed.
  !! @note Uses the area weighted normals and the uniform pressure response
  !! that constrain_volume left for this pass.
  subroutine flex_remove_iterate_flux(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    real(kind=rp) :: flux, beta
    integer :: i, k, ierr

    flux = 0.0_rp
    do i = 1, this%ale%bc_moving%msk(0)
       k = this%ale%bc_moving%msk(i)
       flux = flux + this%vg_x%x(k, 1, 1, 1) * this%nda(i, 1) + &
            this%vg_y%x(k, 1, 1, 1) * this%nda(i, 2) + &
            this%vg_z%x(k, 1, 1, 1) * this%nda(i, 3)
    end do
    call MPI_Allreduce(MPI_IN_PLACE, flux, 1, MPI_REAL_PRECISION, MPI_SUM, &
         NEKO_COMM, ierr)
    beta = (flux + this%flux_bdry) / this%flux_p0
    do i = 1, this%ale%bc_moving%msk(0)
       k = this%ale%bc_moving%msk(i)
       this%vg_x%x(k, 1, 1, 1) = this%vg_x%x(k, 1, 1, 1) - &
            beta * this%vs_p0(i, 1)
       this%vg_y%x(k, 1, 1, 1) = this%vg_y%x(k, 1, 1, 1) - &
            beta * this%vs_p0(i, 2)
       this%vg_z%x(k, 1, 1, 1) = this%vg_z%x(k, 1, 1, 1) - &
            beta * this%vs_p0(i, 3)
    end do
  end subroutine flex_remove_iterate_flux

  !> IQN-ILS update of the interface velocity iterate.
  !! @details With V and W the differences of the residual and of the solid
  !! velocity over the sub-iterations, find the c that minimises |r + V c|
  !! and set dv = r + W c, so that the new iterate is vs + W c. The
  !! least-squares problem is solved by the QR factorisation of V, newest
  !! column first. A column that is nearly linearly dependent on newer ones
  !! is left out, see iqn_filter. The factor R is computed from the dot
  !! products of the columns, G = V^T V = R^T R, which are kept between the
  !! sub-iterations and the time steps: an update costs the dot products of
  !! the new columns with all columns and of all columns with the residual,
  !! and Q is never formed. The filter bounds the condition of the kept
  !! columns, so that R from G is accurate.
  !! @param ncol Number of columns in V and W.
  !! @note Device port: the quasi-Newton method (this routine, mvj_apply,
  !! mvj_end_step, iqn_end_step and interface_dot) runs on the host in a
  !! device build. It works on interface vectors only (interface nodes
  !! times three), with two dot products per column and update.
  subroutine flex_iqn_update(this, ncol)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer, intent(in) :: ncol
    real(kind=rp) :: rmat(ncol, ncol), c(ncol), y(ncol), qnorm2
    logical :: keep(ncol)
    integer :: i, j, l

    ! Dot products with the columns that are new since the last update
    do j = this%iqn_ng + 1, ncol
       do i = 1, j
          this%iqn_g(i, j) = this%interface_dot(this%iqn_v(:, :, i), &
               this%iqn_v(:, :, j))
          this%iqn_g(j, i) = this%iqn_g(i, j)
       end do
    end do
    this%iqn_ng = ncol

    ! R of the Gram-Schmidt factorisation, newest column first:
    ! rmat(i, j) = q_i . v_j for the kept columns i > j
    rmat = 0.0_rp
    do j = ncol, 1, -1
       qnorm2 = this%iqn_g(j, j)
       do i = ncol, j + 1, -1
          if (.not. keep(i)) cycle
          rmat(i, j) = this%iqn_g(i, j)
          do l = ncol, i + 1, -1
             rmat(i, j) = rmat(i, j) - rmat(l, i) * rmat(l, j)
          end do
          rmat(i, j) = rmat(i, j) / rmat(i, i)
          qnorm2 = qnorm2 - rmat(i, j)**2
       end do
       keep(j) = qnorm2 .gt. this%iqn_filter**2 * this%iqn_g(j, j)
       if (keep(j)) rmat(j, j) = sqrt(qnorm2)
    end do

    ! y = Q^T r from V^T r, newest column first, then R c = -y. Column j
    ! depends on the newer columns i > j only, so the substitution starts
    ! at the oldest kept column.
    this%iqn_nused = count(keep)
    this%iqn_nstored = ncol

    y = 0.0_rp
    do j = ncol, 1, -1
       if (.not. keep(j)) cycle
       y(j) = this%interface_dot(this%iqn_v(:, :, j), this%r)
       do l = ncol, j + 1, -1
          y(j) = y(j) - rmat(l, j) * y(l)
       end do
       y(j) = y(j) / rmat(j, j)
    end do
    c = 0.0_rp
    do j = 1, ncol
       if (.not. keep(j)) cycle
       c(j) = -y(j)
       do i = 1, j - 1
          c(j) = c(j) - rmat(j, i) * c(i)
       end do
       c(j) = c(j) / rmat(j, j)
    end do

    if (this%am_model) then
       ! The part of the residual that the columns do not explain goes
       ! through the added-mass model; the columns keep their measured
       ! change of the iterate, w - v.
       this%dvg = this%r
       do j = 1, ncol
          this%dvg = this%dvg + c(j) * this%iqn_v(:, :, j)
       end do
       call this%added_mass_model(this%dvg)
       do j = 1, ncol
          this%dvg = this%dvg + c(j) * (this%iqn_w(:, :, j) - &
               this%iqn_v(:, :, j))
       end do
    else
       this%dvg = this%r
       do j = 1, ncol
          this%dvg = this%dvg + c(j) * this%iqn_w(:, :, j)
       end do
    end if
  end subroutine flex_iqn_update

  !> Solid impedance at the fluid interface nodes for the added-mass
  !! model: from the solid, or the given value.
  subroutine flex_added_mass_impedance(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    character(len=LOG_SIZE) :: log_buf
    integer :: n_f, ksp_iter

    n_f = size(this%am_zs)
    if (this%am_auto) then
       call this%solid%interface_impedance(this%am_dt)
       call interface_evaluate(this%solid_to_fluid, this%am_zs, &
            this%solid%imp, this%buf_f)
    else if (this%am_response) then
       ! The inverse of the compliance; a node that does not give way
       ! (fixed boundary of the solid) gets the largest number
       ! With the volume constraint the response of the solid to a
       ! uniform pressure was solved in this step by constrain_volume
       call this%solid%interface_compliance(this%am_dt, &
            .not. this%volume_constraint, ksp_iter)
       call interface_evaluate(this%solid_to_fluid, this%am_zs, &
            this%solid%imp, this%buf_f)
       this%am_zs = 1.0_rp / max(this%am_zs, tiny(1.0_rp))
       if (.not. this%volume_constraint) then
          write(log_buf, '(A,I0)') 'Uniform pressure response of the ' // &
               'solid, CG iterations: ', ksp_iter
          call neko_log%message(log_buf)
       end if
    else
       this%am_zs = this%am_zs_value
    end if
    if (glmin(this%am_zs, n_f) .le. 0.0_rp) then
       call neko_error('pnpn_fsi_flexible: added-mass model with a ' // &
            'non-positive solid impedance')
    end if
    write(log_buf, '(A,ES11.4,A,ES11.4)') &
         'Added mass  | solid impedance min ', glmin(this%am_zs, n_f), &
         '   max ', glmax(this%am_zs, n_f)
    call neko_log%message(log_buf)
    this%am_fresh = .true.
  end subroutine flex_added_mass_impedance

  !> Added-mass model of the interface map: replaces an interface residual
  !! x by the change of the iterate that removes it in the model.
  !! @details In the model the solid answers a pressure change
  !! \f$ \phi \f$ with the normal velocity \f$ \phi / Z_s \f$ (local
  !! impedance \f$ Z_s \f$) and the fluid answers a change of the normal
  !! interface velocity with the pressure of its added mass. This gives one
  !! Poisson problem with a Robin term on the interface \f$ \Gamma \f$,
  !! \f[ \int \frac{1}{\rho} \nabla \phi \cdot \nabla q +
  !!     \frac{b_0}{\Delta t} \int_\Gamma \frac{\phi q}{Z_s} =
  !!     -\frac{b_0}{\Delta t} \int_\Gamma (x \cdot n) q, \f]
  !! and \f$ x \leftarrow x + (\phi / Z_s) n \f$. The Robin term is a
  !! mass term at the interface nodes (h2), so the operator and the
  !! preconditioner are the ones of the pressure with other coefficients.
  !! The model only steers the iteration; the converged state does not
  !! depend on it.
  !! @param x Interface vector at the moving boundary nodes.
  !! @param xn If present, a normal velocity at the moving boundary nodes
  !! that is taken, and changed, in place of x, which is then not used.
  !! @note Device port: the sums over the interface facets run on the host
  !! and read the facet areas and normals there. Only vectors of the size
  !! of the interface go to the device (five per call) and come back
  !! (four); the fields are filled, summed and solved on the device.
  subroutine flex_added_mass_model(this, x, xn)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    real(kind=rp), intent(inout) :: x(:, :)
    real(kind=rp), intent(inout), optional :: xn(:)
    real(kind=rp) :: bddt, a, nrm(3), bnorm
    real(kind=rp) :: b_if(size(x, 1)), h2_if(size(x, 1)), phi_if(size(x, 1))
    real(kind=rp) :: n_if(size(x, 1), 3)
    integer :: n, n_f, i, m, k, c, lx, idx(4)

    if (.not. this%am_fresh) call this%added_mass_impedance()

    n = this%dm_Xh%size()
    n_f = this%ale%bc_moving%msk(0)
    lx = this%Xh%lx
    bddt = this%ext_bdf%diffusion_coeffs%x(1) / this%am_dt

    ! Sums over the interface facets of each interface node
    b_if = 0.0_rp
    h2_if = 0.0_rp
    n_if = 0.0_rp
    associate (bc => this%ale%bc_moving)
      do i = 1, size(this%facet_if)
         k = bc%facet_node_msk(i)
         m = this%facet_if(i)
         idx = nonlinear_index(k, lx, lx, lx)
         a = this%c_Xh%get_area(idx(1), idx(2), idx(3), idx(4), bc%facet(i))
         nrm = this%c_Xh%get_normal(idx(1), idx(2), idx(3), idx(4), &
              bc%facet(i))
         if (present(xn)) then
            b_if(m) = b_if(m) - bddt * a * xn(m)
         else
            b_if(m) = b_if(m) - bddt * a * dot_product(nrm, x(m, :))
         end if
         h2_if(m) = h2_if(m) + bddt * a / this%am_zs(m)
         n_if(m, :) = n_if(m, :) + a * nrm
      end do
    end associate

    ! Coefficients of the model: h1 = 1 / rho, and the Robin term as the
    ! mass term h2 = (bd / (dt Z_s)) area / B on the interface nodes
    call scatter(this%am_n(1), h2_if)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_invcol2(this%am_n(1)%x_d, this%c_Xh%B_d, n)
       call device_copy(this%c_Xh%h2_d, this%am_n(1)%x_d, n)
       call device_cfill(this%c_Xh%h1_d, 1.0_rp / this%rho%x(1, 1, 1, 1), n)
    else
       call invcol2(this%am_n(1)%x, this%c_Xh%B, n)
       call copy(this%c_Xh%h2, this%am_n(1)%x, n)
       call cfill(this%c_Xh%h1, 1.0_rp / this%rho%x(1, 1, 1, 1), n)
    end if
    this%c_Xh%ifh2 = .true.

    call scatter(this%am_b, b_if)
    do c = 1, 3
       call scatter(this%am_n(c), n_if(:, c))
    end do
    call this%gs_Xh%op(this%am_b, GS_OP_ADD)
    do c = 1, 3
       call this%gs_Xh%op(this%am_n(c), GS_OP_ADD)
    end do
    call this%bcs_prs_projector%apply(this%am_b%x, n)
    if (NEKO_BCKND_DEVICE .eq. 1) then
       bnorm = sqrt(device_glsc3(this%am_b%x_d, this%c_Xh%mult_d, &
            this%am_b%x_d, n))
    else
       bnorm = sqrt(glsc3(this%am_b%x, this%c_Xh%mult, this%am_b%x, n))
    end if
    ! Nothing normal to the interface in x
    if (bnorm .eq. 0.0_rp) return

    ! Built at the first use, with the coefficients of the model. The
    ! preconditioner reads them on the host when it is built.
    if (.not. allocated(this%am_pc)) then
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_memcpy(this%c_Xh%h1, this%c_Xh%h1_d, n, &
               DEVICE_TO_HOST, .false.)
          call device_memcpy(this%c_Xh%h2, this%c_Xh%h2_d, n, &
               DEVICE_TO_HOST, .true.)
       end if
       call this%precon_factory_(this%am_pc, this%am_ksp, this%c_Xh, &
            this%bcs_prs, this%am_pc_type, this%am_pc_params)
    end if
    call this%am_pc%update()

    ! The solvers measure the residual in the norm sqrt(r.r / volume)
    this%am_ksp%abs_tol = this%am_tol * bnorm / sqrt(this%c_Xh%volume)
    this%am_mon = this%am_ksp%solve(this%Ax_prs, this%am_phi, this%am_b%x, &
         n, this%c_Xh, this%bcs_prs_projector, this%gs_Xh, this%am_max_iter)
    this%am_mon%name = 'Added mass'

    call gather(phi_if, this%am_phi)
    if (present(xn)) then
       xn = xn + phi_if / this%am_zs
       return
    end if
    do c = 1, 3
       call gather(n_if(:, c), this%am_n(c))
    end do
    do i = 1, n_f
       x(i, :) = x(i, :) + phi_if(i) / this%am_zs(i) * &
            n_if(i, :) / norm2(n_if(i, :))
    end do

  contains

    !> Set a field to the given values on the interface nodes and to zero
    !! elsewhere.
    subroutine scatter(f, vals)
      type(field_t), intent(inout) :: f
      real(kind=rp), intent(in) :: vals(:)

      call field_rzero(f)
      if (n_f .eq. 0) return
      this%buf_f%x(1:n_f) = vals
      if (NEKO_BCKND_DEVICE .eq. 1) then
         call device_memcpy(this%buf_f%x, this%buf_f%x_d, n_f, &
              HOST_TO_DEVICE, .true.)
      end if
      call field_masked_scatter_copy_0(f, this%buf_f%x, &
           this%ale%bc_moving%msk, n, n_f)
    end subroutine scatter

    !> Values of a field on the interface nodes.
    subroutine gather(vals, f)
      real(kind=rp), intent(out) :: vals(:)
      type(field_t), intent(inout) :: f

      if (n_f .eq. 0) return
      call field_masked_gather_copy_0(this%buf_f%x, f, &
           this%ale%bc_moving%msk, n, n_f)
      if (NEKO_BCKND_DEVICE .eq. 1) then
         call device_memcpy(this%buf_f%x, this%buf_f%x_d, n_f, &
              DEVICE_TO_HOST, .true.)
      end if
      vals = this%buf_f%x(1:n_f)
    end subroutine gather
  end subroutine flex_added_mass_model

  !> QR factorisation of the residual differences V by modified
  !! Gram-Schmidt, from the newest column (ncol) to the oldest. A column
  !! that is nearly linearly dependent on newer ones is left out.
  !! @param ncol Number of columns.
  !! @param rmat Triangular factor, rmat(i, j) for the newer columns i > j.
  !! @param keep Columns that are kept.
  subroutine flex_iqn_qr(this, ncol, rmat, keep)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer, intent(in) :: ncol
    real(kind=rp), intent(out) :: rmat(ncol, ncol)
    logical, intent(out) :: keep(ncol)
    real(kind=rp) :: vnorm, qnorm
    integer :: i, j

    rmat = 0.0_rp
    do j = ncol, 1, -1
       this%iqn_q(:, :, j) = this%iqn_v(:, :, j)
       vnorm = sqrt(this%interface_dot(this%iqn_q(:, :, j), &
            this%iqn_q(:, :, j)))
       do i = ncol, j + 1, -1
          if (.not. keep(i)) cycle
          rmat(i, j) = this%interface_dot(this%iqn_q(:, :, i), &
               this%iqn_q(:, :, j))
          this%iqn_q(:, :, j) = this%iqn_q(:, :, j) - &
               rmat(i, j) * this%iqn_q(:, :, i)
       end do
       qnorm = sqrt(this%interface_dot(this%iqn_q(:, :, j), &
            this%iqn_q(:, :, j)))
       keep(j) = qnorm .gt. this%iqn_filter * vnorm
       if (keep(j)) then
          rmat(j, j) = qnorm
          this%iqn_q(:, :, j) = this%iqn_q(:, :, j) / qnorm
       end if
    end do
  end subroutine flex_iqn_qr

  !> Product of the multi-vector Jacobian of the previous steps with an
  !! interface vector, M y = sum_j w_j (z_j, y).
  subroutine flex_mvj_apply(this, y, my)
    class(fluid_pnpn_fsi_flex_t), intent(in) :: this
    real(kind=rp), intent(in) :: y(:, :)
    real(kind=rp), intent(out) :: my(:, :)
    integer :: j

    my = 0.0_rp
    do j = 1, sum(this%mvj_step_cols(1:this%mvj_nsteps))
       my = my + this%interface_dot(this%mvj_z(:, :, j), y) * &
            this%mvj_w(:, :, j)
    end do
  end subroutine flex_mvj_apply

  !> Multi-vector update: add the columns of this step to the Jacobian,
  !! M = M_prev + (W - M_prev V) V^+, and drop the oldest step if there is
  !! one too many. The rows of V^+ follow from the QR factors of V.
  !! @param ncol Number of columns of this step.
  subroutine flex_mvj_end_step(this, ncol)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer, intent(in) :: ncol
    real(kind=rp) :: rmat(ncol, ncol)
    logical :: keep(ncol)
    integer :: i, j, n0, nnew, ndrop, nall

    ! The columns start anew in the next step
    this%iqn_ng = 0
    if (this%iqn_reuse .eq. 0) return

    call this%iqn_qr(ncol, rmat, keep)
    ! Row j of V^+, stored in place of q_j
    do j = 1, ncol
       if (.not. keep(j)) cycle
       do i = 1, j - 1
          if (.not. keep(i)) cycle
          this%iqn_q(:, :, j) = this%iqn_q(:, :, j) - &
               rmat(j, i) * this%iqn_q(:, :, i)
       end do
       this%iqn_q(:, :, j) = this%iqn_q(:, :, j) / rmat(j, j)
    end do

    n0 = sum(this%mvj_step_cols(1:this%mvj_nsteps))
    nnew = 0
    do j = 1, ncol
       if (.not. keep(j)) cycle
       nnew = nnew + 1
       this%mvj_w(:, :, n0 + nnew) = this%iqn_w(:, :, j)
       this%mvj_z(:, :, n0 + nnew) = this%iqn_q(:, :, j)
    end do
    this%mvj_nsteps = this%mvj_nsteps + 1
    this%mvj_step_cols(this%mvj_nsteps) = nnew

    if (this%mvj_nsteps .gt. this%iqn_reuse) then
       nall = n0 + nnew
       ndrop = this%mvj_step_cols(1)
       this%mvj_w(:, :, 1:nall - ndrop) = this%mvj_w(:, :, ndrop + 1:nall)
       this%mvj_z(:, :, 1:nall - ndrop) = this%mvj_z(:, :, ndrop + 1:nall)
       this%mvj_step_cols(1:this%mvj_nsteps - 1) = &
            this%mvj_step_cols(2:this%mvj_nsteps)
       this%mvj_nsteps = this%mvj_nsteps - 1
    end if
  end subroutine flex_mvj_end_step

  !> Keep the columns of the last iqn_reuse time steps for the next step.
  !! @param ncol Number of columns at the end of the step.
  subroutine flex_iqn_end_step(this, ncol)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer, intent(in) :: ncol
    integer :: ndrop, nkeep

    ! The columns of this step join the kept ones
    this%iqn_nsteps = this%iqn_nsteps + 1
    this%iqn_step_cols(this%iqn_nsteps) = ncol - &
         sum(this%iqn_step_cols(1:this%iqn_nsteps - 1))

    ! Drop the oldest step if there is one too many
    if (this%iqn_nsteps .gt. this%iqn_reuse) then
       ndrop = this%iqn_step_cols(1)
       nkeep = ncol - ndrop
       this%iqn_v(:, :, 1:nkeep) = this%iqn_v(:, :, ndrop + 1:ncol)
       this%iqn_w(:, :, 1:nkeep) = this%iqn_w(:, :, ndrop + 1:ncol)
       this%iqn_g(1:nkeep, 1:nkeep) = this%iqn_g(ndrop + 1:ncol, &
            ndrop + 1:ncol)
       this%iqn_ng = max(this%iqn_ng - ndrop, 0)
       this%iqn_step_cols(1:this%iqn_nsteps - 1) = &
            this%iqn_step_cols(2:this%iqn_nsteps)
       this%iqn_nsteps = this%iqn_nsteps - 1
    end if
  end subroutine flex_iqn_end_step

  !> Mesh velocity from the current interface velocity iterate.
  subroutine flex_solve_mesh_velocity(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this

    call this%push_interface_velocity()
    call this%extension%solve(this%ale%wm_x, this%ale%wm_y, this%ale%wm_z, &
         this%vg_x, this%vg_y, this%vg_z, this%ale)
  end subroutine flex_solve_mesh_velocity

  !> Give the explicit mesh extension the time scheme of the mesh of this
  !! step, \f$ x^{n+1} = x_h + c_0 w^{n+1} \f$: xh is where `advance_mesh`
  !! puts the mesh for a zero mesh velocity.
  !! @note Leaves the mesh at xh and the mesh velocity zero. Both are set
  !! again by the first sub-iteration: the explicit extension does not
  !! start from the previous mesh velocity.
  subroutine flex_set_extension_base(this, time)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    type(time_state_t), intent(in) :: time
    real(kind=rp) :: beta(0:2), c0

    if (this%solid%bdf_kinematics) then
       beta = this%solid%bdf_coeffs(real(time%dt, kind=rp))
       c0 = real(time%dt, kind=rp) / beta(0)
    else
       c0 = 0.5_rp * real(time%dt, kind=rp)
    end if
    call field_rzero(this%ale%wm_x)
    call field_rzero(this%ale%wm_y)
    call field_rzero(this%ale%wm_z)
    call this%advance_mesh(time)
    call this%extension%explicit%set_base(this%dm_Xh, c0)
  end subroutine flex_set_extension_base

  !> Copy the interface velocity iterate, which is kept on the host, to the
  !! moving boundary nodes of its device fields.
  !! @note Device port: one host to device copy of the interface values in
  !! every sub-iteration. It goes away if the quasi-Newton method is
  !! ported, see iqn_update. Needs profiling first.
  subroutine flex_push_interface_velocity(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer :: n, n_f

    if (NEKO_BCKND_DEVICE .ne. 1) return
    n = this%dm_Xh%size()
    n_f = this%ale%bc_moving%msk(0)
    if (n_f .eq. 0) return

    call push(this%vg_x)
    call push(this%vg_y)
    call push(this%vg_z)

  contains

    subroutine push(vg)
      type(field_t), intent(inout) :: vg
      integer :: i

      do i = 1, n_f
         this%buf_f%x(i) = vg%x(this%ale%bc_moving%msk(i), 1, 1, 1)
      end do
      call device_memcpy(this%buf_f%x, this%buf_f%x_d, n_f, HOST_TO_DEVICE, &
           .false.)
      call field_masked_scatter_copy_0(vg, this%buf_f%x, &
           this%ale%bc_moving%msk, n, n_f)
    end subroutine push
  end subroutine flex_push_interface_velocity

  !> Copy the mesh coordinates to entry `lag` of their history.
  subroutine flex_save_mesh(this, lag)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer, intent(in) :: lag
    integer :: n

    n = this%dm_Xh%size()
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_copy(this%mesh_x_lag(lag)%x_d, this%c_Xh%dof%x%x_d, n)
       call device_copy(this%mesh_y_lag(lag)%x_d, this%c_Xh%dof%y%x_d, n)
       call device_copy(this%mesh_z_lag(lag)%x_d, this%c_Xh%dof%z%x_d, n)
    else
       call copy(this%mesh_x_lag(lag)%x, this%c_Xh%dof%x%x, n)
       call copy(this%mesh_y_lag(lag)%x, this%c_Xh%dof%y%x, n)
       call copy(this%mesh_z_lag(lag)%x, this%c_Xh%dof%z%x, n)
    end if
  end subroutine flex_save_mesh

  !> Right-hand side of the fluid with the current iterate.
  !! @details The terms that `assemble_rhs` extrapolates in time (advection,
  !! mesh velocity term, extrapolated source terms, Neumann conditions) are
  !! evaluated with the current velocity iterate, the trial mesh velocity
  !! and the metrics of the trial mesh. The velocity in the pressure
  !! residual is the iterate as well. The time derivative part is the one
  !! of `assemble_rhs`. At convergence of the sub-iterations no term of the
  !! step is extrapolated (Xu and Peet, J. Comput. Phys. X 10, 2021).
  subroutine flex_assemble_rhs_iterate(this, time)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    type(time_state_t), intent(in) :: time
    integer :: n
    real(kind=rp) :: rho

    n = this%dm_Xh%size()
    rho = this%rho%x(1, 1, 1, 1)

    call this%source_term%compute(time, extrapolate = .true.)
    call this%adv%compute_ale(this%u, this%v, this%w, this%ale%wm_x, &
         this%ale%wm_y, this%ale%wm_z, this%f_x, this%f_y, this%f_z, &
         this%Xh, this%c_Xh, n)
    call this%adv%compute(this%u, this%v, this%w, this%f_x, this%f_y, &
         this%f_z, this%Xh, this%c_Xh, n)

    call field_cmult(this%f_x, rho, n)
    call field_cmult(this%f_y, rho, n)
    call field_cmult(this%f_z, rho, n)
    ! The Neumann contributions are tractions and already include the
    ! density, so they are added after the multiplication by rho, as in
    ! fluid_pnpn_assemble_rhs.
    call this%bcs_vel%apply_vector(this%f_x%x, this%f_y%x, this%f_z%x, n, &
         time, strong = .false.)
    call field_add2(this%f_x, this%fx_bdf, n)
    call field_add2(this%f_y, this%fy_bdf, n)
    call field_add2(this%f_z, this%fz_bdf, n)

    call this%source_term%compute(time, extrapolate = .false., &
         scale = this%rho)

    call field_copy(this%u_e, this%u)
    call field_copy(this%v_e, this%v)
    call field_copy(this%w_e, this%w)
  end subroutine flex_assemble_rhs_iterate

  !> Mesh at the new time level from the mesh velocity.
  !! @details The time scheme is the one of the solid, so the interface
  !! nodes of the fluid mesh stay on the solid: Crank-Nicolson for the
  !! Newmark velocity, BDF2 with the coefficients of the solid when the
  !! solid hands over the BDF2 derivative of its displacement.
  subroutine flex_advance_mesh(this, time)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    type(time_state_t), intent(in) :: time
    real(kind=rp) :: beta(0:3)

    beta = 0.0_rp
    if (this%solid%bdf_kinematics) then
       beta(0:2) = this%solid%bdf_coeffs(real(time%dt, kind=rp))
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call update_ale_mesh_bdf_device(this%c_Xh, this%ale%wm_x, &
               this%ale%wm_y, this%ale%wm_z, this%mesh_x_lag, &
               this%mesh_y_lag, this%mesh_z_lag, &
               real(time%dt, kind=rp) / beta(0), beta, 2)
       else
          call update_ale_mesh_bdf_cpu(this%c_Xh, this%ale%wm_x, &
               this%ale%wm_y, this%ale%wm_z, this%mesh_x_lag, &
               this%mesh_y_lag, this%mesh_z_lag, &
               real(time%dt, kind=rp) / beta(0), beta, 2)
       end if
    else
       call this%ale%advance_mesh_implicit(this%c_Xh, time, beta, &
            this%ext_bdf%nadv, this%mesh_x_lag(1:1), this%mesh_y_lag(1:1), &
            this%mesh_z_lag(1:1))
    end if
  end subroutine flex_advance_mesh

  !> Fluid Cauchy stress, sigma = -(p + p0) I + 2 mu S, sent to the solid.
  subroutine flex_transfer_stress(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer :: n

    n = this%dm_Xh%size()
    call strain_rate(this%s11, this%s22, this%s33, this%s12, this%s13, &
         this%s23, this%u, this%v, this%w, this%c_Xh)

    call stress_component(this%s11, .true.)
    call stress_component(this%s22, .true.)
    call stress_component(this%s33, .true.)
    call stress_component(this%s12, .false.)
    call stress_component(this%s13, .false.)
    call stress_component(this%s23, .false.)

    call interface_evaluate(this%fluid_to_solid, this%sig(1, :), this%s11, &
         this%buf_s)
    call interface_evaluate(this%fluid_to_solid, this%sig(2, :), this%s22, &
         this%buf_s)
    call interface_evaluate(this%fluid_to_solid, this%sig(3, :), this%s33, &
         this%buf_s)
    call interface_evaluate(this%fluid_to_solid, this%sig(4, :), this%s12, &
         this%buf_s)
    call interface_evaluate(this%fluid_to_solid, this%sig(5, :), this%s13, &
         this%buf_s)
    call interface_evaluate(this%fluid_to_solid, this%sig(6, :), this%s23, &
         this%buf_s)

    call this%solid%set_interface_stress(this%sig)

  contains

    !> s = 2 mu s, minus p + p0 on the diagonal.
    subroutine stress_component(s, diagonal)
      type(field_t), intent(inout) :: s
      logical, intent(in) :: diagonal

      call field_col2(s, this%mu, n)
      call field_cmult(s, 2.0_rp, n)
      if (diagonal) then
         call field_sub2(s, this%p, n)
         call field_cadd(s, -this%p0, n)
      end if
    end subroutine stress_component
  end subroutine flex_transfer_stress

  !> Values of a field at the points of an interface interpolation, on the
  !! host.
  !! @param interp The interpolation, with its points found.
  !! @param values The values at the points.
  !! @param f The field.
  !! @param buf Buffer of the size of `values`, mapped to the device.
  !! @note Device port: the interpolation runs on the device, the values
  !! are then copied to the host, since the quasi-Newton method and the
  !! interface load of the solid read them there. One device to host copy
  !! per call (three per velocity transfer, six per stress transfer, in
  !! every sub-iteration). Can stay on the device if those two are ported.
  !! Needs profiling first.
  subroutine interface_evaluate(interp, values, f, buf)
    type(global_interpolation_t), intent(inout) :: interp
    real(kind=rp), intent(out) :: values(:)
    type(field_t), intent(inout) :: f
    type(vector_t), intent(inout) :: buf

    if (NEKO_BCKND_DEVICE .eq. 1) then
       call interp%evaluate(buf%x, f%x, .false.)
       ! Points that were sent to their owners come back on the host
       if (interp%all_points_local .and. size(values) .gt. 0) then
          call device_memcpy(buf%x, buf%x_d, size(values), DEVICE_TO_HOST, &
               .true.)
       end if
       values = buf%x
    else
       call interp%evaluate(values, f%x, .true.)
    end if
  end subroutine interface_evaluate

  !> Trial velocity of the solid at the fluid interface nodes.
  subroutine flex_transfer_velocity(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this

    call interface_evaluate(this%solid_to_fluid, this%vs(:, 1), &
         this%solid%vfx, this%buf_f)
    call interface_evaluate(this%solid_to_fluid, this%vs(:, 2), &
         this%solid%vfy, this%buf_f)
    call interface_evaluate(this%solid_to_fluid, this%vs(:, 3), &
         this%solid%vfz, this%buf_f)
  end subroutine flex_transfer_velocity

  !> Advance the fluid and the solid one time step.
  subroutine fluid_flex_step(this, time, dt_controller)
    class(fluid_pnpn_fsi_flex_t), target, intent(inout) :: this
    type(time_state_t), intent(in) :: time
    type(time_step_controller_t), intent(in) :: dt_controller
    real(kind=rp) :: rnorm, res_target, jr(2), flux(2)
    real(kind=rp), allocatable :: d(:, :)
    real(kind=rp) :: tau(3), lag
    integer :: j, m, nstall
    logical :: stagnated, resolved
    real(kind=dp) :: t0, t1, t_mesh, t_fluid, t_solid
    integer :: i, k, kit, n, n_f, nsub, ncol, ierr
    logical :: converged
    character(len=LOG_SIZE) :: log_buf
    character(len=12) :: step_str

    n = this%dm_Xh%size()
    n_f = this%ale%bc_moving%msk(0)
    this%am_dt = real(time%dt, kind=rp)
    this%am_fresh = .false.
    ! wm^n for the Crank-Nicolson reposition
    call this%ale%snapshot_mesh_velocity()

    ! The mesh extension of this step is solved on x^n
    call this%extension%update_geometry()

    ! Time derivative part of the right-hand side alone, as assemble_rhs
    ! adds it
    if (this%iterate_explicit) then
       call field_rzero(this%fx_bdf)
       call field_rzero(this%fy_bdf)
       call field_rzero(this%fz_bdf)
       call this%makebdf%compute_fluid(this%ulag, this%vlag, this%wlag, &
            this%fx_bdf%x, this%fy_bdf%x, this%fz_bdf%x, &
            this%u, this%v, this%w, this%c_Xh%B, this%c_Xh%Blag, &
            this%c_Xh%Blaglag, this%rho%x(1, 1, 1, 1), &
            real(time%dt, kind=rp), this%ext_bdf%diffusion_coeffs%x, &
            this%ext_bdf%ndiff, n)
    end if

    ! Explicit right-hand side, assembled once on x^n
    call this%assemble_rhs(time)
    call this%ulag%update()
    call this%vlag%update()
    call this%wlag%update()

    call field_copy(this%u_ref, this%u)
    call field_copy(this%v_ref, this%v)
    call field_copy(this%w_ref, this%w)
    call field_copy(this%p_ref, this%p)
    call field_copy(this%fx_ref, this%f_x)
    call field_copy(this%fy_ref, this%f_y)
    call field_copy(this%fz_ref, this%f_z)
    call field_copy(this%ue_ref, this%u_e)
    call field_copy(this%ve_ref, this%v_e)
    call field_copy(this%we_ref, this%w_e)

    ! Start value of the interface velocity: Lagrange extrapolation in
    ! time through the accepted velocities of the last steps. The time
    ! steps may differ.
    if (this%predictor_order .gt. 0 .and. &
         this%n_hist .gt. this%predictor_order) then
       tau(1) = 0.0_rp
       tau(2) = -this%dt_hist(1)
       tau(3) = -this%dt_hist(1) - this%dt_hist(2)
       this%dvg = 0.0_rp
       do j = 1, this%predictor_order + 1
          lag = 1.0_rp
          do m = 1, this%predictor_order + 1
             if (m .ne. j) lag = lag * &
                  (real(time%dt, kind=rp) - tau(m)) / (tau(j) - tau(m))
          end do
          this%dvg = this%dvg + lag * this%vs_hist(:, :, j)
       end do
       do i = 1, n_f
          k = this%ale%bc_moving%msk(i)
          this%vg_x%x(k, 1, 1, 1) = this%dvg(i, 1)
          this%vg_y%x(k, 1, 1, 1) = this%dvg(i, 2)
          this%vg_z%x(k, 1, 1, 1) = this%dvg(i, 3)
       end do
    end if

    if (this%extension%equation .eq. ALE_EXT_EXPLICIT) then
       call this%set_extension_base(time)
    end if

    t0 = MPI_Wtime()
    t_mesh = 0.0_dp
    t_fluid = 0.0_dp
    t_solid = 0.0_dp
    if (this%robin) then
       call this%robin_start(time)
       t_solid = MPI_Wtime() - t0
    end if

    converged = .false.
    stagnated = .false.
    nstall = 0
    nsub = 0
    res_target = 0.0_rp
    ncol = sum(this%iqn_step_cols(1:this%iqn_nsteps))
    rnorm = 0.0_rp

    write(step_str, '(I12)') time%tstep
    step_str = adjustl(step_str)
    this%iqn_nused = 0
    this%iqn_nstored = 0

    do kit = 1, this%max_subiter
       nsub = kit
       write(log_buf, '(A,I0,A)') '------FSI sub-iteration ', kit, '------'
       call neko_log%message(log_buf)

       ! Frozen explicit terms; u, p restart from u^n on the first pass and
       ! from the previous pass afterwards
       call field_copy(this%f_x, this%fx_ref)
       call field_copy(this%f_y, this%fy_ref)
       call field_copy(this%f_z, this%fz_ref)
       call field_copy(this%u_e, this%ue_ref)
       call field_copy(this%v_e, this%ve_ref)
       call field_copy(this%w_e, this%we_ref)
       if (kit .eq. 1) then
          call field_copy(this%u, this%u_ref)
          call field_copy(this%v, this%v_ref)
          call field_copy(this%w, this%w_ref)
          call field_copy(this%p, this%p_ref)
       end if

       ! Mesh: velocity from the interface iterate, then x^{n+1}
       t1 = MPI_Wtime()
       call this%solve_mesh_velocity()
       call this%advance_mesh(time)
       call this%recompute_metrics()
       t_mesh = t_mesh + MPI_Wtime() - t1

       ! Fluid on the trial mesh
       t1 = MPI_Wtime()
       if (this%iterate_explicit .and. kit .gt. 1) then
          call this%assemble_rhs_iterate(time)
       end if
       call profiler_start_region('Fluid', 1)
       if (kit .eq. 1 .or. this%proj_all) then
          call this%solve(time, dt_controller, this%proj_prs, this%proj_vel)
       else
          call this%solve(time, dt_controller)
       end if
       call profiler_end_region('Fluid', 1)
       resolved = .true.
       if (this%resolved_reduction .gt. 0.0_rp) then
          resolved = this%last_ksp_results(1)%res_start .ge. &
               this%resolved_reduction * this%last_ksp_results(1)%res_final
       end if
       t_fluid = t_fluid + MPI_Wtime() - t1
       ! The mesh solves of this pass, below the table of the fluid solves
       do i = 1, this%extension%n_mon
          call this%extension%last_mon(i)%print_result(time%tstep)
       end do

       if (this%robin) then
          t1 = MPI_Wtime()
          call this%robin_correct()
          call this%am_mon%print_result(time%tstep)
          t_fluid = t_fluid + MPI_Wtime() - t1
       end if

       ! Solid under the fluid load
       t1 = MPI_Wtime()
       call profiler_start_region('Solid', 2)
       call this%transfer_stress()
       if (this%am_length .gt. 0.0_rp) then
          ! Fluid velocity on the interface, which is the current iterate
          call interface_evaluate(this%fluid_to_solid, this%vf(1, :), &
               this%u, this%buf_s)
          call interface_evaluate(this%fluid_to_solid, this%vf(2, :), &
               this%v, this%buf_s)
          call interface_evaluate(this%fluid_to_solid, this%vf(3, :), &
               this%w, this%buf_s)
          call this%solid%set_interface_robin(this%rho%x(1, 1, 1, 1) * &
               this%am_length / real(time%dt, kind=rp), this%vf)
       end if
       call this%solid%solve_trial(real(time%dt, kind=rp))
       call this%transfer_velocity()
       call this%interface_normals()
       if (this%volume_constraint) then
          if (this%robin) then
             ! The uniform pressure response is the one of robin_start
             if (kit .eq. 1) this%flux_bdry = this%boundary_flux()
             call this%constrain_volume(time, .false.)
          else
             call this%constrain_volume(time, kit .eq. 1)
          end if
       end if
       call profiler_end_region('Solid', 2)
       t_solid = t_solid + MPI_Wtime() - t1

       ! Interface residual: solid velocity minus the iterate
       do i = 1, n_f
          k = this%ale%bc_moving%msk(i)
          this%r(i, 1) = this%vs(i, 1) - this%vg_x%x(k, 1, 1, 1)
          this%r(i, 2) = this%vs(i, 2) - this%vg_y%x(k, 1, 1, 1)
          this%r(i, 3) = this%vs(i, 3) - this%vg_z%x(k, 1, 1, 1)
       end do
       rnorm = this%interface_rms(this%r)

       ! New column from the change since the previous pass
       if (kit .gt. 1 .and. .not. this%robin) then
          if (resolved) then
             ncol = ncol + 1
             this%iqn_v(:, :, ncol) = this%r - this%r_prev
             this%iqn_w(:, :, ncol) = this%vs - this%vs_prev
             ! Multi-vector: the part the kept Jacobian does not explain
             if (this%imvj) then
                call this%mvj_apply(this%iqn_v(:, :, ncol), this%dvg)
                this%iqn_w(:, :, ncol) = this%iqn_w(:, :, ncol) - this%dvg
             end if
          end if
       end if
       this%r_prev = this%r
       this%vs_prev = this%vs

       ! The residual is compared with the target. The columns are the ones of
       ! the update that gave the iterate of this pass.
       if (this%residual_type .eq. 'absolute') then
          res_target = this%tol
       else
          ! relative to the velocity given to the fluid in this pass
          res_target = this%tol * this%interface_rms(this%vs - this%r)
       end if
       if (this%solid%time_scheme .eq. SOLID_SEMI_IMPLICIT) then
          ! Substeps of the pass, the pressure iterations of all substeps,
          ! the substep over its stability limit and the time step over
          ! half the shortest period of the solid
          write(log_buf, '(A12,A3,A9,1x,A7,1x,A15,1x,A15)') &
               'Solid       ', ' | ', 'Substeps:', '    CG:', 'CFL:', &
               'Step CFL:'
          call neko_log%message(log_buf)
          write(log_buf, '(A12,A3,I9,1x,I7,1x,E15.9,1x,E15.9)') &
               step_str, ' | ', this%solid%last_substeps, &
               this%solid%last_ksp_iter, this%solid%last_cfl, &
               this%solid%last_step_cfl
          call neko_log%message(log_buf)
          ! The interface load of the solid changes once per time step, so
          ! a mode of the solid that passes half a period in a time step is
          ! driven in resonance through the added mass of the fluid
          if (this%solid%last_step_cfl .gt. this%solid%si_step_cfl) then
             write(log_buf, '(A,ES10.3,A,ES10.3,A)') &
                  'time step ', time%dt, ' above the limit ', &
                  time%dt * this%solid%si_step_cfl / &
                  this%solid%last_step_cfl, ' of the semi-implicit solid'
             call neko_log%message(log_buf)
             call neko_error("fsi: the time step is above " // &
                  "semi_implicit.step_cfl times half the shortest " // &
                  "period of the solid")
          end if
       else
          write(log_buf, '(A12,A3,A7,1x,A7,1x,A15,1x,A15,1x,A15)') &
               'Solid       ', ' | ', 'Newton:', &
               merge('MINRES:', '    CG:', this%solid%mat%incompressible), &
               'Start res.:', 'Final res.:', 'Tolerance:'
          call neko_log%message(log_buf)
          write(log_buf, '(A12,A3,I7,1x,I7,1x,E15.9,1x,E15.9,1x,E15.9)') &
               step_str, ' | ', this%solid%last_newton_iter, &
               this%solid%last_ksp_iter, this%solid%last_res_start, &
               this%solid%last_res_final, this%solid%last_tol
          call neko_log%message(log_buf)
       end if
       if (this%solid%mat%incompressible) then
          ! Root mean square volume change left by the weak constraint
          write(log_buf, '(A12,A3,A15,3x,A15)') &
               'Solid volume', ' | ', 'rms(J-1):', 'Tolerance:'
          call neko_log%message(log_buf)
          write(log_buf, '(A12,A3,E15.9,3x,E15.9)') &
               step_str, ' | ', this%solid%last_vol_res, this%solid%vol_tol
          call neko_log%message(log_buf)
       end if
       write(log_buf, '(A12,A3,A15,3x,A15,3x,A21)') &
            'Interface   ', ' | ', 'Residual:', 'Target:', &
            'Columns used/stored:'
       call neko_log%message(log_buf)
       write(log_buf, '(A12,A3,E15.9,3x,E15.9,3x,I9,A3,I0)') &
            step_str, ' | ', rnorm, res_target, this%iqn_nused, ' / ', &
            this%iqn_nstored
       call neko_log%message(log_buf)

       if (this%volume_constraint) then
          write(log_buf, '(A12,A3,A15,3x,A15,3x,A15)') &
               'Volume      ', ' | ', 'Pressure p0:', 'Flux/area:', &
               'Corrected:'
          call neko_log%message(log_buf)
          write(log_buf, '(A12,A3,E15.7,3x,E15.7,3x,E15.7)') &
               step_str, ' | ', this%p0, this%flux_start, this%flux_final
          call neko_log%message(log_buf)
       else
          ! Net flux through the interface per interface area, of the
          ! velocity given to the fluid and of the solid velocity
          flux(1) = sum((this%vs - this%r) * this%nda)
          flux(2) = sum(this%vs * this%nda)
          call MPI_Allreduce(MPI_IN_PLACE, flux, 2, MPI_REAL_PRECISION, &
               MPI_SUM, NEKO_COMM, ierr)
          write(log_buf, '(A12,A3,A15,3x,A15)') &
               'Net flux    ', ' | ', 'Iterate/area:', 'Solid/area:'
          call neko_log%message(log_buf)
          write(log_buf, '(A12,A3,E15.7,3x,E15.7)') &
               step_str, ' | ', flux / this%if_area
          call neko_log%message(log_buf)
       end if
       if (this%robin) then
          write(log_buf, '(A12,A3,A15)') 'Robin       ', ' | ', &
               'Velocity corr.:'
          call neko_log%message(log_buf)
          write(log_buf, '(A12,A3,E15.9)') step_str, ' | ', this%rn_corr
          call neko_log%message(log_buf)
       end if

       ! The net flux that is left and the velocity change of the Robin
       ! condition count as residuals of their own
       if (kit .ge. this%min_subiter .and. rnorm .le. res_target .and. &
            abs(this%flux_final) .le. res_target .and. &
            this%rn_corr .le. res_target) then
          converged = .true.
          exit
       end if

       ! Stagnation: the fluid no longer resolves the interface updates
       nstall = merge(0, nstall + 1, resolved .or. kit .eq. 1)
       if (this%stag_iter .gt. 0 .and. nstall .ge. this%stag_iter) then
          stagnated = .true.
          exit
       end if

       ! Quasi-Newton update, or relaxation if there is no information yet.
       ! Robin condition: the next iterate is the solid velocity.
       if (this%robin) then
          this%dvg = this%r
       else if (this%imvj) then
          if (ncol .eq. 0 .and. this%mvj_nsteps .eq. 0) then
             this%dvg = this%relax * this%r
          else
             call this%mvj_apply(this%r, this%mr)
             if (ncol .gt. 0) then
                call this%iqn_update(ncol)
             else
                this%dvg = this%r
             end if
             this%dvg = this%dvg - this%mr
          end if
       else if (ncol .gt. 0) then
          call this%iqn_update(ncol)
       else if (this%am_model) then
          this%dvg = this%r
          call this%added_mass_model(this%dvg)
       else
          this%dvg = this%relax * this%r
       end if
       if (this%am_model .and. .not. this%robin) then
          call this%am_mon%print_result(time%tstep)
       end if

       do i = 1, n_f
          k = this%ale%bc_moving%msk(i)
          this%vg_x%x(k, 1, 1, 1) = this%vg_x%x(k, 1, 1, 1) + this%dvg(i, 1)
          this%vg_y%x(k, 1, 1, 1) = this%vg_y%x(k, 1, 1, 1) + this%dvg(i, 2)
          this%vg_z%x(k, 1, 1, 1) = this%vg_z%x(k, 1, 1, 1) + this%dvg(i, 3)
       end do
       if (this%volume_constraint) call this%remove_iterate_flux()
    end do

    if (stagnated) then
       write(log_buf, '(A,ES11.4)') &
            'WARNING: FSI sub-iteration stagnated at residual ', rnorm
       call neko_log%message(log_buf)
    else if (.not. converged) then
       write(log_buf, '(A,I0,A,ES11.4)') &
            'FSI sub-iteration did not converge in ', &
            this%max_subiter, ' iterations, residual ', rnorm
       if (this%stop_unconverged) call neko_error(trim(log_buf))
       call neko_log%message('WARNING: ' // trim(log_buf))
    end if

    ! History for the predictor
    this%vs_hist(:, :, 3) = this%vs_hist(:, :, 2)
    this%vs_hist(:, :, 2) = this%vs_hist(:, :, 1)
    this%vs_hist(:, :, 1) = this%vs
    this%dt_hist(2:3) = this%dt_hist(1:2)
    this%dt_hist(1) = real(time%dt, kind=rp)
    this%n_hist = min(this%n_hist + 1, 3)
    if (this%imvj) then
       call this%mvj_end_step(ncol)
    else
       call this%iqn_end_step(ncol)
    end if

    ! The interface takes the velocity of the accepted solid state, so the
    ! committed mesh follows the solid without drift.
    do i = 1, n_f
       k = this%ale%bc_moving%msk(i)
       this%vg_x%x(k, 1, 1, 1) = this%vs(i, 1)
       this%vg_y%x(k, 1, 1, 1) = this%vs(i, 2)
       this%vg_z%x(k, 1, 1, 1) = this%vs(i, 3)
    end do
    call this%solve_mesh_velocity()

    ! Mass matrix history on x^n, then the accepted x^{n+1}
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call device_copy(this%c_Xh%dof%x%x_d, this%mesh_x_lag(1)%x_d, n)
       call device_copy(this%c_Xh%dof%y%x_d, this%mesh_y_lag(1)%x_d, n)
       call device_copy(this%c_Xh%dof%z%x_d, this%mesh_z_lag(1)%x_d, n)
    else
       call copy(this%c_Xh%dof%x%x, this%mesh_x_lag(1)%x, n)
       call copy(this%c_Xh%dof%y%x, this%mesh_y_lag(1)%x, n)
       call copy(this%c_Xh%dof%z%x, this%mesh_z_lag(1)%x, n)
    end if
    call this%c_Xh%recompute_metrics()
    call this%c_Xh%update_B_history()
    call this%advance_mesh(time)
    call this%recompute_metrics()
    call field_copy(this%mesh_x_lag(2), this%mesh_x_lag(1), n)
    call field_copy(this%mesh_y_lag(2), this%mesh_y_lag(1), n)
    call field_copy(this%mesh_z_lag(2), this%mesh_z_lag(1), n)
    call this%save_mesh(1)

    call this%solid%commit()

    call neko_log%message('----------FSI summary----------')
    if (converged) then
       write(log_buf, '(A,I0,A)') 'Sub-iterations :   ', nsub, &
            '   (converged)'
    else if (stagnated) then
       write(log_buf, '(A,I0,A)') 'Sub-iterations :   ', nsub, &
            '   (STAGNATED)'
    else
       write(log_buf, '(A,I0,A)') 'Sub-iterations :   ', nsub, &
            '   (NOT CONVERGED)'
    end if
    call neko_log%message(log_buf)
    write(log_buf, '(A,E15.9,A,E15.9)') 'Interface res. :   ', rnorm, &
         '   target ', res_target
    call neko_log%message(log_buf)
    write(log_buf, '(A,E21.14,A,E15.7)') 'Fluid volume   :   ', &
         this%c_Xh%volume, '   p0 ', this%p0
    call neko_log%message(log_buf)
    if (this%solid%mat%incompressible) then
       ! The constraint holds J = 1 weakly, this is J at the nodes
       jr = this%solid%volume_ratio_range()
       write(log_buf, '(A,2(A,F11.8))') 'Solid J        :   ', 'min ', &
            jr(1), '   max ', jr(2)
       call neko_log%message(log_buf)
    end if
    write(log_buf, '(A,4(A,F7.2))') 'Time (s)       :   ', 'mesh', t_mesh, &
         '   fluid', t_fluid, '   solid', t_solid, '   total', &
         MPI_Wtime() - t0
    call neko_log%message(log_buf)

    ! Time, monitored displacements, sub-iterations, residual, wall time
    k = 3 * this%solid%n_monitor
    if (this%solid%n_monitor .gt. 0) then
       d = this%solid%monitor_value()
       write(log_buf, '(A12,A3,A7,3(3x,A14))') 'Monitor     ', ' | ', &
            'point:', 'disp_x:', 'disp_y:', 'disp_z:'
       call neko_log%message(log_buf)
       do i = 1, this%solid%n_monitor
          write(log_buf, '(A12,A3,I7,3(3x,ES14.7))') step_str, ' | ', i, &
               d(:, i)
          call neko_log%message(log_buf)
       end do
       this%results_row%x(1:k) = reshape(d, [k])
    end if
    this%results_row%x(k + 1) = real(nsub, kind=rp)
    this%results_row%x(k + 2) = merge(1.0_rp, 0.0_rp, converged)
    if (stagnated) this%results_row%x(k + 2) = 2.0_rp
    this%results_row%x(k + 3) = rnorm
    this%results_row%x(k + 4) = real(MPI_Wtime() - t0, kind=rp)
    this%results_row%x(k + 5) = this%c_Xh%volume
    this%results_row%x(k + 6) = this%p0
    call this%results_file%write(this%results_row, time%t)

    call this%chkp_pack()
  end subroutine fluid_flex_step

  !> Destructor.
  subroutine fluid_flex_free(this)
    class(fluid_pnpn_fsi_flex_t), intent(inout) :: this
    integer :: i

    call this%solid_to_fluid%free()
    call this%fluid_to_solid%free()
    call this%extension%free()
    nullify(this%solid)
    call this%results_row%free()
    if (allocated(this%r)) deallocate(this%r)
    if (allocated(this%r_prev)) deallocate(this%r_prev)
    if (allocated(this%vs)) deallocate(this%vs)
    if (allocated(this%vs_prev)) deallocate(this%vs_prev)
    if (allocated(this%vs_hist)) deallocate(this%vs_hist)
    if (allocated(this%chkp_state)) deallocate(this%chkp_state)
    if (allocated(this%chkp_if)) deallocate(this%chkp_if)
    if (allocated(this%dvg)) deallocate(this%dvg)
    if (allocated(this%iqn_v)) deallocate(this%iqn_v)
    if (allocated(this%iqn_w)) deallocate(this%iqn_w)
    if (allocated(this%iqn_q)) deallocate(this%iqn_q)
    if (allocated(this%iqn_g)) deallocate(this%iqn_g)
    if (allocated(this%iqn_step_cols)) deallocate(this%iqn_step_cols)
    if (allocated(this%wgt)) deallocate(this%wgt)
    if (allocated(this%wgt_area)) deallocate(this%wgt_area)
    if (allocated(this%facet_if)) deallocate(this%facet_if)
    if (allocated(this%nda)) deallocate(this%nda)
    if (allocated(this%rn_p)) deallocate(this%rn_p)
    if (allocated(this%rn_dv)) deallocate(this%rn_dv)
    if (allocated(this%vs_p0)) deallocate(this%vs_p0)
    if (allocated(this%sig_p0)) deallocate(this%sig_p0)
    if (this%volume_constraint) then
       do i = 1, 3
          call this%bdry_nda(i)%free()
       end do
    end if
    if (allocated(this%sig)) deallocate(this%sig)
    if (this%am_model) then
       call this%am_b%free()
       call this%am_phi%free()
       do i = 1, 3
          call this%am_n(i)%free()
       end do
       if (allocated(this%am_zs)) deallocate(this%am_zs)
       if (allocated(this%am_ksp)) then
          call this%am_ksp%free()
          deallocate(this%am_ksp)
       end if
       if (allocated(this%am_pc)) then
          call this%am_pc%free()
          deallocate(this%am_pc)
       end if
    end if
    call this%buf_f%free()
    call this%buf_s%free()
    call this%vg_x%free()
    call this%vg_y%free()
    call this%vg_z%free()
    call this%s11%free()
    call this%s22%free()
    call this%s33%free()
    call this%s12%free()
    call this%s13%free()
    call this%s23%free()
    call this%u_ref%free()
    call this%v_ref%free()
    call this%w_ref%free()
    call this%p_ref%free()
    call this%fx_bdf%free()
    call this%fy_bdf%free()
    call this%fz_bdf%free()
    call this%fx_ref%free()
    call this%fy_ref%free()
    call this%fz_ref%free()
    call this%ue_ref%free()
    call this%ve_ref%free()
    call this%we_ref%free()
    do i = 1, 2
       call this%mesh_x_lag(i)%free()
       call this%mesh_y_lag(i)%free()
       call this%mesh_z_lag(i)%free()
    end do

    call this%fluid_pnpn_t%free()
  end subroutine fluid_flex_free

end module fluid_pnpn_fsi_flexible
