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
!! coupled CG solve in space. CPU only.
module solid
  use num_types, only : rp, dp, i8
  use json_module, only : json_file
  use json_utils, only : json_get, json_get_or_default, json_extract_item
  use mesh, only : mesh_t
  use space, only : space_t, GLL
  use dofmap, only : dofmap_t
  use gather_scatter, only : gs_t, GS_OP_ADD
  use coefs, only : coef_t
  use field, only : field_t
  use field_list, only : field_list_t
  use checkpoint_payload, only : checkpoint_payload_t
  use file, only : file_t
  use fld_file, only : fld_file_t
  use zero_dirichlet, only : zero_dirichlet_t
  use bc_list, only : bc_list_t
  use vector_bc_projector, only : segregated_vector_bc_projector_t
  use precon, only : pc_t, precon_factory
  use math, only : glsc3, copy, rzero, add2, cfill
  use utils, only : neko_error, nonlinear_index
  use logger, only : neko_log, LOG_SIZE
  use neko_config, only : NEKO_BCKND_DEVICE
  use comm, only : NEKO_COMM, pe_rank, MPI_REAL_PRECISION
  use mpi_f08, only : MPI_Allreduce, MPI_IN_PLACE, MPI_MIN, MPI_MAX, &
       MPI_INTEGER, MPI_SUM
  use solid_material, only : solid_material_t, SOLID_MATERIAL_LINEAR, &
       SOLID_MATERIAL_STVK
  use solid_operators, only : solid_internal_force
  use ax_solid, only : ax_solid_t
  implicit none
  private

  !> Time schemes of the dynamic solve.
  integer, parameter, public :: SOLID_NEWMARK = 1
  integer, parameter, public :: SOLID_BDF2 = 2
  integer, parameter, public :: SOLID_GENALPHA = 3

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
     !> Time scheme: SOLID_NEWMARK, SOLID_BDF2 or SOLID_GENALPHA.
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
     real(kind=rp), allocatable :: sx(:), sy(:), sz(:)
     real(kind=rp), allocatable :: sx_n(:), sy_n(:), sz_n(:)
     !> Newton increment.
     type(field_t) :: ddx, ddy, ddz
     !> Displacement gradient of the trial state at every node.
     real(kind=rp), allocatable :: H(:, :, :, :, :, :)

     !> Dead loads (body force and prescribed traction), element-local.
     real(kind=rp), allocatable :: fdead_x(:), fdead_y(:), fdead_z(:)
     !> Load of the fluid on the FSI interface, element-local.
     real(kind=rp), allocatable :: fif_x(:), fif_y(:), fif_z(:)
     !> Robin term on the FSI interface, alpha * area * (v - v_fluid):
     !! alpha * area per node and alpha * area * v_fluid, element-local.
     logical :: robin = .false.
     real(kind=rp), allocatable :: rob_diag(:, :, :, :)
     real(kind=rp), allocatable :: rob_fx(:), rob_fy(:), rob_fz(:)
     !> Residual work arrays.
     real(kind=rp), allocatable :: rx(:), ry(:), rz(:)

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

     !> Linear and nonlinear solver.
     type(ax_solid_t) :: tangent
     !> Preconditioner of the tangent: one scalar preconditioner per
     !! displacement component, each for the Helmholtz operator
     !! \f$ (\lambda + 2 \mu) A + c_m \rho B \f$ with the Dirichlet
     !! conditions of its component. The type is chosen in the case file.
     type(solid_pc_t) :: pc(3)
     character(len=:), allocatable :: pc_type
     type(json_file) :: pc_params
     !> Mass coefficient the preconditioner was built with.
     real(kind=rp) :: pc_mass_coef = -1.0_rp
     integer :: ksp_max_iter
     real(kind=rp) :: ksp_rel_tol
     real(kind=rp) :: ksp_abs_tol
     !> Work arrays of the conjugate gradient solver, one column per
     !! displacement component.
     real(kind=rp), allocatable :: cg_r(:, :), cg_z(:, :), cg_p(:, :)
     real(kind=rp), allocatable :: cg_w(:, :)
     integer :: newton_max_iter
     real(kind=rp) :: newton_abs_tol
     real(kind=rp) :: newton_rel_tol
     !> Projection space of the linear solves: previous Newton increments
     !! X, orthonormal in the tangent inner product, and B = K_T X. Second
     !! index is the displacement component, third the basis vector.
     integer :: proj_size
     integer :: proj_m = 0
     real(kind=rp), allocatable :: proj_x(:, :, :), proj_b(:, :, :)
     real(kind=rp), allocatable :: proj_xbar(:, :)
     !> Newton and CG iterations of the last solve.
     integer :: last_newton_iter = 0
     integer :: last_ksp_iter = 0
     !> Newton residual at the start and at the end of the last solve.
     real(kind=rp) :: last_res_start = 0.0_rp
     real(kind=rp) :: last_res_final = 0.0_rp

     !> Number of load increments of a static solve.
     integer :: load_steps = 1

     !> Write the fields every this many steps (0 for never), and the
     !! number of outputs written so far.
     integer :: output_every = 0
     integer :: output_count = 0

     !> Monitored point: owner rank and linear index of the nearest node.
     logical :: has_monitor = .false.
     integer :: monitor_rank = -1
     integer :: monitor_idx = 0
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
     procedure, pass(this) :: monitor_value => solid_monitor_value
     procedure, pass(this) :: write_fields => solid_write_fields
     procedure, pass(this) :: output => solid_output
     procedure, pass(this), private :: newton => solid_newton
     procedure, pass(this), private :: residual => solid_residual
     procedure, pass(this), private :: pc_build => solid_pc_build
     procedure, pass(this), private :: pcg => solid_pcg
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
  subroutine solid_init(this, params, lx)
    class(solid_t), intent(inout), target :: this
    type(json_file), intent(inout) :: params
    integer, intent(in) :: lx
    type(file_t) :: msh_file
    character(len=:), allocatable :: str, material
    character(len=LOG_SIZE) :: log_buf
    real(kind=rp) :: E, nu
    real(kind=rp), allocatable :: vec(:)
    integer :: n

    if (NEKO_BCKND_DEVICE .eq. 1) then
       call neko_error("solid: only the CPU backend is supported")
    end if

    call neko_log%section("Solid")

    call json_get(params, 'mesh_file', str)
    call msh_file%init(str)
    call msh_file%read(this%msh)
    if (this%msh%gdim .ne. 3) then
       call neko_error("solid: the mesh must be three-dimensional")
    end if

    call this%Xh%init(GLL, lx, lx, lx)
    call this%dm%init(this%msh, this%Xh)
    call this%gs%init(this%dm)
    call this%coef%init(this%gs)
    n = this%dm%size()

    ! Material
    call json_get(params, 'material.type', str)
    select case (trim(str))
    case ('linear')
       this%mat%law = SOLID_MATERIAL_LINEAR
    case ('stvk')
       this%mat%law = SOLID_MATERIAL_STVK
    case default
       call neko_error("solid: material.type must be 'linear' or 'stvk'")
    end select
    call json_get(params, 'material.density', this%mat%rho)
    call json_get(params, 'material.young_modulus', E)
    call json_get(params, 'material.poisson_ratio', nu)
    this%mat%mu = E / (2.0_rp * (1.0_rp + nu))
    this%mat%lambda = E * nu / ((1.0_rp + nu) * (1.0_rp - 2.0_rp * nu))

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
    call this%ddx%init(this%dm, 'solid_ddx')
    call this%ddy%init(this%dm, 'solid_ddy')
    call this%ddz%init(this%dm, 'solid_ddz')

    allocate(this%H(3, 3, lx, lx, lx, this%msh%nelv))
    this%H = 0.0_rp
    allocate(this%fdead_x(n), this%fdead_y(n), this%fdead_z(n))
    allocate(this%fif_x(n), this%fif_y(n), this%fif_z(n))
    allocate(this%rx(n), this%ry(n), this%rz(n))
    allocate(this%rob_diag(lx, lx, lx, this%msh%nelv))
    allocate(this%rob_fx(n), this%rob_fy(n), this%rob_fz(n))
    this%rob_diag = 0.0_rp
    this%fdead_x = 0.0_rp
    this%fdead_y = 0.0_rp
    this%fdead_z = 0.0_rp
    this%fif_x = 0.0_rp
    this%fif_y = 0.0_rp
    this%fif_z = 0.0_rp

    ! Body force, a dead load per unit reference volume: rho * b * B
    if (params%valid_path('body_force')) then
       call json_get(params, 'body_force', vec, expected_size = 3)
       this%fdead_x = this%mat%rho * vec(1) * reshape(this%coef%B, [n])
       this%fdead_y = this%mat%rho * vec(2) * reshape(this%coef%B, [n])
       this%fdead_z = this%mat%rho * vec(3) * reshape(this%coef%B, [n])
    end if

    call this%setup_bcs(params)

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
    allocate(this%cg_r(n, 3), this%cg_z(n, 3), this%cg_p(n, 3))
    allocate(this%cg_w(n, 3))
    call json_get(params, 'solver.projection_space_size', this%proj_size)
    if (this%proj_size .lt. 0) then
       call neko_error('solid: solver.projection_space_size must not ' // &
            'be negative')
    end if
    allocate(this%proj_x(n, 3, this%proj_size))
    allocate(this%proj_b(n, 3, this%proj_size))
    allocate(this%proj_xbar(n, 3))
    call json_get_or_default(params, 'newton.max_iterations', &
         this%newton_max_iter, 30)
    call json_get_or_default(params, 'newton.absolute_tolerance', &
         this%newton_abs_tol, 1.0e-12_rp)
    call json_get_or_default(params, 'newton.relative_tolerance', &
         this%newton_rel_tol, 1.0e-8_rp)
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
       n = this%dm%size()
       allocate(this%sx(n), this%sy(n), this%sz(n))
       allocate(this%sx_n(n), this%sy_n(n), this%sz_n(n))
       this%sx = 0.0_rp
       this%sy = 0.0_rp
       this%sz = 0.0_rp
       this%sx_n = 0.0_rp
       this%sy_n = 0.0_rp
       this%sz_n = 0.0_rp
    case default
       call neko_error('solid: unknown time_scheme ' // trim(str))
    end select
    this%bdf_kinematics = this%time_scheme .ne. SOLID_NEWMARK

    ! Coefficients of the scalar Helmholtz operator that the preconditioner
    ! approximates. The mass term is set when the preconditioner is built.
    call cfill(this%coef%h1, this%mat%lambda + 2.0_rp * this%mat%mu, n)
    call rzero(this%coef%h2, n)
    this%coef%ifh2 = .true.

    this%tangent%H => this%H
    this%tangent%mat => this%mat

    if (params%valid_path('monitor_point')) then
       call json_get(params, 'monitor_point', vec, expected_size = 3)
       call this%setup_monitor(vec)
    end if
    call json_get_or_default(params, 'output_every', this%output_every, 0)
    if (this%output_every .lt. 0) then
       call neko_error("solid: 'output_every' must not be negative")
    end if

    ! Settings
    write(log_buf, '(A,A)') 'Material        : ', material
    call neko_log%message(log_buf)
    write(log_buf, '(A,ES13.6,A,ES13.6,A,ES13.6)') 'rho             : ', &
         this%mat%rho, '  lambda: ', this%mat%lambda, '  mu: ', this%mat%mu
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,I0)') 'Elements        : ', &
         this%msh%glb_nelv, '   lx: ', lx
    call neko_log%message(log_buf)
    if (this%time_scheme .eq. SOLID_GENALPHA) then
       write(log_buf, '(A,A,A,F5.3)') 'Time scheme     : ', trim(str), &
            '   rho_infinity: ', this%rho_inf
    else
       write(log_buf, '(A,A)') 'Time scheme     : ', trim(str)
    end if
    call neko_log%message(log_buf)
    write(log_buf, '(A,A,A,I0)') 'Linear solver   : cg   preconditioner: ', &
         trim(this%pc_type), '   projection space: ', this%proj_size
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,ES10.3)') '                  max its: ', &
         this%ksp_max_iter, '   rel. tol: ', this%ksp_rel_tol
    call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,ES10.3,A,ES10.3)') &
         'Newton          : max its: ', this%newton_max_iter, &
         '   abs. tol: ', this%newton_abs_tol, '   rel. tol: ', &
         this%newton_rel_tol
    call neko_log%message(log_buf)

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
          end do
          call bc_traction%finalize()
          do m = 1, bc_traction%facet_node_msk(0)
             k = bc_traction%facet_node_msk(m)
             idx = nonlinear_index(k, lx, lx, lx)
             area = this%coef%get_area(idx(1), idx(2), idx(3), idx(4), &
                  bc_traction%facet(m))
             this%fdead_x(k) = this%fdead_x(k) + value(1) * area
             this%fdead_y(k) = this%fdead_y(k) + value(2) * area
             this%fdead_z(k) = this%fdead_z(k) + value(3) * area
          end do
          call bc_traction%free()
       case ('fsi_interface')
          do j = 1, size(zones)
             call this%bc_interface%mark_zone( &
                  this%msh%labeled_zones(zones(j)))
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
  end subroutine solid_setup_bcs

  !> Find the node nearest to a point, to monitor its displacement.
  subroutine solid_setup_monitor(this, point)
    class(solid_t), intent(inout) :: this
    real(kind=rp), intent(in) :: point(3)
    real(kind=rp) :: dist, dmin, dmin_glb
    integer :: i, imin, ierr, rank_glb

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

    this%has_monitor = .true.
    this%monitor_rank = rank_glb
    this%monitor_idx = imin
  end subroutine solid_setup_monitor

  !> Trial displacement of the monitored point.
  function solid_monitor_value(this) result(d)
    class(solid_t), intent(in) :: this
    real(kind=rp) :: d(3)
    integer :: ierr

    if (.not. this%has_monitor) then
       call neko_error("solid: no 'monitor_point' in the case file")
    end if
    d = 0.0_rp
    if (pe_rank .eq. this%monitor_rank) then
       d(1) = this%dx%x(this%monitor_idx, 1, 1, 1)
       d(2) = this%dy%x(this%monitor_idx, 1, 1, 1)
       d(3) = this%dz%x(this%monitor_idx, 1, 1, 1)
    end if
    call MPI_Allreduce(MPI_IN_PLACE, d, 3, MPI_REAL_PRECISION, MPI_SUM, &
         NEKO_COMM, ierr)
  end function solid_monitor_value

  !> Scaled L2 norm of an assembled vector field.
  function solid_norm(this, x, y, z) result(nrm)
    class(solid_t), intent(in) :: this
    real(kind=rp), intent(in) :: x(:), y(:), z(:)
    real(kind=rp) :: nrm
    integer :: n

    n = this%dm%size()
    nrm = glsc3(x, x, this%coef%mult, n) + glsc3(y, y, this%coef%mult, n) &
         + glsc3(z, z, this%coef%mult, n)
    nrm = sqrt(nrm / this%coef%volume)
  end function solid_norm

  !> Inner product of two vector fields, each node counted once.
  function solid_proj_dot(this, a, b) result(res)
    class(solid_t), intent(in) :: this
    real(kind=rp), intent(in) :: a(:, :), b(:, :)
    real(kind=rp) :: res
    integer :: n

    n = this%dm%size()
    res = glsc3(a(:, 1), b(:, 1), this%coef%mult, n) + &
         glsc3(a(:, 2), b(:, 2), this%coef%mult, n) + &
         glsc3(a(:, 3), b(:, 3), this%coef%mult, n)
  end function solid_proj_dot

  !> Make basis vector i orthonormal to the vectors before it in the tangent
  !! inner product, given B(i) = K_T X(i). A vector that is linearly
  !! dependent on the earlier ones is removed.
  subroutine solid_proj_orthonormalize(this, i)
    class(solid_t), intent(inout) :: this
    integer, intent(in) :: i
    real(kind=rp), parameter :: dep_tol = 1.0e-10_rp
    real(kind=rp) :: alpha, s, s0
    integer :: j

    s0 = this%proj_dot(this%proj_x(:, :, i), this%proj_b(:, :, i))
    do j = 1, i - 1
       alpha = this%proj_dot(this%proj_x(:, :, i), this%proj_b(:, :, j))
       this%proj_x(:, :, i) = this%proj_x(:, :, i) - &
            alpha * this%proj_x(:, :, j)
       this%proj_b(:, :, i) = this%proj_b(:, :, i) - &
            alpha * this%proj_b(:, :, j)
    end do
    s = this%proj_dot(this%proj_x(:, :, i), this%proj_b(:, :, i))
    if (s .gt. dep_tol * s0) then
       this%proj_x(:, :, i) = this%proj_x(:, :, i) / sqrt(s)
       this%proj_b(:, :, i) = this%proj_b(:, :, i) / sqrt(s)
    else
       ! Dependent: move the last vector into its place
       this%proj_x(:, :, i) = this%proj_x(:, :, this%proj_m)
       this%proj_b(:, :, i) = this%proj_b(:, :, this%proj_m)
       this%proj_m = this%proj_m - 1
    end if
  end subroutine solid_proj_orthonormalize

  !> Recompute B = K_T X with the current tangent and make the basis
  !! orthonormal for it again. The tangent changes with the deformation and
  !! with the time step, so this is done before every linear solve.
  subroutine solid_proj_refresh(this)
    class(solid_t), intent(inout) :: this
    integer :: i, n, m_old

    n = this%dm%size()
    do i = 1, this%proj_m
       call this%tangent%compute_vector(this%proj_b(:, 1, i), &
            this%proj_b(:, 2, i), this%proj_b(:, 3, i), &
            this%proj_x(:, 1, i), this%proj_x(:, 2, i), &
            this%proj_x(:, 3, i), this%coef, this%msh, this%Xh)
       call this%gs%op(this%proj_b(:, 1, i), n, GS_OP_ADD)
       call this%gs%op(this%proj_b(:, 2, i), n, GS_OP_ADD)
       call this%gs%op(this%proj_b(:, 3, i), n, GS_OP_ADD)
       call this%bc_projector%apply(this%proj_b(:, 1, i), &
            this%proj_b(:, 2, i), this%proj_b(:, 3, i), n)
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
  !! projection space, and K_T xbar is removed from the residual vectors
  !! rx, ry, rz.
  subroutine solid_proj_on(this)
    class(solid_t), intent(inout) :: this
    real(kind=rp) :: alpha
    integer :: i, n

    n = this%dm%size()
    this%proj_xbar = 0.0_rp
    do i = 1, this%proj_m
       alpha = glsc3(this%proj_x(:, 1, i), this%rx, this%coef%mult, n) + &
            glsc3(this%proj_x(:, 2, i), this%ry, this%coef%mult, n) + &
            glsc3(this%proj_x(:, 3, i), this%rz, this%coef%mult, n)
       this%proj_xbar = this%proj_xbar + alpha * this%proj_x(:, :, i)
       this%rx = this%rx - alpha * this%proj_b(:, 1, i)
       this%ry = this%ry - alpha * this%proj_b(:, 2, i)
       this%rz = this%rz - alpha * this%proj_b(:, 3, i)
    end do
  end subroutine solid_proj_on

  !> Add the solved increment ddx, ddy, ddz to the projection space. A full
  !! space is emptied first.
  subroutine solid_proj_add(this)
    class(solid_t), intent(inout) :: this
    integer :: m, n

    n = this%dm%size()
    if (this%proj_m .eq. this%proj_size) this%proj_m = 0
    this%proj_m = this%proj_m + 1
    m = this%proj_m
    this%proj_x(:, 1, m) = reshape(this%ddx%x, [n])
    this%proj_x(:, 2, m) = reshape(this%ddy%x, [n])
    this%proj_x(:, 3, m) = reshape(this%ddz%x, [n])
    call this%tangent%compute_vector(this%proj_b(:, 1, m), &
         this%proj_b(:, 2, m), this%proj_b(:, 3, m), &
         this%proj_x(:, 1, m), this%proj_x(:, 2, m), &
         this%proj_x(:, 3, m), this%coef, this%msh, this%Xh)
    call this%gs%op(this%proj_b(:, 1, m), n, GS_OP_ADD)
    call this%gs%op(this%proj_b(:, 2, m), n, GS_OP_ADD)
    call this%gs%op(this%proj_b(:, 3, m), n, GS_OP_ADD)
    call this%bc_projector%apply(this%proj_b(:, 1, m), &
         this%proj_b(:, 2, m), this%proj_b(:, 3, m), n)
    call this%proj_orthonormalize(m)
  end subroutine solid_proj_add

  !> Assembled residual of the trial state,
  !! R = c_m rho B a + F_int(d) - load_factor * (F_dead + F_interface),
  !! with zeros at the fixed nodes. Updates the displacement gradient H.
  !! @param dynamic Include the inertia term.
  !! @param load_factor Scaling of the external loads.
  subroutine solid_residual(this, dynamic, load_factor)
    class(solid_t), intent(inout) :: this
    logical, intent(in) :: dynamic
    real(kind=rp), intent(in) :: load_factor
    integer :: n

    n = this%dm%size()
    call solid_internal_force(this%rx, this%ry, this%rz, this%H, &
         this%dx%x, this%dy%x, this%dz%x, this%mat, this%coef)

    if (dynamic .and. this%time_scheme .eq. SOLID_GENALPHA) then
       ! Generalized-alpha, divided by 1 - alpha_f:
       ! M ((2 - rho_inf) a^{n+1} + (2 rho_inf - 1) a^n)
       ! + (P - f)^{n+1} + rho_inf (P - f)^n = 0
       this%sx = this%rx - load_factor * (this%fdead_x + this%fif_x)
       this%sy = this%ry - load_factor * (this%fdead_y + this%fif_y)
       this%sz = this%rz - load_factor * (this%fdead_z + this%fif_z)
       this%rx = this%rx + this%rho_inf * this%sx_n + &
            this%mat%rho * reshape(this%coef%B, [n]) * &
            reshape((2.0_rp - this%rho_inf) * this%acx%x + &
            (2.0_rp * this%rho_inf - 1.0_rp) * this%acx_n%x, [n])
       this%ry = this%ry + this%rho_inf * this%sy_n + &
            this%mat%rho * reshape(this%coef%B, [n]) * &
            reshape((2.0_rp - this%rho_inf) * this%acy%x + &
            (2.0_rp * this%rho_inf - 1.0_rp) * this%acy_n%x, [n])
       this%rz = this%rz + this%rho_inf * this%sz_n + &
            this%mat%rho * reshape(this%coef%B, [n]) * &
            reshape((2.0_rp - this%rho_inf) * this%acz%x + &
            (2.0_rp * this%rho_inf - 1.0_rp) * this%acz_n%x, [n])
    else if (dynamic) then
       this%rx = this%rx + this%mat%rho * reshape(this%coef%B, [n]) * &
            reshape(this%acx%x, [n])
       this%ry = this%ry + this%mat%rho * reshape(this%coef%B, [n]) * &
            reshape(this%acy%x, [n])
       this%rz = this%rz + this%mat%rho * reshape(this%coef%B, [n]) * &
            reshape(this%acz%x, [n])
    end if

    this%rx = this%rx - load_factor * (this%fdead_x + this%fif_x)
    this%ry = this%ry - load_factor * (this%fdead_y + this%fif_y)
    this%rz = this%rz - load_factor * (this%fdead_z + this%fif_z)

    if (dynamic .and. this%robin) then
       this%rx = this%rx + reshape(this%rob_diag, [n]) * &
            reshape(this%vx%x, [n]) - this%rob_fx
       this%ry = this%ry + reshape(this%rob_diag, [n]) * &
            reshape(this%vy%x, [n]) - this%rob_fy
       this%rz = this%rz + reshape(this%rob_diag, [n]) * &
            reshape(this%vz%x, [n]) - this%rob_fz
    end if

    call this%gs%op(this%rx, n, GS_OP_ADD)
    call this%gs%op(this%ry, n, GS_OP_ADD)
    call this%gs%op(this%rz, n, GS_OP_ADD)
    call this%bc_projector%apply(this%rx, this%ry, this%rz, n)
  end subroutine solid_residual

  !> Build the preconditioner for a given mass coefficient. It is built
  !! again whenever the coefficient changes, that is when the time step
  !! changes.
  !! @param c0 Coefficient of the mass term of the tangent.
  subroutine solid_pc_build(this, c0)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: c0
    integer :: c

    call cfill(this%coef%h2, c0 * this%mat%rho, this%dm%size())
    do c = 1, 3
       call precon_factory(this%pc(c)%pc, this%pc_type, this%coef, &
            this%bclst(c), this%pc_params)
    end do
    this%pc_mass_coef = c0
  end subroutine solid_pc_build

  !> Preconditioned conjugate gradient solve of K_T delta = r for the Newton
  !! increment (ddx, ddy, ddz), with the right-hand side in (rx, ry, rz) and
  !! a zero initial guess. Stops when the residual norm is below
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
      r(:, 1) = this%rx
      r(:, 2) = this%ry
      r(:, 3) = this%rz
      p = 0.0_rp
      rtz = 1.0_rp
      do iter = 1, this%ksp_max_iter
         do c = 1, 3
            call this%pc(c)%pc%solve(z(:, c), r(:, c), n)
         end do
         rtz_old = rtz
         rtz = this%proj_dot(r, z)
         beta = rtz / rtz_old
         if (iter .eq. 1) beta = 0.0_rp
         p = z + beta * p

         call this%tangent%compute_vector(w(:, 1), w(:, 2), w(:, 3), &
              p(:, 1), p(:, 2), p(:, 3), this%coef, this%msh, this%Xh)
         do c = 1, 3
            call this%gs%op(w(:, c), n, GS_OP_ADD)
         end do
         call this%bc_projector%apply(w(:, 1), w(:, 2), w(:, 3), n)

         pap = this%proj_dot(p, w)
         if (.not. (rtz .gt. 0.0_rp .and. pap .gt. 0.0_rp)) then
            write(log_buf, '(A,ES12.5,A,ES12.5)') &
                 'solid: conjugate gradient breakdown, r.z = ', rtz, &
                 ', p.Kp = ', pap
            call neko_error(trim(log_buf))
         end if
         alpha = rtz / pap
         this%ddx%x = this%ddx%x + alpha * reshape(p(:, 1), shape(this%ddx%x))
         this%ddy%x = this%ddy%x + alpha * reshape(p(:, 2), shape(this%ddy%x))
         this%ddz%x = this%ddz%x + alpha * reshape(p(:, 3), shape(this%ddz%x))
         r = r - alpha * w

         rnorm = this%norm(r(:, 1), r(:, 2), r(:, 3))
         if (rnorm .le. this%ksp_abs_tol) return
      end do
    end associate

    write(log_buf, '(A,I0,A,ES12.5)') &
         'solid: linear solve not converged after ', this%ksp_max_iter, &
         ' iterations, residual ', rnorm
    call neko_error(trim(log_buf))
  end subroutine solid_pcg

  !> Newton iteration on the trial displacement.
  !! @param dt Time step, unused for a static problem.
  !! @param dynamic Dynamics with the time scheme if true, statics otherwise.
  !! @param load_factor Scaling of the external loads.
  subroutine solid_newton(this, dt, dynamic, load_factor)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: dt
    logical, intent(in) :: dynamic
    real(kind=rp), intent(in) :: load_factor
    real(kind=rp) :: rnorm, fnorm, c0, newton_tol, b(0:2), beta, gamma
    integer :: it, n, cg_iter
    logical :: converged
    character(len=LOG_SIZE) :: log_buf

    n = this%dm%size()

    ! Reference norm: the assembled external load
    this%rx = load_factor * (this%fdead_x + this%fif_x)
    this%ry = load_factor * (this%fdead_y + this%fif_y)
    this%rz = load_factor * (this%fdead_z + this%fif_z)
    call this%gs%op(this%rx, n, GS_OP_ADD)
    call this%gs%op(this%ry, n, GS_OP_ADD)
    call this%gs%op(this%rz, n, GS_OP_ADD)
    call this%bc_projector%apply(this%rx, this%ry, this%rz, n)
    fnorm = this%norm(this%rx, this%ry, this%rz)

    c0 = 0.0_rp
    if (dynamic) then
       this%dt_trial = dt
       b = this%bdf_coeffs(dt)
       select case (this%time_scheme)
       case (SOLID_NEWMARK)
          c0 = 4.0_rp / dt**2
       case (SOLID_BDF2)
          c0 = (b(0) / dt)**2
       case (SOLID_GENALPHA)
          ! Chung and Hulbert (1993), written with rho_infinity
          beta = 1.0_rp / (1.0_rp + this%rho_inf)**2
          gamma = (3.0_rp - this%rho_inf) / (2.0_rp * (1.0_rp + this%rho_inf))
          c0 = (2.0_rp - this%rho_inf) / (beta * dt**2)
          if (this%robin) call neko_error('solid: the Robin interface ' // &
               'term is not available with generalized_alpha')
       end select
    end if

    ! Tangent operator and its preconditioner
    this%tangent%mass_coef = c0
    ! Robin term: dv/dd = 2 / dt for the Newmark scheme, b0 / dt for BDF2
    nullify(this%tangent%bdry)
    if (dynamic .and. this%robin) then
       this%tangent%bdry => this%rob_diag
       this%tangent%bdry_coef = 2.0_rp / dt
       if (this%time_scheme .eq. SOLID_BDF2) then
          this%tangent%bdry_coef = b(0) / dt
       end if
    end if
    if (c0 .ne. this%pc_mass_coef) call this%pc_build(c0)

    this%last_ksp_iter = 0
    converged = .false.
    do it = 1, this%newton_max_iter + 1
       if (dynamic .and. this%time_scheme .eq. SOLID_GENALPHA) then
          ! Newmark relations with the beta and gamma of generalized-alpha
          this%acx%x = (this%dx%x - this%dx_n%x - dt * this%vx_n%x) / &
               (beta * dt**2) - (0.5_rp / beta - 1.0_rp) * this%acx_n%x
          this%acy%x = (this%dy%x - this%dy_n%x - dt * this%vy_n%x) / &
               (beta * dt**2) - (0.5_rp / beta - 1.0_rp) * this%acy_n%x
          this%acz%x = (this%dz%x - this%dz_n%x - dt * this%vz_n%x) / &
               (beta * dt**2) - (0.5_rp / beta - 1.0_rp) * this%acz_n%x
          this%vx%x = this%vx_n%x + dt * ((1.0_rp - gamma) * this%acx_n%x + &
               gamma * this%acx%x)
          this%vy%x = this%vy_n%x + dt * ((1.0_rp - gamma) * this%acy_n%x + &
               gamma * this%acy%x)
          this%vz%x = this%vz_n%x + dt * ((1.0_rp - gamma) * this%acz_n%x + &
               gamma * this%acz%x)
       else if (dynamic .and. this%time_scheme .eq. SOLID_BDF2) then
          ! BDF2 for the velocity and for the acceleration
          this%vx%x = (b(0) * this%dx%x + b(1) * this%dx_n%x + &
               b(2) * this%dx_nm%x) / dt
          this%vy%x = (b(0) * this%dy%x + b(1) * this%dy_n%x + &
               b(2) * this%dy_nm%x) / dt
          this%vz%x = (b(0) * this%dz%x + b(1) * this%dz_n%x + &
               b(2) * this%dz_nm%x) / dt
          this%acx%x = (b(0) * this%vx%x + b(1) * this%vx_n%x + &
               b(2) * this%vx_nm%x) / dt
          this%acy%x = (b(0) * this%vy%x + b(1) * this%vy_n%x + &
               b(2) * this%vy_nm%x) / dt
          this%acz%x = (b(0) * this%vz%x + b(1) * this%vz_n%x + &
               b(2) * this%vz_nm%x) / dt
       else if (dynamic) then
          ! Newmark, beta = 1/4, gamma = 1/2
          this%acx%x = c0 * (this%dx%x - this%dx_n%x) - &
               (4.0_rp / dt) * this%vx_n%x - this%acx_n%x
          this%acy%x = c0 * (this%dy%x - this%dy_n%x) - &
               (4.0_rp / dt) * this%vy_n%x - this%acy_n%x
          this%acz%x = c0 * (this%dz%x - this%dz_n%x) - &
               (4.0_rp / dt) * this%vz_n%x - this%acz_n%x
          this%vx%x = this%vx_n%x + 0.5_rp * dt * (this%acx_n%x + this%acx%x)
          this%vy%x = this%vy_n%x + 0.5_rp * dt * (this%acy_n%x + this%acy%x)
          this%vz%x = this%vz_n%x + 0.5_rp * dt * (this%acz_n%x + this%acz%x)
       end if

       call this%residual(dynamic, load_factor)
       rnorm = this%norm(this%rx, this%ry, this%rz)
       if (it .eq. 1) this%last_res_start = rnorm

       newton_tol = max(this%newton_abs_tol, this%newton_rel_tol * fnorm)
       if (rnorm .le. newton_tol) then
          converged = .true.
          this%last_newton_iter = it - 1
          this%last_res_final = rnorm
          exit
       end if
       if (it .gt. this%newton_max_iter) exit

       ! K_T delta = -R, solved to a tolerance relative to the residual, but
       ! not further than a tenth of what Newton itself has to reach
       this%rx = -this%rx
       this%ry = -this%ry
       this%rz = -this%rz
       this%ksp_abs_tol = max(this%ksp_rel_tol * rnorm, 0.1_rp * newton_tol)
       ! Take the part of the increment that lies in the space of the
       ! previous increments, and solve only for the rest, if it is above
       ! the tolerance
       if (this%proj_size .gt. 0) then
          call this%proj_refresh()
          call this%proj_on()
          rnorm = this%norm(this%rx, this%ry, this%rz)
       end if

       this%ddx%x = 0.0_rp
       this%ddy%x = 0.0_rp
       this%ddz%x = 0.0_rp
       if (rnorm .gt. this%ksp_abs_tol) then
          call this%pcg(cg_iter)
          this%last_ksp_iter = this%last_ksp_iter + cg_iter
          if (this%proj_size .gt. 0) call this%proj_add()
       end if
       if (this%proj_size .gt. 0) then
          this%ddx%x = this%ddx%x + reshape(this%proj_xbar(:, 1), &
               shape(this%ddx%x))
          this%ddy%x = this%ddy%x + reshape(this%proj_xbar(:, 2), &
               shape(this%ddy%x))
          this%ddz%x = this%ddz%x + reshape(this%proj_xbar(:, 3), &
               shape(this%ddz%x))
       end if

       this%dx%x = this%dx%x + this%ddx%x
       this%dy%x = this%dy%x + this%ddy%x
       this%dz%x = this%dz%x + this%ddz%x
    end do

    if (.not. converged) then
       write(log_buf, '(A,ES12.5,A,ES12.5)') &
            'solid: Newton not converged, residual ', rnorm, &
            ' load norm ', fnorm
       call neko_error(trim(log_buf))
    end if

    ! Velocity handed to the fluid
    if (dynamic .and. this%time_scheme .eq. SOLID_GENALPHA) then
       this%vfx%x = (b(0) * this%dx%x + b(1) * this%dx_n%x + &
            b(2) * this%dx_nm%x) / dt
       this%vfy%x = (b(0) * this%dy%x + b(1) * this%dy_n%x + &
            b(2) * this%dy_nm%x) / dt
       this%vfz%x = (b(0) * this%dz%x + b(1) * this%dz_n%x + &
            b(2) * this%dz_nm%x) / dt
    else if (dynamic) then
       this%vfx%x = this%vx%x
       this%vfy%x = this%vy%x
       this%vfz%x = this%vz%x
    end if
  end subroutine solid_newton

  !> Solve for the trial state at the new time level, starting from the
  !! current trial displacement. The committed state is not changed.
  !! @param dt Time step.
  subroutine solid_solve_trial(this, dt)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: dt

    call this%newton(dt, .true., 1.0_rp)
  end subroutine solid_solve_trial

  !> Solve the static problem with incremental loading.
  subroutine solid_solve_static(this)
    class(solid_t), intent(inout), target :: this
    integer :: i
    character(len=LOG_SIZE) :: log_buf

    do i = 1, this%load_steps
       call this%newton(0.0_rp, .false., &
            real(i, kind=rp) / real(this%load_steps, kind=rp))
       write(log_buf, '(A,I0,A,I0,A,I0,A,I0)') 'Solid static load step ', &
            i, '/', this%load_steps, ': Newton ', this%last_newton_iter, &
            ', CG ', this%last_ksp_iter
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

    this%dx_nm%x = this%dx_n%x
    this%dy_nm%x = this%dy_n%x
    this%dz_nm%x = this%dz_n%x
    this%vx_nm%x = this%vx_n%x
    this%vy_nm%x = this%vy_n%x
    this%vz_nm%x = this%vz_n%x
    this%dt_prev = this%dt_trial
    this%n_commit = this%n_commit + 1
    if (this%time_scheme .eq. SOLID_GENALPHA) then
       this%sx_n = this%sx
       this%sy_n = this%sy
       this%sz_n = this%sz
    end if

    this%dx_n%x = this%dx%x
    this%dy_n%x = this%dy%x
    this%dz_n%x = this%dz%x
    this%vx_n%x = this%vx%x
    this%vy_n%x = this%vy%x
    this%vz_n%x = this%vz%x
    this%acx_n%x = this%acx%x
    this%acy_n%x = this%acy%x
    this%acz_n%x = this%acz%x
    this%chkp_state(1) = this%dt_prev
    this%chkp_state(2) = real(this%n_commit, kind=rp)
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

    call payload%add_array('solid_dx_n', this%dx_n%x, nglb, offset)
    call payload%add_array('solid_dy_n', this%dy_n%x, nglb, offset)
    call payload%add_array('solid_dz_n', this%dz_n%x, nglb, offset)
    call payload%add_array('solid_vx_n', this%vx_n%x, nglb, offset)
    call payload%add_array('solid_vy_n', this%vy_n%x, nglb, offset)
    call payload%add_array('solid_vz_n', this%vz_n%x, nglb, offset)
    call payload%add_array('solid_acx_n', this%acx_n%x, nglb, offset)
    call payload%add_array('solid_acy_n', this%acy_n%x, nglb, offset)
    call payload%add_array('solid_acz_n', this%acz_n%x, nglb, offset)
    call payload%add_array('solid_dx_nm', this%dx_nm%x, nglb, offset)
    call payload%add_array('solid_dy_nm', this%dy_nm%x, nglb, offset)
    call payload%add_array('solid_dz_nm', this%dz_nm%x, nglb, offset)
    call payload%add_array('solid_vx_nm', this%vx_nm%x, nglb, offset)
    call payload%add_array('solid_vy_nm', this%vy_nm%x, nglb, offset)
    call payload%add_array('solid_vz_nm', this%vz_nm%x, nglb, offset)
    if (this%time_scheme .eq. SOLID_GENALPHA) then
       call payload%add_array('solid_sx_n', this%sx_n, nglb, offset)
       call payload%add_array('solid_sy_n', this%sy_n, nglb, offset)
       call payload%add_array('solid_sz_n', this%sz_n, nglb, offset)
    end if
    this%chkp_state(3) = real(this%time_scheme, kind=rp)
    call payload%add_array('solid_state', this%chkp_state, &
         replicated = .true.)
  end subroutine solid_register_checkpoint

  !> Continue from the committed state read from a checkpoint.
  subroutine solid_restart(this)
    class(solid_t), intent(inout) :: this

    if (nint(this%chkp_state(3)) .ne. this%time_scheme) then
       call neko_error('solid: the checkpoint was written with another ' // &
            'time scheme')
    end if
    this%dt_prev = this%chkp_state(1)
    this%n_commit = nint(this%chkp_state(2))

    this%dx%x = this%dx_n%x
    this%dy%x = this%dy_n%x
    this%dz%x = this%dz_n%x
    this%vx%x = this%vx_n%x
    this%vy%x = this%vy_n%x
    this%vz%x = this%vz_n%x
    this%acx%x = this%acx_n%x
    this%acy%x = this%acy_n%x
    this%acz%x = this%acz_n%x

    ! Displacement gradient of this state, which the interface load of the
    ! next solve is formed with
    call solid_internal_force(this%rx, this%ry, this%rz, this%H, &
         this%dx%x, this%dy%x, this%dz%x, this%mat, this%coef)
  end subroutine solid_restart

  !> Set the interface load from the Cauchy stress of the fluid.
  !! @details The load on the solid is \f$ \sigma_f \, n \, da \f$ with n
  !! the outward normal of the deformed solid. By Nanson's formula
  !! \f$ n \, da = J F^{-T} N \, dA \f$, evaluated with the trial
  !! deformation gradient. The linear material uses F = I.
  !! @param sig Fluid Cauchy stress at the interface facet nodes,
  !! sig(:, m) = (s11, s22, s33, s12, s13, s23).
  subroutine solid_set_interface_stress(this, sig)
    class(solid_t), intent(inout) :: this
    real(kind=rp), intent(in) :: sig(6, this%n_if)
    real(kind=rp) :: F(3, 3), cof(3, 3), nda(3), nrm(3), area, t(3)
    integer :: m, k, idx(4), lx, i

    lx = this%Xh%lx
    this%fif_x = 0.0_rp
    this%fif_y = 0.0_rp
    this%fif_z = 0.0_rp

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
          F = this%H(:, :, idx(1), idx(2), idx(3), idx(4))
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

       this%fif_x(k) = this%fif_x(k) + t(1)
       this%fif_y(k) = this%fif_y(k) + t(2)
       this%fif_z(k) = this%fif_z(k) + t(3)
    end do
  end subroutine solid_set_interface_stress

  !> Robin term on the FSI interface: the solid feels the traction
  !! alpha * (v_fluid - v) in addition to the fluid stress. It vanishes
  !! when the solid and the fluid velocity agree.
  !! @param alpha Coefficient, mass per area and time.
  !! @param vf Fluid velocity at the interface facet nodes.
  subroutine solid_set_interface_robin(this, alpha, vf)
    class(solid_t), intent(inout) :: this
    real(kind=rp), intent(in) :: alpha
    real(kind=rp), intent(in) :: vf(3, this%n_if)
    real(kind=rp) :: area
    integer :: m, k, idx(4), lx

    lx = this%Xh%lx
    this%robin = alpha .gt. 0.0_rp
    this%rob_diag = 0.0_rp
    this%rob_fx = 0.0_rp
    this%rob_fy = 0.0_rp
    this%rob_fz = 0.0_rp
    do m = 1, this%n_if
       k = this%bc_interface%facet_node_msk(m)
       idx = nonlinear_index(k, lx, lx, lx)
       area = this%coef%get_area(idx(1), idx(2), idx(3), idx(4), &
            this%bc_interface%facet(m))
       this%rob_diag(idx(1), idx(2), idx(3), idx(4)) = &
            this%rob_diag(idx(1), idx(2), idx(3), idx(4)) + alpha * area
       this%rob_fx(k) = this%rob_fx(k) + alpha * area * vf(1, m)
       this%rob_fy(k) = this%rob_fy(k) + alpha * area * vf(2, m)
       this%rob_fz(k) = this%rob_fz(k) + alpha * area * vf(3, m)
    end do
  end subroutine solid_set_interface_robin

  !> Write the displacement to output number `counter` of an fld series.
  !! @param fname File name, e.g. `solid.fld`.
  !! @param counter Output number, from 0. Output 0 holds the mesh.
  !! @param t Time.
  subroutine solid_write_fields(this, fname, t, counter)
    class(solid_t), intent(inout), target :: this
    character(len=*), intent(in) :: fname
    real(kind=rp), intent(in) :: t
    integer, intent(in) :: counter
    type(file_t) :: out_file
    type(field_list_t) :: list

    call list%init(3)
    call list%assign_to_field(1, this%dx)
    call list%assign_to_field(2, this%dy)
    call list%assign_to_field(3, this%dz)
    call out_file%init(fname)
    ! The displacement goes in the velocity slot, so that a viewer can
    ! displace the reference mesh by it.
    select type (ft => out_file%file_type)
    type is (fld_file_t)
       ft%skip_velocity = .false.
    class default
       call neko_error('The solid output must be an fld file')
    end select
    ! The fld writer increments its counter before it writes
    call out_file%set_counter(counter - 1)
    call out_file%write(list, t)
    call out_file%free()
    call list%free()
  end subroutine solid_write_fields

  !> Write the fields to solid.fld if step `tstep` is an output step
  !! (`output_every`).
  subroutine solid_output(this, t, tstep)
    class(solid_t), intent(inout), target :: this
    real(kind=rp), intent(in) :: t
    integer, intent(in) :: tstep

    if (this%output_every .eq. 0) return
    if (mod(tstep, this%output_every) .ne. 0) return
    call this%write_fields('solid.fld', t, this%output_count)
    this%output_count = this%output_count + 1
  end subroutine solid_output

  !> Destructor.
  subroutine solid_free(this)
    class(solid_t), intent(inout) :: this
    integer :: c

    do c = 1, 3
       if (allocated(this%pc(c)%pc)) then
          call this%pc(c)%pc%free()
          deallocate(this%pc(c)%pc)
       end if
    end do
    if (allocated(this%cg_r)) deallocate(this%cg_r)
    if (allocated(this%cg_z)) deallocate(this%cg_z)
    if (allocated(this%cg_p)) deallocate(this%cg_p)
    if (allocated(this%cg_w)) deallocate(this%cg_w)
    call this%bc_projector%free()
    do c = 1, 3
       call this%bclst(c)%free()
       call this%bc_fixed(c)%free()
    end do
    call this%bc_interface%free()
    nullify(this%tangent%H)
    nullify(this%tangent%mat)
    if (allocated(this%H)) deallocate(this%H)
    if (allocated(this%proj_x)) deallocate(this%proj_x)
    if (allocated(this%proj_b)) deallocate(this%proj_b)
    if (allocated(this%proj_xbar)) deallocate(this%proj_xbar)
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
    call this%vfy%free()
    call this%vfz%free()
    if (allocated(this%sx)) deallocate(this%sx, this%sy, this%sz)
    if (allocated(this%sx_n)) deallocate(this%sx_n, this%sy_n, this%sz_n)
    call this%dx_nm%free()
    call this%dy_nm%free()
    call this%dz_nm%free()
    call this%vx_nm%free()
    call this%vy_nm%free()
    call this%vz_nm%free()
    call this%acy_n%free()
    call this%acz_n%free()
    call this%ddx%free()
    call this%ddy%free()
    call this%ddz%free()
    call this%coef%free()
    call this%gs%free()
    call this%dm%free()
    call this%Xh%free()
    call this%msh%free()
  end subroutine solid_free

end module solid
