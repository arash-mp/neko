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
! LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
! OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
! SUCH DAMAGE.
!
!> Defines an output for a solid
module solid_output
  use num_types, only : dp
  use solid, only : solid_t
  use field_list, only : field_list_t
  use neko_config, only : NEKO_BCKND_DEVICE
  use device, only : DEVICE_TO_HOST
  use output, only : output_t
  use fld_file, only : fld_file_t
  use utils, only : neko_error
  implicit none
  private

  !> Solid output: the velocity and the displacement, as an fld series on
  !! the reference mesh of the solid. Scheduled by the output controller of
  !! the case, like the fluid output.
  !! @details The velocity is the one handed to the fluid at the interface
  !! (`vfx`, `vfy`, `vfz` of the solid). It is the velocity of the time
  !! scheme of the solid for Newmark and BDF2, and the BDF2 derivative of
  !! the displacement for generalized-alpha.
  !! An incompressible solid also writes its pressure: the mean pressure,
  !! \f$ -\mathrm{tr}\, \sigma / 3 \f$ of the Cauchy stress, as the
  !! pressure of the file, and the pressure unknown p of the solver as a
  !! fourth scalar. With the Neo-Hookean law
  !! \f$ \sigma = \mu (B - I) / J - p I \f$, so the two differ by
  !! \f$ \mu (\mathrm{tr}\, B - 3) / (3 J) \f$.
  type, public, extends(output_t) :: solid_output_t
     !> vfx, vfy, vfz, dx, dy, dz, and for an incompressible solid the
     !! mean pressure in front and the pressure unknown at the end
     type(field_list_t) :: fields
     !> The solid, which forms the pressure fields of a sample.
     type(solid_t), pointer :: solid => null()
   contains
     procedure, pass(this) :: init => solid_output_init
     procedure, pass(this) :: sample => solid_output_sample
     procedure, pass(this) :: free => solid_output_free
  end type solid_output_t

contains

  !> Constructor.
  !! @param precision Output precision (sp or dp).
  !! @param solid The solid.
  !! @param name File name without suffix.
  !! @param path Output directory, with a trailing slash, or empty.
  subroutine solid_output_init(this, precision, solid, name, path)
    class(solid_output_t), intent(inout) :: this
    integer, intent(in) :: precision
    type(solid_t), intent(inout), target :: solid
    character(len=*), intent(in) :: name
    character(len=*), intent(in) :: path
    character(len=1024) :: fname
    integer :: i0

    fname = trim(path) // trim(name) // '.fld'
    call this%init_base(fname, precision)

    this%solid => solid
    ! i0: number of fields in front of the velocity
    i0 = 0
    if (solid%mat%incompressible) i0 = 1
    call this%fields%init(6 + 2 * i0)
    call this%fields%assign_to_field(i0 + 1, solid%vfx)
    call this%fields%assign_to_field(i0 + 2, solid%vfy)
    call this%fields%assign_to_field(i0 + 3, solid%vfz)
    call this%fields%assign_to_field(i0 + 4, solid%dx)
    call this%fields%assign_to_field(i0 + 5, solid%dy)
    call this%fields%assign_to_field(i0 + 6, solid%dz)
    if (solid%mat%incompressible) then
       call this%fields%assign_to_field(1, solid%p_mean)
       call this%fields%assign_to_field(8, solid%p_nodes)
    end if
  end subroutine solid_output_init

  !> Destructor.
  subroutine solid_output_free(this)
    class(solid_output_t), intent(inout) :: this

    call this%free_base()
    call this%fields%free()
    nullify(this%solid)
  end subroutine solid_output_free

  !> Write the velocity and the displacement at time @a t, and the
  !! pressure of an incompressible solid.
  subroutine solid_output_sample(this, t)
    class(solid_output_t), intent(inout) :: this
    real(kind=dp), intent(in) :: t

    if (this%solid%mat%incompressible) call this%solid%output_pressure()
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call this%fields%copy_from(DEVICE_TO_HOST, .true.)
    end if

    select type (ft => this%file_%file_type)
    type is (fld_file_t)
       ! The velocity handed to the fluid goes in the velocity slot and
       ! the displacement components in the scalars s1, s2, s3. The mean
       ! pressure of an incompressible solid goes in the pressure slot
       ! and its pressure unknown in the scalar s4.
       ft%skip_pressure = .not. this%solid%mat%incompressible
       ft%skip_velocity = .false.
       ft%skip_temperature = .true.
       call ft%write(this%fields, t)
    class default
       call neko_error('The solid output must be an fld file')
    end select
  end subroutine solid_output_sample

end module solid_output
