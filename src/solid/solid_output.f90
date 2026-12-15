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

  !> Solid output: the displacement, as an fld series on the reference
  !! mesh of the solid. Scheduled by the output controller of the case,
  !! like the fluid output.
  type, public, extends(output_t) :: solid_output_t
     type(field_list_t) :: displacement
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
    type(solid_t), intent(in), target :: solid
    character(len=*), intent(in) :: name
    character(len=*), intent(in) :: path
    character(len=1024) :: fname

    fname = trim(path) // trim(name) // '.fld'
    call this%init_base(fname, precision)

    call this%displacement%init(3)
    call this%displacement%assign_to_field(1, solid%dx)
    call this%displacement%assign_to_field(2, solid%dy)
    call this%displacement%assign_to_field(3, solid%dz)
  end subroutine solid_output_init

  !> Destructor.
  subroutine solid_output_free(this)
    class(solid_output_t), intent(inout) :: this

    call this%free_base()
    call this%displacement%free()
  end subroutine solid_output_free

  !> Write the displacement at time @a t.
  subroutine solid_output_sample(this, t)
    class(solid_output_t), intent(inout) :: this
    real(kind=dp), intent(in) :: t

    if (NEKO_BCKND_DEVICE .eq. 1) then
       call this%displacement%copy_from(DEVICE_TO_HOST, .true.)
    end if

    select type (ft => this%file_%file_type)
    type is (fld_file_t)
       ! The displacement goes in the velocity slot, so that a viewer can
       ! displace the reference mesh by it.
       ft%skip_velocity = .false.
       call ft%write(this%displacement, t)
    class default
       call neko_error('The solid output must be an fld file')
    end select
  end subroutine solid_output_sample

end module solid_output
