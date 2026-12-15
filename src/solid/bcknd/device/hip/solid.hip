/*
 Copyright (c) 2026, The Neko Authors
 All rights reserved.

 Redistribution and use in source and binary forms, with or without
 modification, are permitted provided that the following conditions
 are met:

   * Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.

   * Redistributions in binary form must reproduce the above
     copyright notice, this list of conditions and the following
     disclaimer in the documentation and/or other materials provided
     with the distribution.

   * Neither the name of the authors nor the names of its
     contributors may be used to endorse or promote products derived
     from this software without specific prior written permission.

 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 POSSIBILITY OF SUCH DAMAGE.
*/

#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <hip/hip_runtime.h>
#include <device/device_config.h>
#include <device/hip/check.h>
#include "solid_kernel.h"

extern "C" {

  /**
   * Fortran wrapper for device HIP solid internal force
   */
  void hip_solid_internal_force(void *fu, void *fv, void *fw, void *h,
                                 void *u, void *v, void *w, void *dx,
                                 void *drdx, void *drdy, void *drdz,
                                 void *dsdx, void *dsdy, void *dsdz,
                                 void *dtdx, void *dtdy, void *dtdz,
                                 void *jacinv, void *w3,
                                 int *law, real *lambda, real *mu,
                                 real *c1, real *c2, real *kappa,
                                 int *nelv, int *lx) {

    const dim3 nthrds((*lx), (*lx), 1);
    const dim3 nblcks((*nelv), 1, 1);

#define CASE(LX)                                                  \
    case LX:                                                      \
      hipLaunchKernelGGL(                                         \
       HIP_KERNEL_NAME(solid_stress_divergence_kernel<real, LX, 0>), \
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,            \
       (real *) fu, (real *) fv, (real *) fw, (real *) h,        \
       (real *) u, (real *) v, (real *) w, (real *) dx,          \
       (real *) drdx, (real *) drdy, (real *) drdz,              \
       (real *) dsdx, (real *) dsdy, (real *) dsdz,              \
       (real *) dtdx, (real *) dtdy, (real *) dtdz,              \
       (real *) jacinv, (real *) w3, *law, *lambda, *mu,   \
       *c1, *c2, *kappa, (real) 0.0);                       \
      HIP_CHECK(hipGetLastError());                               \
      break

    switch(*lx) {
      CASE(2);
      CASE(3);
      CASE(4);
      CASE(5);
      CASE(6);
      CASE(7);
      CASE(8);
      CASE(9);
      CASE(10);
      CASE(11);
      CASE(12);
      CASE(13);
      CASE(14);
      CASE(15);
      CASE(16);
      default:
        {
          fprintf(stderr, __FILE__ ": size not supported: %d\n", *lx);
          exit(1);
        }
    }
#undef CASE
  }

  /**
   * Fortran wrapper for device HIP solid tangent stiffness (mode 1), with the
   * viscous term of coefficient visc, or the viscous force of a velocity
   * field added to the result (mode 2)
   */
  void hip_solid_tangent_apply(void *fu, void *fv, void *fw, void *h,
                                 void *u, void *v, void *w, void *dx,
                                 void *drdx, void *drdy, void *drdz,
                                 void *dsdx, void *dsdy, void *dsdz,
                                 void *dtdx, void *dtdy, void *dtdz,
                                 void *jacinv, void *w3,
                                 int *law, real *lambda, real *mu,
                                 real *c1, real *c2, real *kappa,
                                 real *visc, int *mode,
                                 int *nelv, int *lx) {

    const dim3 nthrds((*lx), (*lx), 1);
    const dim3 nblcks((*nelv), 1, 1);

#define CASE(LX)                                                  \
    case LX:                                                      \
      if (*mode == 1) {                                           \
      hipLaunchKernelGGL(                                         \
       HIP_KERNEL_NAME(solid_stress_divergence_kernel<real, LX, 1>), \
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,            \
       (real *) fu, (real *) fv, (real *) fw, (real *) h,        \
       (real *) u, (real *) v, (real *) w, (real *) dx,          \
       (real *) drdx, (real *) drdy, (real *) drdz,              \
       (real *) dsdx, (real *) dsdy, (real *) dsdz,              \
       (real *) dtdx, (real *) dtdy, (real *) dtdz,              \
       (real *) jacinv, (real *) w3, *law, *lambda, *mu,   \
       *c1, *c2, *kappa, *visc);                            \
      } else {                                                    \
      hipLaunchKernelGGL(                                         \
       HIP_KERNEL_NAME(solid_stress_divergence_kernel<real, LX, 2>), \
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,            \
       (real *) fu, (real *) fv, (real *) fw, (real *) h,        \
       (real *) u, (real *) v, (real *) w, (real *) dx,          \
       (real *) drdx, (real *) drdy, (real *) drdz,              \
       (real *) dsdx, (real *) dsdy, (real *) dsdz,              \
       (real *) dtdx, (real *) dtdy, (real *) dtdz,              \
       (real *) jacinv, (real *) w3, *law, *lambda, *mu,   \
       *c1, *c2, *kappa, *visc);                            \
      }                                                           \
      HIP_CHECK(hipGetLastError());                               \
      break

    switch(*lx) {
      CASE(2);
      CASE(3);
      CASE(4);
      CASE(5);
      CASE(6);
      CASE(7);
      CASE(8);
      CASE(9);
      CASE(10);
      CASE(11);
      CASE(12);
      CASE(13);
      CASE(14);
      CASE(15);
      CASE(16);
      default:
        {
          fprintf(stderr, __FILE__ ": size not supported: %d\n", *lx);
          exit(1);
        }
    }
#undef CASE
  }

  /**
   * Fortran wrapper for the first step of the Chebyshev smoother of the solid
   */
  void hip_solid_cheby_start(void *z1, void *z2, void *z3,
                               void *d1, void *d2, void *d3,
                               void *r1, void *r2, void *r3,
                               void *dinv1, void *dinv2, void *dinv3,
                               real *b, int *n) {

    const dim3 nthrds(1024, 1, 1);
    const dim3 nblcks(((*n) + 1024 - 1) / 1024, 1, 1);

    hipLaunchKernelGGL(
       HIP_KERNEL_NAME(solid_cheby_start_kernel<real>),
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,
       (real *) z1, (real *) z2, (real *) z3,
       (real *) d1, (real *) d2, (real *) d3,
       (real *) r1, (real *) r2, (real *) r3,
       (real *) dinv1, (real *) dinv2, (real *) dinv3, *b, *n);
    HIP_CHECK(hipGetLastError());
  }

  /**
   * Fortran wrapper for a step of the Chebyshev smoother of the solid
   */
  void hip_solid_cheby_step(void *z1, void *z2, void *z3,
                              void *d1, void *d2, void *d3,
                              void *r1, void *r2, void *r3,
                              void *w1, void *w2, void *w3,
                              void *dinv1, void *dinv2, void *dinv3,
                              real *a, real *b, int *n) {

    const dim3 nthrds(1024, 1, 1);
    const dim3 nblcks(((*n) + 1024 - 1) / 1024, 1, 1);

    hipLaunchKernelGGL(
       HIP_KERNEL_NAME(solid_cheby_step_kernel<real>),
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,
       (real *) z1, (real *) z2, (real *) z3,
       (real *) d1, (real *) d2, (real *) d3,
       (real *) r1, (real *) r2, (real *) r3,
       (real *) w1, (real *) w2, (real *) w3,
       (real *) dinv1, (real *) dinv2, (real *) dinv3, *a, *b, *n);
    HIP_CHECK(hipGetLastError());
  }

}
