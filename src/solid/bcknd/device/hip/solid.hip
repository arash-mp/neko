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
       *c1, *c2, *kappa, (real) 0.0,                        \
       (real *) NULL, (real *) NULL, (real *) NULL, (real) 0.0);  \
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
       *c1, *c2, *kappa, *visc,                             \
       (real *) NULL, (real *) NULL, (real *) NULL, (real) 0.0);  \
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
       *c1, *c2, *kappa, *visc,                             \
       (real *) NULL, (real *) NULL, (real *) NULL, (real) 0.0);  \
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
   * Fortran wrapper for device HIP internal force of an incompressible
   * solid, with the volume constraint at the nodes in c
   */
  void hip_solid_mixed_force(void *fu, void *fv, void *fw, void *c, void *h,
                              void *u, void *v, void *w, void *p, void *dx,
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
       HIP_KERNEL_NAME(solid_stress_divergence_kernel<real, LX, 3>), \
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,            \
       (real *) fu, (real *) fv, (real *) fw, (real *) h,        \
       (real *) u, (real *) v, (real *) w, (real *) dx,          \
       (real *) drdx, (real *) drdy, (real *) drdz,              \
       (real *) dsdx, (real *) dsdy, (real *) dsdz,              \
       (real *) dtdx, (real *) dtdy, (real *) dtdz,              \
       (real *) jacinv, (real *) w3, *law, *lambda, *mu,         \
       *c1, *c2, *kappa, (real) 0.0,                       \
       (real *) p, (real *) NULL, (real *) c, (real) 0.0); \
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
   * Fortran wrapper for device HIP tangent of an incompressible solid
   * applied to an increment of the displacement and of the pressure q, with
   * the pressure part of the result at the nodes in c and the mass term of
   * coefficient mass
   */
  void hip_solid_mixed_tangent(void *fu, void *fv, void *fw, void *c,
                                void *h, void *u, void *v, void *w,
                                void *p, void *q, void *dx,
                                void *drdx, void *drdy, void *drdz,
                                void *dsdx, void *dsdy, void *dsdz,
                                void *dtdx, void *dtdy, void *dtdz,
                                void *jacinv, void *w3,
                                int *law, real *lambda, real *mu,
                                real *c1, real *c2, real *kappa,
                                real *visc, real *mass,
                                int *nelv, int *lx) {

    const dim3 nthrds((*lx), (*lx), 1);
    const dim3 nblcks((*nelv), 1, 1);

#define CASE(LX)                                                  \
    case LX:                                                      \
      hipLaunchKernelGGL(                                         \
       HIP_KERNEL_NAME(solid_stress_divergence_kernel<real, LX, 4>), \
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,            \
       (real *) fu, (real *) fv, (real *) fw, (real *) h,        \
       (real *) u, (real *) v, (real *) w, (real *) dx,          \
       (real *) drdx, (real *) drdy, (real *) drdz,              \
       (real *) dsdx, (real *) dsdy, (real *) dsdz,              \
       (real *) dtdx, (real *) dtdy, (real *) dtdz,              \
       (real *) jacinv, (real *) w3, *law, *lambda, *mu,         \
       *c1, *c2, *kappa, *visc,                            \
       (real *) p, (real *) q, (real *) c, *mass);         \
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
   * Fortran wrapper for the volume ratio of the solid at n nodes
   */
  void hip_solid_volume_ratio(void *jv, void *h, int *n) {

    const dim3 nthrds(1024, 1, 1);
    const dim3 nblcks(((*n) + 1024 - 1) / 1024, 1, 1);

    hipLaunchKernelGGL(
       HIP_KERNEL_NAME(solid_volume_ratio_kernel<real>),
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,
       (real *) jv, (real *) h, *n);
    HIP_CHECK(hipGetLastError());
  }

  /**
   * Fortran wrapper for device HIP force of the pressure q at the
   * displacement gradient h
   */
  void hip_solid_pressure_force(void *fu, void *fv, void *fw,
                                void *q, void *h, void *dx,
                                void *drdx, void *drdy, void *drdz,
                                void *dsdx, void *dsdy, void *dsdz,
                                void *dtdx, void *dtdy, void *dtdz,
                                void *jacinv, void *w3,
                                int *nelv, int *lx) {

    const dim3 nthrds((*lx), (*lx), 1);
    const dim3 nblcks((*nelv), 1, 1);

#define CASE(LX)                                                  \
    case LX:                                                      \
      hipLaunchKernelGGL(                                         \
       HIP_KERNEL_NAME(solid_stress_divergence_kernel<real, LX, 5>), \
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,            \
       (real *) fu, (real *) fv, (real *) fw, (real *) h,        \
       (real *) NULL, (real *) NULL, (real *) NULL, (real *) dx, \
       (real *) drdx, (real *) drdy, (real *) drdz,              \
       (real *) dsdx, (real *) dsdy, (real *) dsdz,              \
       (real *) dtdx, (real *) dtdy, (real *) dtdz,              \
       (real *) jacinv, (real *) w3, 0, (real) 0.0, (real) 0.0,  \
       (real) 0.0, (real) 0.0, (real) 0.0, (real) 0.0,           \
       (real *) NULL, (real *) q, (real *) NULL, (real) 0.0);    \
      HIP_CHECK(hipGetLastError()); \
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
   * Fortran wrapper for device HIP volume rate of (u, v, w) at the
   * displacement gradient h, at the nodes in c
   */
  void hip_solid_volume_rate(void *c, void *u, void *v, void *w,
                             void *h, void *dx,
                             void *drdx, void *drdy, void *drdz,
                             void *dsdx, void *dsdy, void *dsdz,
                             void *dtdx, void *dtdy, void *dtdz,
                             void *jacinv, void *w3,
                             int *nelv, int *lx) {

    const dim3 nthrds((*lx), (*lx), 1);
    const dim3 nblcks((*nelv), 1, 1);

#define CASE(LX)                                                  \
    case LX:                                                      \
      hipLaunchKernelGGL(                                         \
       HIP_KERNEL_NAME(solid_stress_divergence_kernel<real, LX, 6>), \
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,            \
       (real *) NULL, (real *) NULL, (real *) NULL, (real *) h,  \
       (real *) u, (real *) v, (real *) w, (real *) dx,          \
       (real *) drdx, (real *) drdy, (real *) drdz,              \
       (real *) dsdx, (real *) dsdy, (real *) dsdz,              \
       (real *) dtdx, (real *) dtdy, (real *) dtdz,              \
       (real *) jacinv, (real *) w3, 0, (real) 0.0, (real) 0.0,  \
       (real) 0.0, (real) 0.0, (real) 0.0, (real) 0.0,           \
       (real *) NULL, (real *) NULL, (real *) c, (real) 0.0);    \
      HIP_CHECK(hipGetLastError()); \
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
   * Fortran wrapper for device HIP volume change of the displacement
   * (u, v, w) at the nodes in c, with its gradient stored in h
   */
  void hip_solid_volume_change(void *c, void *h,
                               void *u, void *v, void *w, void *dx,
                               void *drdx, void *drdy, void *drdz,
                               void *dsdx, void *dsdy, void *dsdz,
                               void *dtdx, void *dtdy, void *dtdz,
                               void *jacinv, void *w3,
                               int *nelv, int *lx) {

    const dim3 nthrds((*lx), (*lx), 1);
    const dim3 nblcks((*nelv), 1, 1);

#define CASE(LX)                                                  \
    case LX:                                                      \
      hipLaunchKernelGGL(                                         \
       HIP_KERNEL_NAME(solid_stress_divergence_kernel<real, LX, 7>), \
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,            \
       (real *) NULL, (real *) NULL, (real *) NULL, (real *) h,  \
       (real *) u, (real *) v, (real *) w, (real *) dx,          \
       (real *) drdx, (real *) drdy, (real *) drdz,              \
       (real *) dsdx, (real *) dsdy, (real *) dsdz,              \
       (real *) dtdx, (real *) dtdy, (real *) dtdz,              \
       (real *) jacinv, (real *) w3, 0, (real) 0.0, (real) 0.0,  \
       (real) 0.0, (real) 0.0, (real) 0.0, (real) 0.0,           \
       (real *) NULL, (real *) NULL, (real *) c, (real) 0.0);    \
      HIP_CHECK(hipGetLastError()); \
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
   * Fortran wrapper for the pointwise terms of the inner product of two
   * vectors of displacement and pressure
   */
  void hip_solid_mixed_dot(void *s, void *a1, void *a2, void *a3, void *ap,
                            void *b1, void *b2, void *b3, void *bp,
                            void *mult, void *multp, int *n, int *np) {

    const dim3 nthrds(1024, 1, 1);
    const dim3 nblcks(((*n) + 1024 - 1) / 1024, 1, 1);

    hipLaunchKernelGGL(
       HIP_KERNEL_NAME(solid_mixed_dot_kernel<real>),
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,
       (real *) s, (real *) a1, (real *) a2, (real *) a3, (real *) ap,
       (real *) b1, (real *) b2, (real *) b3, (real *) bp,
       (real *) mult, (real *) multp, *n, *np);
    HIP_CHECK(hipGetLastError());
  }

  /**
   * Fortran wrapper for the Lanczos step of the linear solver of an
   * incompressible solid
   */
  void hip_solid_mixed_lanczos(void *v1, void *v2, void *v3, void *vp,
                                void *z1, void *z2, void *z3, void *zp,
                                void *vc1, void *vc2, void *vc3, void *vcp,
                                real *a, real *b, int *n, int *np) {

    const dim3 nthrds(1024, 1, 1);
    const dim3 nblcks(((*n) + 1024 - 1) / 1024, 1, 1);

    hipLaunchKernelGGL(
       HIP_KERNEL_NAME(solid_mixed_lanczos_kernel<real>),
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,
       (real *) v1, (real *) v2, (real *) v3, (real *) vp,
       (real *) z1, (real *) z2, (real *) z3, (real *) zp,
       (real *) vc1, (real *) vc2, (real *) vc3, (real *) vcp,
       *a, *b, *n, *np);
    HIP_CHECK(hipGetLastError());
  }

  /**
   * Fortran wrapper for the update of the search direction, the solution
   * and the next Lanczos vector of the linear solver of an incompressible
   * solid
   */
  void hip_solid_mixed_update(void *x1, void *x2, void *x3, void *xp,
                               void *w1, void *w2, void *w3, void *wp,
                               void *wc1, void *wc2, void *wc3, void *wcp,
                               void *zc1, void *zc2, void *zc3, void *zcp,
                               void *z1, void *z2, void *z3, void *zp,
                               real *a1, real *a2, real *a3, real *s,
                               real *t, int *n, int *np) {

    const dim3 nthrds(1024, 1, 1);
    const dim3 nblcks(((*n) + 1024 - 1) / 1024, 1, 1);

    hipLaunchKernelGGL(
       HIP_KERNEL_NAME(solid_mixed_update_kernel<real>),
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,
       (real *) x1, (real *) x2, (real *) x3, (real *) xp,
       (real *) w1, (real *) w2, (real *) w3, (real *) wp,
       (real *) wc1, (real *) wc2, (real *) wc3, (real *) wcp,
       (real *) zc1, (real *) zc2, (real *) zc3, (real *) zcp,
       (real *) z1, (real *) z2, (real *) z3, (real *) zp,
       *a1, *a2, *a3, *s, *t, *n, *np);
    HIP_CHECK(hipGetLastError());
  }

  /**
   * Fortran wrapper for the pressure preconditioner of an incompressible
   * solid, from its parts
   */
  void hip_solid_mixed_precon(void *z, void *r, void *zl, void *binv,
                               void *omsk, void *sbi, real *am, real *al,
                               int *n) {

    const dim3 nthrds(1024, 1, 1);
    const dim3 nblcks(((*n) + 1024 - 1) / 1024, 1, 1);

    hipLaunchKernelGGL(
       HIP_KERNEL_NAME(solid_mixed_precon_kernel<real>),
       nblcks, nthrds, 0, (hipStream_t) glb_cmd_queue,
       (real *) z, (real *) r, (real *) zl, (real *) binv,
       (real *) omsk, (real *) sbi, *am, *al, *n);
    HIP_CHECK(hipGetLastError());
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
