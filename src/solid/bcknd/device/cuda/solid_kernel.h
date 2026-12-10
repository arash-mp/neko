#ifndef __SOLID_SOLID_KERNEL_H__
#define __SOLID_SOLID_KERNEL_H__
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

/**
 * Device kernels for the solid solver
 */

/** Constitutive laws, the SOLID_MATERIAL_* constants of solid_material */
#define SOLID_MATERIAL_LINEAR 1
#define SOLID_MATERIAL_STVK 2

/**
 * First Piola-Kirchhoff stress P(H). A 3x3 tensor M is stored as
 * M[a + 3*b] = M(a, b), the layout of the Fortran arrays.
 */
template< typename T >
__inline__ __device__ void solid_material_stress(const int law,
                                                 const T lambda,
                                                 const T mu,
                                                 const T * H,
                                                 T * P) {
  if (law == SOLID_MATERIAL_LINEAR) {
    const T tr = H[0] + H[4] + H[8];
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        P[a + 3*b] = mu * (H[a + 3*b] + H[b + 3*a]);
      }
    }
    P[0] += lambda * tr;
    P[4] += lambda * tr;
    P[8] += lambda * tr;
  }
  else {
    T F[9];
    T E[9];
    T S[9];

    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        T hth = 0.0;
        for (int c = 0; c < 3; c++) {
          hth += H[c + 3*a] * H[c + 3*b];
        }
        /* Green-Lagrange strain E = (H + H^T + H^T H) / 2 */
        E[a + 3*b] = 0.5 * (H[a + 3*b] + H[b + 3*a] + hth);
        S[a + 3*b] = 2.0 * mu * E[a + 3*b];
        F[a + 3*b] = H[a + 3*b];
      }
    }
    F[0] += 1.0;
    F[4] += 1.0;
    F[8] += 1.0;

    const T tr = E[0] + E[4] + E[8];
    S[0] += lambda * tr;
    S[4] += lambda * tr;
    S[8] += lambda * tr;

    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        T fs = 0.0;
        for (int c = 0; c < 3; c++) {
          fs += F[a + 3*c] * S[c + 3*b];
        }
        P[a + 3*b] = fs;
      }
    }
  }
}

/**
 * Directional derivative of P at H in the direction dH
 */
template< typename T >
__inline__ __device__ void solid_material_tangent(const int law,
                                                  const T lambda,
                                                  const T mu,
                                                  const T * H,
                                                  const T * dH,
                                                  T * dP) {
  if (law == SOLID_MATERIAL_LINEAR) {
    const T tr = dH[0] + dH[4] + dH[8];
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        dP[a + 3*b] = mu * (dH[a + 3*b] + dH[b + 3*a]);
      }
    }
    dP[0] += lambda * tr;
    dP[4] += lambda * tr;
    dP[8] += lambda * tr;
  }
  else {
    T F[9];
    T E[9];
    T S[9];
    T FtdH[9];
    T dS[9];

    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        T hth = 0.0;
        for (int c = 0; c < 3; c++) {
          hth += H[c + 3*a] * H[c + 3*b];
        }
        E[a + 3*b] = 0.5 * (H[a + 3*b] + H[b + 3*a] + hth);
        S[a + 3*b] = 2.0 * mu * E[a + 3*b];
        F[a + 3*b] = H[a + 3*b];
      }
    }
    F[0] += 1.0;
    F[4] += 1.0;
    F[8] += 1.0;

    const T tr = E[0] + E[4] + E[8];
    S[0] += lambda * tr;
    S[4] += lambda * tr;
    S[8] += lambda * tr;

    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        T ftdh = 0.0;
        for (int c = 0; c < 3; c++) {
          ftdh += F[c + 3*a] * dH[c + 3*b];
        }
        FtdH[a + 3*b] = ftdh;
      }
    }

    /* dS = 2 mu dE + lambda tr(dE) I, with dE = (F^T dH + dH^T F) / 2 */
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        dS[a + 3*b] = mu * (FtdH[a + 3*b] + FtdH[b + 3*a]);
      }
    }
    const T dtr = FtdH[0] + FtdH[4] + FtdH[8];
    dS[0] += lambda * dtr;
    dS[4] += lambda * dtr;
    dS[8] += lambda * dtr;

    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        T dp = 0.0;
        for (int c = 0; c < 3; c++) {
          dp += dH[a + 3*c] * S[c + 3*b] + F[a + 3*c] * dS[c + 3*b];
        }
        dP[a + 3*b] = dp;
      }
    }
  }
}

/**
 * Weak divergence of the stress of a displacement field, one element per
 * block, all integrals over the reference configuration.
 *
 * TANGENT = false: internal force. The stress is P(G) with G the gradient
 * of (u, v, w), and G is stored in h.
 * TANGENT = true: tangent stiffness applied to (u, v, w). The stress is the
 * directional derivative of P at the gradient in h, in the direction G.
 *
 * h holds the 3x3 gradient of every node, h[a + 3*b + 9*node].
 */
template< typename T, const int LX, const bool TANGENT >
__global__ void __launch_bounds__(LX*LX,3)
  solid_stress_divergence_kernel(T * __restrict__ fu,
                                 T * __restrict__ fv,
                                 T * __restrict__ fw,
                                 T * __restrict__ h,
                                 const T * __restrict__ u,
                                 const T * __restrict__ v,
                                 const T * __restrict__ w,
                                 const T * __restrict__ dx,
                                 const T * __restrict__ drdx,
                                 const T * __restrict__ drdy,
                                 const T * __restrict__ drdz,
                                 const T * __restrict__ dsdx,
                                 const T * __restrict__ dsdy,
                                 const T * __restrict__ dsdz,
                                 const T * __restrict__ dtdx,
                                 const T * __restrict__ dtdy,
                                 const T * __restrict__ dtdz,
                                 const T * __restrict__ jacinv,
                                 const T * __restrict__ weight3,
                                 const int law,
                                 const T lambda,
                                 const T mu) {

  __shared__ T shdx[LX * LX];

  __shared__ T shu[LX * LX];
  __shared__ T shur[LX * LX];
  __shared__ T shus[LX * LX];

  __shared__ T shv[LX * LX];
  __shared__ T shvr[LX * LX];
  __shared__ T shvs[LX * LX];

  __shared__ T shw[LX * LX];
  __shared__ T shwr[LX * LX];
  __shared__ T shws[LX * LX];

  T ru[LX];
  T rv[LX];
  T rw[LX];

  T ruw[LX];
  T rvw[LX];
  T rww[LX];

  T rut;
  T rvt;
  T rwt;

  const int e = blockIdx.x;
  const int j = threadIdx.y;
  const int i = threadIdx.x;
  const int ij = i + j*LX;
  const int ele = e*LX*LX*LX;

  shdx[ij] = dx[ij];

#pragma unroll
  for (int k = 0; k < LX; ++k) {
    ru[k] = u[ij + k*LX*LX + ele];
    ruw[k] = 0.0;

    rv[k] = v[ij + k*LX*LX + ele];
    rvw[k] = 0.0;

    rw[k] = w[ij + k*LX*LX + ele];
    rww[k] = 0.0;
  }

  __syncthreads();
#pragma unroll
  for (int k = 0; k < LX; ++k) {
    const int ijk = ij + k*LX*LX;
    const T drdx_local = drdx[ijk+ele];
    const T drdy_local = drdy[ijk+ele];
    const T drdz_local = drdz[ijk+ele];
    const T dsdx_local = dsdx[ijk+ele];
    const T dsdy_local = dsdy[ijk+ele];
    const T dsdz_local = dsdz[ijk+ele];
    const T dtdx_local = dtdx[ijk+ele];
    const T dtdy_local = dtdy[ijk+ele];
    const T dtdz_local = dtdz[ijk+ele];
    const T jacinv_local = jacinv[ijk+ele];
    const T wq = weight3[ijk];

    T uttmp = 0.0;
    T vttmp = 0.0;
    T wttmp = 0.0;
    shu[ij] = ru[k];
    shv[ij] = rv[k];
    shw[ij] = rw[k];
#pragma unroll
    for (int l = 0; l < LX; l++) {
      uttmp += shdx[k+l*LX] * ru[l];
      vttmp += shdx[k+l*LX] * rv[l];
      wttmp += shdx[k+l*LX] * rw[l];
    }
    __syncthreads();

    T urtmp = 0.0;
    T ustmp = 0.0;

    T vrtmp = 0.0;
    T vstmp = 0.0;

    T wrtmp = 0.0;
    T wstmp = 0.0;
#pragma unroll
    for (int l = 0; l < LX; l++) {
      urtmp += shdx[i+l*LX] * shu[l+j*LX];
      ustmp += shdx[j+l*LX] * shu[i+l*LX];

      vrtmp += shdx[i+l*LX] * shv[l+j*LX];
      vstmp += shdx[j+l*LX] * shv[i+l*LX];

      wrtmp += shdx[i+l*LX] * shw[l+j*LX];
      wstmp += shdx[j+l*LX] * shw[i+l*LX];
    }

    /* Gradient, G[a + 3*b] = d u_a / d X_b. The arrays drdx etc. hold the
       inverse metrics times the Jacobian. */
    T G[9];
    G[0] = (urtmp * drdx_local +
            ustmp * dsdx_local +
            uttmp * dtdx_local) * jacinv_local;
    G[3] = (urtmp * drdy_local +
            ustmp * dsdy_local +
            uttmp * dtdy_local) * jacinv_local;
    G[6] = (urtmp * drdz_local +
            ustmp * dsdz_local +
            uttmp * dtdz_local) * jacinv_local;

    G[1] = (vrtmp * drdx_local +
            vstmp * dsdx_local +
            vttmp * dtdx_local) * jacinv_local;
    G[4] = (vrtmp * drdy_local +
            vstmp * dsdy_local +
            vttmp * dtdy_local) * jacinv_local;
    G[7] = (vrtmp * drdz_local +
            vstmp * dsdz_local +
            vttmp * dtdz_local) * jacinv_local;

    G[2] = (wrtmp * drdx_local +
            wstmp * dsdx_local +
            wttmp * dtdx_local) * jacinv_local;
    G[5] = (wrtmp * drdy_local +
            wstmp * dsdy_local +
            wttmp * dtdy_local) * jacinv_local;
    G[8] = (wrtmp * drdz_local +
            wstmp * dsdz_local +
            wttmp * dtdz_local) * jacinv_local;

    T P[9];
    if (TANGENT) {
      T H[9];
#pragma unroll
      for (int c = 0; c < 9; c++) {
        H[c] = h[c + 9*(ijk+ele)];
      }
      solid_material_tangent<T>(law, lambda, mu, H, G, P);
    }
    else {
#pragma unroll
      for (int c = 0; c < 9; c++) {
        h[c + 9*(ijk+ele)] = G[c];
      }
      solid_material_stress<T>(law, lambda, mu, G, P);
    }

    /* Stress contracted with the (Jacobian-weighted) inverse metrics */
    shur[ij] = wq * (P[0] * drdx_local +
                     P[3] * drdy_local +
                     P[6] * drdz_local);
    shus[ij] = wq * (P[0] * dsdx_local +
                     P[3] * dsdy_local +
                     P[6] * dsdz_local);
    rut =      wq * (P[0] * dtdx_local +
                     P[3] * dtdy_local +
                     P[6] * dtdz_local);

    shvr[ij] = wq * (P[1] * drdx_local +
                     P[4] * drdy_local +
                     P[7] * drdz_local);
    shvs[ij] = wq * (P[1] * dsdx_local +
                     P[4] * dsdy_local +
                     P[7] * dsdz_local);
    rvt =      wq * (P[1] * dtdx_local +
                     P[4] * dtdy_local +
                     P[7] * dtdz_local);

    shwr[ij] = wq * (P[2] * drdx_local +
                     P[5] * drdy_local +
                     P[8] * drdz_local);
    shws[ij] = wq * (P[2] * dsdx_local +
                     P[5] * dsdy_local +
                     P[8] * dsdz_local);
    rwt =      wq * (P[2] * dtdx_local +
                     P[5] * dtdy_local +
                     P[8] * dtdz_local);

    __syncthreads();

    T uwijke = 0.0;
    T vwijke = 0.0;
    T wwijke = 0.0;
#pragma unroll
    for (int l = 0; l < LX; l++) {
      uwijke += shur[l+j*LX] * shdx[l+i*LX];
      ruw[l] += rut * shdx[k+l*LX];
      uwijke += shus[i+l*LX] * shdx[l+j*LX];

      vwijke += shvr[l+j*LX] * shdx[l+i*LX];
      rvw[l] += rvt * shdx[k+l*LX];
      vwijke += shvs[i+l*LX] * shdx[l+j*LX];

      wwijke += shwr[l+j*LX] * shdx[l+i*LX];
      rww[l] += rwt * shdx[k+l*LX];
      wwijke += shws[i+l*LX] * shdx[l+j*LX];
    }
    ruw[k] += uwijke;
    rvw[k] += vwijke;
    rww[k] += wwijke;
  }
#pragma unroll
  for (int k = 0; k < LX; ++k) {
    fu[ij + k*LX*LX + ele] = ruw[k];
    fv[ij + k*LX*LX + ele] = rvw[k];
    fw[ij + k*LX*LX + ele] = rww[k];
  }
}

/**
 * Device kernel for the first step of the Chebyshev smoother of the solid,
 * d = b D^-1 r and z = z + d, on the three components.
 */
template< typename T >
__global__ void solid_cheby_start_kernel(T * __restrict__ z1,
                                         T * __restrict__ z2,
                                         T * __restrict__ z3,
                                         T * __restrict__ d1,
                                         T * __restrict__ d2,
                                         T * __restrict__ d3,
                                         const T * __restrict__ r1,
                                         const T * __restrict__ r2,
                                         const T * __restrict__ r3,
                                         const T * __restrict__ dinv1,
                                         const T * __restrict__ dinv2,
                                         const T * __restrict__ dinv3,
                                         const T b,
                                         const int n) {

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int str = blockDim.x * gridDim.x;

  for (int i = idx; i < n; i += str) {
    const T e1 = b * dinv1[i] * r1[i];
    const T e2 = b * dinv2[i] * r2[i];
    const T e3 = b * dinv3[i] * r3[i];
    d1[i] = e1;
    d2[i] = e2;
    d3[i] = e3;
    z1[i] += e1;
    z2[i] += e2;
    z3[i] += e3;
  }
}

/**
 * Device kernel for a step of the Chebyshev smoother of the solid,
 * r = r - w, d = a d + b D^-1 r and z = z + d, on the three components.
 */
template< typename T >
__global__ void solid_cheby_step_kernel(T * __restrict__ z1,
                                        T * __restrict__ z2,
                                        T * __restrict__ z3,
                                        T * __restrict__ d1,
                                        T * __restrict__ d2,
                                        T * __restrict__ d3,
                                        T * __restrict__ r1,
                                        T * __restrict__ r2,
                                        T * __restrict__ r3,
                                        const T * __restrict__ w1,
                                        const T * __restrict__ w2,
                                        const T * __restrict__ w3,
                                        const T * __restrict__ dinv1,
                                        const T * __restrict__ dinv2,
                                        const T * __restrict__ dinv3,
                                        const T a,
                                        const T b,
                                        const int n) {

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int str = blockDim.x * gridDim.x;

  for (int i = idx; i < n; i += str) {
    const T s1 = r1[i] - w1[i];
    const T s2 = r2[i] - w2[i];
    const T s3 = r3[i] - w3[i];
    const T e1 = a * d1[i] + b * dinv1[i] * s1;
    const T e2 = a * d2[i] + b * dinv2[i] * s2;
    const T e3 = a * d3[i] + b * dinv3[i] * s3;
    r1[i] = s1;
    r2[i] = s2;
    r3[i] = s3;
    d1[i] = e1;
    d2[i] = e2;
    d3[i] = e3;
    z1[i] += e1;
    z2[i] += e2;
    z3[i] += e3;
  }
}

#endif // __SOLID_SOLID_KERNEL_H__
