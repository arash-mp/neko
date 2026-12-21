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
#define SOLID_MATERIAL_NEO_HOOKEAN 3
#define SOLID_MATERIAL_MOONEY_RIVLIN 4

/**
 * Product C = A B of 3x3 tensors, stored as M[a + 3*b] = M(a, b), the
 * layout of the Fortran arrays.
 */
template< typename T >
__inline__ __device__ void solid_matmul(const T * A, const T * B, T * C) {
  for (int b = 0; b < 3; b++) {
    for (int a = 0; a < 3; a++) {
      C[a + 3*b] = A[a] * B[3*b] + A[a + 3] * B[1 + 3*b]
        + A[a + 6] * B[2 + 3*b];
    }
  }
}

/**
 * Deformation gradient F = I + H, its inverse G and its determinant
 */
template< typename T >
__inline__ __device__ T solid_deformation(const T * H, T * F, T * G) {
  for (int c = 0; c < 9; c++) {
    F[c] = H[c];
  }
  F[0] += 1.0;
  F[4] += 1.0;
  F[8] += 1.0;

  G[0] = F[4] * F[8] - F[7] * F[5];
  G[1] = F[7] * F[2] - F[1] * F[8];
  G[2] = F[1] * F[5] - F[4] * F[2];
  G[3] = F[6] * F[5] - F[3] * F[8];
  G[4] = F[0] * F[8] - F[6] * F[2];
  G[5] = F[3] * F[2] - F[0] * F[5];
  G[6] = F[3] * F[7] - F[6] * F[4];
  G[7] = F[6] * F[1] - F[0] * F[7];
  G[8] = F[0] * F[4] - F[3] * F[1];
  const T J = F[0] * G[0] + F[3] * G[1] + F[6] * G[2];
  for (int c = 0; c < 9; c++) {
    G[c] /= J;
  }
  return J;
}

/**
 * State of the Mooney-Rivlin law: C = F^T F, B = I1 F - F C and the
 * factors of P = a1 F + a2 B + g F^{-T}
 */
template< typename T >
__inline__ __device__ void solid_mooney_rivlin_state(const T c1,
                                                     const T c2,
                                                     const T kappa,
                                                     const T J,
                                                     const T * F,
                                                     T * C,
                                                     T * B,
                                                     T * i1,
                                                     T * i2,
                                                     T * a1,
                                                     T * a2,
                                                     T * g) {
  T FC[9];
  T cc = 0.0;
  for (int b = 0; b < 3; b++) {
    for (int a = 0; a < 3; a++) {
      C[a + 3*b] = F[3*a] * F[3*b] + F[1 + 3*a] * F[1 + 3*b]
        + F[2 + 3*a] * F[2 + 3*b];
      cc += C[a + 3*b] * C[a + 3*b];
    }
  }
  *i1 = C[0] + C[4] + C[8];
  *i2 = 0.5 * ((*i1) * (*i1) - cc);
  solid_matmul<T>(F, C, FC);
  for (int c = 0; c < 9; c++) {
    B[c] = (*i1) * F[c] - FC[c];
  }
  const T j23 = cbrt(J * J);
  *a1 = 2.0 * c1 / j23;
  *a2 = 2.0 * c2 / (j23 * j23);
  *g = -((*a1) * (*i1) + 2.0 * (*a2) * (*i2)) / 3.0 + kappa * J * (J - 1.0);
}

/**
 * First Piola-Kirchhoff stress P(H). A 3x3 tensor M is stored as
 * M[a + 3*b] = M(a, b), the layout of the Fortran arrays.
 */
template< typename T >
__inline__ __device__ void solid_material_stress(const int law,
                                                 const T lambda,
                                                 const T mu,
                                                 const T c1,
                                                 const T c2,
                                                 const T kappa,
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
  else if (law == SOLID_MATERIAL_NEO_HOOKEAN) {
    /* P = mu (F - F^{-T}) + lambda ln(J) F^{-T} */
    T F[9];
    T G[9];
    const T J = solid_deformation<T>(H, F, G);
    const T s = lambda * log(J) - mu;
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        P[a + 3*b] = mu * F[a + 3*b] + s * G[b + 3*a];
      }
    }
  }
  else if (law == SOLID_MATERIAL_MOONEY_RIVLIN) {
    T F[9];
    T G[9];
    T C[9];
    T B[9];
    T i1, i2, a1, a2, g;
    const T J = solid_deformation<T>(H, F, G);
    solid_mooney_rivlin_state<T>(c1, c2, kappa, J, F, C, B,
                                 &i1, &i2, &a1, &a2, &g);
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        P[a + 3*b] = a1 * F[a + 3*b] + a2 * B[a + 3*b] + g * G[b + 3*a];
      }
    }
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
                                                  const T c1,
                                                  const T c2,
                                                  const T kappa,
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
  else if (law == SOLID_MATERIAL_NEO_HOOKEAN) {
    /* d(F^{-T}) = -(F^{-1} dH F^{-1})^T and d(ln J) = tr(F^{-1} dH) */
    T F[9];
    T G[9];
    T M[9];
    T MG[9];
    const T J = solid_deformation<T>(H, F, G);
    solid_matmul<T>(G, dH, M);
    solid_matmul<T>(M, G, MG);
    const T th = lambda * (M[0] + M[4] + M[8]);
    const T s = mu - lambda * log(J);
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        dP[a + 3*b] = mu * dH[a + 3*b] + th * G[b + 3*a] + s * MG[b + 3*a];
      }
    }
  }
  else if (law == SOLID_MATERIAL_MOONEY_RIVLIN) {
    T F[9];
    T G[9];
    T C[9];
    T B[9];
    T M[9];
    T MG[9];
    T dHC[9];
    T dC[9];
    T FdC[9];
    T i1, i2, a1, a2, g;
    const T J = solid_deformation<T>(H, F, G);
    solid_mooney_rivlin_state<T>(c1, c2, kappa, J, F, C, B,
                                 &i1, &i2, &a1, &a2, &g);
    /* Increments: dJ = J th, da1 = -2/3 th a1, da2 = -4/3 th a2 */
    solid_matmul<T>(G, dH, M);
    solid_matmul<T>(M, G, MG);
    const T th = M[0] + M[4] + M[8];
    T di1 = 0.0;
    T di2 = 0.0;
    for (int c = 0; c < 9; c++) {
      di1 += 2.0 * F[c] * dH[c];
      di2 += 2.0 * B[c] * dH[c];
    }
    /* dC = F^T dH + dH^T F */
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        T ftdh = 0.0;
        for (int c = 0; c < 3; c++) {
          ftdh += F[c + 3*a] * dH[c + 3*b] + dH[c + 3*a] * F[c + 3*b];
        }
        dC[a + 3*b] = ftdh;
      }
    }
    solid_matmul<T>(dH, C, dHC);
    solid_matmul<T>(F, dC, FdC);
    const T dg = (2.0 * th * a1 * i1 / 3.0 - a1 * di1
                  + 8.0 * th * a2 * i2 / 3.0 - 2.0 * a2 * di2) / 3.0
      + kappa * (2.0 * J - 1.0) * J * th;
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        const int c = a + 3*b;
        const T dB = di1 * F[c] + i1 * dH[c] - dHC[c] - FdC[c];
        dP[c] = a1 * (dH[c] - 2.0 * th / 3.0 * F[c])
          + a2 * (dB - 4.0 * th / 3.0 * B[c])
          + dg * G[b + 3*a] - g * MG[b + 3*a];
      }
    }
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
 * Viscous first Piola-Kirchhoff stress of a velocity gradient Hv, added to
 * P: eta J (L + L^T) F^{-T} with L = Hv F^{-1}, the Cauchy stress 2 eta D.
 * The linear material uses F = I.
 */
template< typename T >
__inline__ __device__ void solid_material_viscous(const int law,
                                                  const T eta,
                                                  const T * H,
                                                  const T * Hv,
                                                  T * P) {
  if (law == SOLID_MATERIAL_LINEAR) {
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        P[a + 3*b] += eta * (Hv[a + 3*b] + Hv[b + 3*a]);
      }
    }
  }
  else {
    T F[9];
    T G[9];
    T L[9];
    T S[9];
    const T s = eta * solid_deformation<T>(H, F, G);
    solid_matmul<T>(Hv, G, L);
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        S[a + 3*b] = L[a + 3*b] + L[b + 3*a];
      }
    }
    /* P += s S G^T */
    for (int b = 0; b < 3; b++) {
      for (int a = 0; a < 3; a++) {
        P[a + 3*b] += s * (S[a] * G[b] + S[a + 3] * G[b + 3]
                           + S[a + 6] * G[b + 6]);
      }
    }
  }
}

/**
 * Pressure part of an incompressible material: the stress -p J F^{-T} added
 * to P, and the volume change J - 1 in c.
 */
template< typename T >
__inline__ __device__ void solid_material_pressure(const T * H,
                                                   const T pr,
                                                   T * P,
                                                   T * c) {
  T F[9];
  T G[9];
  const T J = solid_deformation<T>(H, F, G);
  for (int b = 0; b < 3; b++) {
    for (int a = 0; a < 3; a++) {
      P[a + 3*b] -= pr * J * G[b + 3*a];
    }
  }
  *c = J - 1.0;
}

/**
 * Increment of the pressure part of an incompressible material for the
 * increment dH of the displacement gradient and dpr of the pressure, added
 * to dP, and the increment of the volume change in dc. With G = F^{-1},
 * M = G dH and th = tr M: d(J G^T) = J (th G^T - (M G)^T) and dJ = J th.
 */
template< typename T >
__inline__ __device__ void solid_material_pressure_tangent(const T * H,
                                                           const T pr,
                                                           const T * dH,
                                                           const T dpr,
                                                           T * dP,
                                                           T * dc) {
  T F[9];
  T G[9];
  T M[9];
  T MG[9];
  const T J = solid_deformation<T>(H, F, G);
  solid_matmul<T>(G, dH, M);
  solid_matmul<T>(M, G, MG);
  const T th = M[0] + M[4] + M[8];
  for (int b = 0; b < 3; b++) {
    for (int a = 0; a < 3; a++) {
      dP[a + 3*b] += -(dpr + pr * th) * J * G[b + 3*a]
        + pr * J * MG[b + 3*a];
    }
  }
  *dc = J * th;
}

/**
 * Weak divergence of the stress of a displacement field, one element per
 * block, all integrals over the reference configuration.
 *
 * MODE = 0: internal force. The stress is P(G) with G the gradient of
 * (u, v, w), and G is stored in h.
 * MODE = 1: tangent stiffness applied to (u, v, w). The stress is the
 * directional derivative of P at the gradient in h, in the direction G,
 * plus the viscous stress of G with the coefficient visc.
 * MODE = 2: viscous force of the velocity (u, v, w), added to the result.
 * The stress is the viscous stress of G at the gradient in h, with the
 * viscosity visc.
 * MODE = 3: internal force of an incompressible material, MODE = 0 with the
 * stress of the pressure pr added. cv takes the volume constraint at the
 * nodes, minus the volume change times the mass matrix.
 * MODE = 4: tangent of an incompressible material applied to (u, v, w) and
 * to the pressure increment dpr, MODE = 1 with the increment of the stress
 * of the pressure at the pressure pr added. cv takes minus the increment
 * of the volume change times the mass matrix. The mass term, mass times the
 * mass matrix times (u, v, w), is added to the result.
 * MODE = 5: force of the pressure dpr at the gradient in h. The stress is
 * dpr J F^{-T}. (u, v, w) is not used.
 * MODE = 6: volume rate of (u, v, w) at the gradient in h. cv takes
 * J F^{-T} : G times the mass matrix. The result (fu, fv, fw) is not used.
 * MODE = 7: volume change of the displacement (u, v, w). G is stored in h
 * and cv takes J - 1 times the mass matrix. The result (fu, fv, fw) is not
 * used.
 *
 * h holds the 3x3 gradient of every node, h[a + 3*b + 9*node]. pr, dpr, cv
 * and mass are used in the modes 3 to 7 only.
 */
template< typename T, const int LX, const int MODE >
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
                                 const T mu,
                                 const T c1,
                                 const T c2,
                                 const T kappa,
                                 const T visc,
                                 const T * __restrict__ pr,
                                 const T * __restrict__ dpr,
                                 T * __restrict__ cv,
                                 const T mass) {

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
    if (MODE != 5) {
      ru[k] = u[ij + k*LX*LX + ele];
      rv[k] = v[ij + k*LX*LX + ele];
      rw[k] = w[ij + k*LX*LX + ele];
    }
    ruw[k] = 0.0;
    rvw[k] = 0.0;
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

    /* Gradient, G[a + 3*b] = d u_a / d X_b. The arrays drdx etc. hold the
       inverse metrics times the Jacobian. */
    T G[9];
    if (MODE != 5) {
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
    }
    else {
      /* The barrier between the planes of the divergence */
      __syncthreads();
    }

    T P[9];
    if (MODE == 1) {
      T H[9];
#pragma unroll
      for (int c = 0; c < 9; c++) {
        H[c] = h[c + 9*(ijk+ele)];
      }
      solid_material_tangent<T>(law, lambda, mu, c1, c2, kappa, H, G, P);
      if (visc != 0.0) {
        solid_material_viscous<T>(law, visc, H, G, P);
      }
    }
    else if (MODE == 2) {
      T H[9];
#pragma unroll
      for (int c = 0; c < 9; c++) {
        H[c] = h[c + 9*(ijk+ele)];
        P[c] = 0.0;
      }
      solid_material_viscous<T>(law, visc, H, G, P);
    }
    else if (MODE == 3) {
      T vol;
#pragma unroll
      for (int c = 0; c < 9; c++) {
        h[c + 9*(ijk+ele)] = G[c];
      }
      solid_material_stress<T>(law, lambda, mu, c1, c2, kappa, G, P);
      solid_material_pressure<T>(G, pr[ijk+ele], P, &vol);
      cv[ijk+ele] = -wq / jacinv_local * vol;
    }
    else if (MODE == 4) {
      T H[9];
      T dvol;
#pragma unroll
      for (int c = 0; c < 9; c++) {
        H[c] = h[c + 9*(ijk+ele)];
      }
      solid_material_tangent<T>(law, lambda, mu, c1, c2, kappa, H, G, P);
      solid_material_pressure_tangent<T>(H, pr[ijk+ele], G, dpr[ijk+ele],
                                         P, &dvol);
      if (visc != 0.0) {
        solid_material_viscous<T>(law, visc, H, G, P);
      }
      cv[ijk+ele] = -wq / jacinv_local * dvol;
    }
    else if (MODE == 5) {
      T F[9];
      T Fi[9];
      const T s = dpr[ijk+ele] * solid_deformation<T>(h + 9*(ijk+ele), F, Fi);
#pragma unroll
      for (int b = 0; b < 3; b++) {
#pragma unroll
        for (int a = 0; a < 3; a++) {
          P[a + 3*b] = s * Fi[b + 3*a];
        }
      }
    }
    else if (MODE == 6) {
      T F[9];
      T Fi[9];
      const T J = solid_deformation<T>(h + 9*(ijk+ele), F, Fi);
      T th = 0.0;
#pragma unroll
      for (int b = 0; b < 3; b++) {
#pragma unroll
        for (int a = 0; a < 3; a++) {
          th += Fi[b + 3*a] * G[a + 3*b];
        }
      }
      cv[ijk+ele] = wq / jacinv_local * J * th;
      /* No divergence: the barrier between the planes of the gradient */
      __syncthreads();
      continue;
    }
    else if (MODE == 7) {
      T F[9];
      T Fi[9];
#pragma unroll
      for (int c = 0; c < 9; c++) {
        h[c + 9*(ijk+ele)] = G[c];
      }
      cv[ijk+ele] = wq / jacinv_local
        * (solid_deformation<T>(G, F, Fi) - 1.0);
      /* No divergence: the barrier between the planes of the gradient */
      __syncthreads();
      continue;
    }
    else {
#pragma unroll
      for (int c = 0; c < 9; c++) {
        h[c + 9*(ijk+ele)] = G[c];
      }
      solid_material_stress<T>(law, lambda, mu, c1, c2, kappa, G, P);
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
    if (MODE == 2) {
      fu[ij + k*LX*LX + ele] += ruw[k];
      fv[ij + k*LX*LX + ele] += rvw[k];
      fw[ij + k*LX*LX + ele] += rww[k];
    }
    else if (MODE == 4) {
      const T bm = mass * weight3[ij + k*LX*LX] / jacinv[ij + k*LX*LX + ele];
      fu[ij + k*LX*LX + ele] = ruw[k] + bm * ru[k];
      fv[ij + k*LX*LX + ele] = rvw[k] + bm * rv[k];
      fw[ij + k*LX*LX + ele] = rww[k] + bm * rw[k];
    }
    else if (MODE == 6 || MODE == 7) {
      /* No force */
    }
    else {
      fu[ij + k*LX*LX + ele] = ruw[k];
      fv[ij + k*LX*LX + ele] = rvw[k];
      fw[ij + k*LX*LX + ele] = rww[k];
    }
  }
}

/**
 * Device kernel for the volume ratio J = det(I + H) at n nodes, with the
 * 3x3 gradient of every node in h, h[a + 3*b + 9*node].
 */
template< typename T >
__global__ void solid_volume_ratio_kernel(T * __restrict__ jv,
                                          const T * __restrict__ h,
                                          const int n) {

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int str = blockDim.x * gridDim.x;

  for (int i = idx; i < n; i += str) {
    T F[9];
    T G[9];
    jv[i] = solid_deformation<T>(h + 9*i, F, G);
  }
}

/**
 * Device kernels for the vectors of the linear solver of an incompressible
 * solid: three displacement components of n values and a pressure of np
 * values, np <= n, handled in one launch.
 */

/**
 * Pointwise terms of the inner product of two vectors, with the
 * multiplicities, in s (n values).
 */
template< typename T >
__global__ void solid_mixed_dot_kernel(T * __restrict__ s,
                                       const T * __restrict__ a1,
                                       const T * __restrict__ a2,
                                       const T * __restrict__ a3,
                                       const T * __restrict__ ap,
                                       const T * __restrict__ b1,
                                       const T * __restrict__ b2,
                                       const T * __restrict__ b3,
                                       const T * __restrict__ bp,
                                       const T * __restrict__ mult,
                                       const T * __restrict__ multp,
                                       const int n,
                                       const int np) {

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int str = blockDim.x * gridDim.x;

  for (int i = idx; i < n; i += str) {
    T t = mult[i] * (a1[i] * b1[i] + a2[i] * b2[i] + a3[i] * b3[i]);
    if (i < np) {
      t += multp[i] * ap[i] * bp[i];
    }
    s[i] = t;
  }
}

/**
 * Lanczos step, v = a v + z + b vc.
 */
template< typename T >
__global__ void solid_mixed_lanczos_kernel(T * __restrict__ v1,
                                           T * __restrict__ v2,
                                           T * __restrict__ v3,
                                           T * __restrict__ vp,
                                           const T * __restrict__ z1,
                                           const T * __restrict__ z2,
                                           const T * __restrict__ z3,
                                           const T * __restrict__ zp,
                                           const T * __restrict__ vc1,
                                           const T * __restrict__ vc2,
                                           const T * __restrict__ vc3,
                                           const T * __restrict__ vcp,
                                           const T a,
                                           const T b,
                                           const int n,
                                           const int np) {

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int str = blockDim.x * gridDim.x;

  for (int i = idx; i < n; i += str) {
    v1[i] = a * v1[i] + z1[i] + b * vc1[i];
    v2[i] = a * v2[i] + z2[i] + b * vc2[i];
    v3[i] = a * v3[i] + z3[i] + b * vc3[i];
    if (i < np) {
      vp[i] = a * vp[i] + zp[i] + b * vcp[i];
    }
  }
}

/**
 * Search direction w = (zc - a3 w - a2 wc) / a1, solution x = x + s w and
 * scaling of the next Lanczos vector, z = t z.
 */
template< typename T >
__global__ void solid_mixed_update_kernel(T * __restrict__ x1,
                                          T * __restrict__ x2,
                                          T * __restrict__ x3,
                                          T * __restrict__ xp,
                                          T * __restrict__ w1,
                                          T * __restrict__ w2,
                                          T * __restrict__ w3,
                                          T * __restrict__ wp,
                                          const T * __restrict__ wc1,
                                          const T * __restrict__ wc2,
                                          const T * __restrict__ wc3,
                                          const T * __restrict__ wcp,
                                          const T * __restrict__ zc1,
                                          const T * __restrict__ zc2,
                                          const T * __restrict__ zc3,
                                          const T * __restrict__ zcp,
                                          T * __restrict__ z1,
                                          T * __restrict__ z2,
                                          T * __restrict__ z3,
                                          T * __restrict__ zp,
                                          const T a1,
                                          const T a2,
                                          const T a3,
                                          const T s,
                                          const T t,
                                          const int n,
                                          const int np) {

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int str = blockDim.x * gridDim.x;

  for (int i = idx; i < n; i += str) {
    const T e1 = (zc1[i] - a3 * w1[i] - a2 * wc1[i]) / a1;
    const T e2 = (zc2[i] - a3 * w2[i] - a2 * wc2[i]) / a1;
    const T e3 = (zc3[i] - a3 * w3[i] - a2 * wc3[i]) / a1;
    w1[i] = e1;
    w2[i] = e2;
    w3[i] = e3;
    x1[i] += s * e1;
    x2[i] += s * e2;
    x3[i] += s * e3;
    z1[i] *= t;
    z2[i] *= t;
    z3[i] *= t;
    if (i < np) {
      const T ep = (zcp[i] - a3 * wp[i] - a2 * wcp[i]) / a1;
      wp[i] = ep;
      xp[i] += s * ep;
      zp[i] *= t;
    }
  }
}

/**
 * Pressure preconditioner from its parts,
 * z = (am binv r + al zl) omsk + sbi r.
 */
template< typename T >
__global__ void solid_mixed_precon_kernel(T * __restrict__ z,
                                          const T * __restrict__ r,
                                          const T * __restrict__ zl,
                                          const T * __restrict__ binv,
                                          const T * __restrict__ omsk,
                                          const T * __restrict__ sbi,
                                          const T am,
                                          const T al,
                                          const int n) {

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int str = blockDim.x * gridDim.x;

  for (int i = idx; i < n; i += str) {
    z[i] = (am * binv[i] * r[i] + al * zl[i]) * omsk[i] + sbi[i] * r[i];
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
