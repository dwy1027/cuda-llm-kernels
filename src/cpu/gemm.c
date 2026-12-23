#include "clk/cpu_kernels.h"

#include <stdlib.h>
#include <string.h>

void cpu_sgemm(int M, int N, int K, float alpha, const float *A, const float *B,
               float beta, float *C) {
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float sum = 0.f;
      for (int p = 0; p < K; ++p) {
        sum += A[i * K + p] * B[p * N + j];
      }
      float cij = C[i * N + j];
      C[i * N + j] = alpha * sum + beta * cij;
    }
  }
}

void cpu_sgemm_blocked(int M, int N, int K, float alpha, const float *A,
                       const float *B, float beta, float *C) {
  const int TM = 64, TN = 64, TK = 64;
  if (beta == 0.f) {
    memset(C, 0, (size_t)M * (size_t)N * sizeof(float));
  } else if (beta != 1.f) {
    for (int i = 0; i < M * N; ++i) {
      C[i] *= beta;
    }
  }
  for (int i0 = 0; i0 < M; i0 += TM) {
    int imax = i0 + TM < M ? i0 + TM : M;
    for (int j0 = 0; j0 < N; j0 += TN) {
      int jmax = j0 + TN < N ? j0 + TN : N;
      for (int p0 = 0; p0 < K; p0 += TK) {
        int pmax = p0 + TK < K ? p0 + TK : K;
        for (int i = i0; i < imax; ++i) {
          for (int p = p0; p < pmax; ++p) {
            float a = alpha * A[i * K + p];
            const float *brow = B + p * N;
            float *crow = C + i * N;
            for (int j = j0; j < jmax; ++j) {
              crow[j] += a * brow[j];
            }
          }
        }
      }
    }
  }
}

void cpu_hgemm(int M, int N, int K, float alpha, const uint16_t *A,
               const uint16_t *B, float beta, uint16_t *C) {
  float *Af = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
  float *Bf = (float *)malloc((size_t)K * (size_t)N * sizeof(float));
  float *Cf = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
  if (!Af || !Bf || !Cf) {
    free(Af);
    free(Bf);
    free(Cf);
    return;
  }
  for (int i = 0; i < M * K; ++i) {
    Af[i] = clk_half_to_float(A[i]);
  }
  for (int i = 0; i < K * N; ++i) {
    Bf[i] = clk_half_to_float(B[i]);
  }
  for (int i = 0; i < M * N; ++i) {
    Cf[i] = clk_half_to_float(C[i]);
  }
  cpu_sgemm_blocked(M, N, K, alpha, Af, Bf, beta, Cf);
  for (int i = 0; i < M * N; ++i) {
    C[i] = clk_float_to_half(Cf[i]);
  }
  free(Af);
  free(Bf);
  free(Cf);
}
