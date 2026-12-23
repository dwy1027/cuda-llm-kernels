/* Standalone CUDA correctness check. Build and run on a GPU host:
 *   make cuda-selftest
 *   ./build/cuda_selftest
 */
#include "clk/cpu_kernels.h"
#include "clk/cuda_kernels.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill(float *x, int n, unsigned seed) {
  for (int i = 0; i < n; ++i) {
    seed = seed * 1664525u + 1013904223u;
    x[i] = ((int)(seed >> 8) % 2000 - 1000) / 500.f;
  }
}

static float max_abs(const float *a, const float *b, int n) {
  float m = 0.f;
  for (int i = 0; i < n; ++i) {
    float d = fabsf(a[i] - b[i]);
    if (d > m) {
      m = d;
    }
  }
  return m;
}

static int fail(const char *name, float err, float tol) {
  printf("%s max_abs=%.6g tol=%.6g %s\n", name, err, tol,
         err <= tol ? "PASS" : "FAIL");
  return err <= tol ? 0 : 1;
}

int main(void) {
  if (!clk_cuda_available()) {
    fprintf(stderr, "no CUDA device\n");
    return 2;
  }
  printf("device: %s\n", clk_cuda_device_name());

  int rc = 0;
  const int M = 64, N = 64, K = 64;
  float *A = (float *)malloc(M * K * sizeof(float));
  float *B = (float *)malloc(K * N * sizeof(float));
  float *C0 = (float *)calloc(M * N, sizeof(float));
  float *Ccpu = (float *)malloc(M * N * sizeof(float));
  float *Cgpu = (float *)malloc(M * N * sizeof(float));
  fill(A, M * K, 1);
  fill(B, K * N, 2);
  memcpy(Ccpu, C0, M * N * sizeof(float));
  cpu_sgemm(M, N, K, 1.f, A, B, 0.f, Ccpu);

  float *dA, *dB, *dC;
  cudaMalloc(&dA, M * K * sizeof(float));
  cudaMalloc(&dB, K * N * sizeof(float));
  cudaMalloc(&dC, M * N * sizeof(float));
  cudaMemcpy(dA, A, M * K * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, B, K * N * sizeof(float), cudaMemcpyHostToDevice);

  const char *names[] = {"naive", "coalesced", "smem", "regblock", "vectorized"};
  for (int v = 0; v < 5; ++v) {
    cudaMemset(dC, 0, M * N * sizeof(float));
    cuda_sgemm(v, M, N, K, 1.f, dA, dB, 0.f, dC);
    cudaDeviceSynchronize();
    cudaMemcpy(Cgpu, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    char buf[64];
    snprintf(buf, sizeof(buf), "sgemm_%s", names[v]);
    rc |= fail(buf, max_abs(Ccpu, Cgpu, M * N), 1e-3f);
  }

  const int rows = 8, cols = 128;
  float *X = (float *)malloc(rows * cols * sizeof(float));
  float *Ycpu = (float *)malloc(rows * cols * sizeof(float));
  float *Ygpu = (float *)malloc(rows * cols * sizeof(float));
  fill(X, rows * cols, 3);
  cpu_softmax(rows, cols, X, Ycpu);
  float *dX, *dY;
  cudaMalloc(&dX, rows * cols * sizeof(float));
  cudaMalloc(&dY, rows * cols * sizeof(float));
  cudaMemcpy(dX, X, rows * cols * sizeof(float), cudaMemcpyHostToDevice);
  cuda_softmax(rows, cols, dX, dY);
  cudaDeviceSynchronize();
  cudaMemcpy(Ygpu, dY, rows * cols * sizeof(float), cudaMemcpyDeviceToHost);
  rc |= fail("softmax", max_abs(Ycpu, Ygpu, rows * cols), 1e-5f);

  const int Bsz = 1, H = 2, S = 32, D = 32;
  int attn_n = Bsz * H * S * D;
  float *Q = (float *)malloc(attn_n * sizeof(float));
  float *Kk = (float *)malloc(attn_n * sizeof(float));
  float *V = (float *)malloc(attn_n * sizeof(float));
  float *Ocpu = (float *)malloc(attn_n * sizeof(float));
  float *Ogpu = (float *)malloc(attn_n * sizeof(float));
  fill(Q, attn_n, 4);
  fill(Kk, attn_n, 5);
  fill(V, attn_n, 6);
  cpu_flash_attention(Bsz, H, S, D, Q, Kk, V, Ocpu, 1);
  float *dQ, *dK, *dV, *dO;
  cudaMalloc(&dQ, attn_n * sizeof(float));
  cudaMalloc(&dK, attn_n * sizeof(float));
  cudaMalloc(&dV, attn_n * sizeof(float));
  cudaMalloc(&dO, attn_n * sizeof(float));
  cudaMemcpy(dQ, Q, attn_n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dK, Kk, attn_n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dV, V, attn_n * sizeof(float), cudaMemcpyHostToDevice);
  cuda_flash_attention(Bsz, H, S, D, dQ, dK, dV, dO, 1);
  cudaDeviceSynchronize();
  cudaMemcpy(Ogpu, dO, attn_n * sizeof(float), cudaMemcpyDeviceToHost);
  rc |= fail("flash_attention", max_abs(Ocpu, Ogpu, attn_n), 1e-3f);

  return rc;
}
