#ifndef CLK_CUDA_KERNELS_H
#define CLK_CUDA_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  CLK_SGEMM_NAIVE = 0,
  CLK_SGEMM_COALESCED = 1,
  CLK_SGEMM_SMEM = 2,
  CLK_SGEMM_REGBLOCK = 3,
  CLK_SGEMM_VECTORIZED = 4
} clk_sgemm_variant_t;

typedef enum {
  CLK_HGEMM_NAIVE = 0,
  CLK_HGEMM_SMEM = 1,
  CLK_HGEMM_WMMA = 2
} clk_hgemm_variant_t;

int clk_cuda_available(void);
const char *clk_cuda_device_name(void);

/* Device pointers. Caller owns allocation and synchronization. */
void cuda_sgemm(int variant, int M, int N, int K, float alpha, const float *A,
                const float *B, float beta, float *C);
void cuda_hgemm(int variant, int M, int N, int K, float alpha,
                const uint16_t *A, const uint16_t *B, float beta, uint16_t *C);

void cuda_softmax(int rows, int cols, const float *x, float *y);
void cuda_online_softmax(int rows, int cols, const float *x, float *y);

void cuda_layernorm(int rows, int cols, float eps, const float *x,
                    const float *gamma, const float *beta, float *y);
void cuda_rmsnorm(int rows, int cols, float eps, const float *x,
                  const float *weight, float *y);

void cuda_gelu(int n, const float *x, float *y);
void cuda_silu(int n, const float *x, float *y);

void cuda_rope(int seq, int n_heads, int head_dim, const float *x,
               const float *cos, const float *sin, float *y);

void cuda_attention(int batch, int heads, int seq, int dim, const float *Q,
                    const float *K, const float *V, float *O, int causal);
void cuda_flash_attention(int batch, int heads, int seq, int dim, const float *Q,
                          const float *K, const float *V, float *O, int causal);

#ifdef __cplusplus
}
#endif

#endif /* CLK_CUDA_KERNELS_H */
