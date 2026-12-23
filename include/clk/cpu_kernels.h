#ifndef CLK_CPU_KERNELS_H
#define CLK_CPU_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Row-major GEMM: C = alpha * A @ B + beta * C
 * A is [M, K], B is [K, N], C is [M, N].
 */
void cpu_sgemm(int M, int N, int K, float alpha, const float *A, const float *B,
               float beta, float *C);
void cpu_sgemm_blocked(int M, int N, int K, float alpha, const float *A,
                       const float *B, float beta, float *C);

/* IEEE-754 binary16 stored as uint16_t. Accumulation is float32. */
void cpu_hgemm(int M, int N, int K, float alpha, const uint16_t *A,
               const uint16_t *B, float beta, uint16_t *C);

uint16_t clk_float_to_half(float x);
float clk_half_to_float(uint16_t h);

/* Softmax over the last dimension. x and y are [rows, cols]. */
void cpu_softmax(int rows, int cols, const float *x, float *y);
void cpu_online_softmax(int rows, int cols, const float *x, float *y);

void cpu_layernorm(int rows, int cols, float eps, const float *x,
                   const float *gamma, const float *beta, float *y);
void cpu_rmsnorm(int rows, int cols, float eps, const float *x,
                 const float *weight, float *y);

/* GPT-2 gelu_new (tanh approximation) and exact erf GELU. */
void cpu_gelu(int n, const float *x, float *y);
void cpu_gelu_erf(int n, const float *x, float *y);
void cpu_silu(int n, const float *x, float *y);

/* x, y: [seq, n_heads, head_dim]. cos/sin: [seq, head_dim/2]. head_dim even. */
void cpu_rope(int seq, int n_heads, int head_dim, const float *x,
              const float *cos, const float *sin, float *y);

/* Q, K, V, O: [batch, heads, seq, dim], row-major. causal != 0 applies a
 * lower-triangular mask (position i attends to j <= i).
 */
void cpu_attention(int batch, int heads, int seq, int dim, const float *Q,
                   const float *K, const float *V, float *O, int causal);
void cpu_flash_attention(int batch, int heads, int seq, int dim, const float *Q,
                         const float *K, const float *V, float *O, int causal);

#ifdef __cplusplus
}
#endif

#endif /* CLK_CPU_KERNELS_H */
