#include "clk/cuda_kernels.h"

#include <cuda_runtime.h>
#include <math.h>

__device__ float warp_reduce_max(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
  }
  return v;
}

__device__ float warp_reduce_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  return v;
}

__device__ float block_reduce_max(float v, float *smem) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = warp_reduce_max(v);
  if (lane == 0) {
    smem[wid] = v;
  }
  __syncthreads();
  int nwarps = (blockDim.x + 31) / 32;
  v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : -INFINITY;
  if (wid == 0) {
    v = warp_reduce_max(v);
  }
  if (threadIdx.x == 0) {
    smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

__device__ float block_reduce_sum(float v, float *smem) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) {
    smem[wid] = v;
  }
  __syncthreads();
  int nwarps = (blockDim.x + 31) / 32;
  v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.f;
  if (wid == 0) {
    v = warp_reduce_sum(v);
  }
  if (threadIdx.x == 0) {
    smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

__global__ void softmax_kernel(int rows, int cols, const float *x, float *y) {
  int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const float *xr = x + row * cols;
  float *yr = y + row * cols;
  __shared__ float smem[32];

  float local_max = -INFINITY;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    local_max = fmaxf(local_max, xr[c]);
  }
  float m = block_reduce_max(local_max, smem);

  float local_sum = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float e = expf(xr[c] - m);
    yr[c] = e;
    local_sum += e;
  }
  float sum = block_reduce_sum(local_sum, smem);
  float inv = 1.f / sum;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    yr[c] *= inv;
  }
}

/* Online softmax: one pass for running max and normalizer (Milakov & Gimelshein;
 * also the recurrence used by FlashAttention).
 */
__global__ void online_softmax_kernel(int rows, int cols, const float *x,
                                      float *y) {
  int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const float *xr = x + row * cols;
  float *yr = y + row * cols;

  /* Serial online pass in thread 0 keeps the recurrence simple and correct
   * for moderate column counts (attention rows, vocab projections). A
   * parallel tree reduction of (max, sum) pairs is equivalent.
   */
  __shared__ float m_s;
  __shared__ float l_s;
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    float l = 0.f;
    for (int c = 0; c < cols; ++c) {
      float m_new = fmaxf(m, xr[c]);
      l = l * expf(m - m_new) + expf(xr[c] - m_new);
      m = m_new;
    }
    m_s = m;
    l_s = l;
  }
  __syncthreads();
  float m = m_s;
  float inv = 1.f / l_s;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    yr[c] = expf(xr[c] - m) * inv;
  }
}

__global__ void layernorm_kernel(int rows, int cols, float eps, const float *x,
                                 const float *gamma, const float *beta,
                                 float *y) {
  int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const float *xr = x + row * cols;
  float *yr = y + row * cols;
  __shared__ float smem[32];

  float local_sum = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    local_sum += xr[c];
  }
  float mean = block_reduce_sum(local_sum, smem) / (float)cols;

  float local_var = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float d = xr[c] - mean;
    local_var += d * d;
  }
  float var = block_reduce_sum(local_var, smem) / (float)cols;
  float inv = rsqrtf(var + eps);

  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float g = gamma ? gamma[c] : 1.f;
    float b = beta ? beta[c] : 0.f;
    yr[c] = (xr[c] - mean) * inv * g + b;
  }
}

__global__ void rmsnorm_kernel(int rows, int cols, float eps, const float *x,
                               const float *weight, float *y) {
  int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const float *xr = x + row * cols;
  float *yr = y + row * cols;
  __shared__ float smem[32];

  float local = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    local += xr[c] * xr[c];
  }
  float ms = block_reduce_sum(local, smem) / (float)cols;
  float inv = rsqrtf(ms + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float w = weight ? weight[c] : 1.f;
    yr[c] = xr[c] * inv * w;
  }
}

__global__ void gelu_kernel(int n, const float *x, float *y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = x[i];
    float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    y[i] = 0.5f * v * (1.f + tanhf(u));
  }
}

__global__ void silu_kernel(int n, const float *x, float *y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = x[i];
    y[i] = v / (1.f + expf(-v));
  }
}

__global__ void rope_kernel(int seq, int n_heads, int head_dim, const float *x,
                            const float *cos, const float *sin, float *y) {
  int half = head_dim / 2;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = seq * n_heads * half;
  if (idx >= total) {
    return;
  }
  int i = idx % half;
  int tmp = idx / half;
  int h = tmp % n_heads;
  int s = tmp / n_heads;
  const float *xs = x + (s * n_heads + h) * head_dim;
  float *ys = y + (s * n_heads + h) * head_dim;
  float c = cos[s * half + i];
  float sn = sin[s * half + i];
  float x0 = xs[i];
  float x1 = xs[i + half];
  ys[i] = x0 * c - x1 * sn;
  ys[i + half] = x0 * sn + x1 * c;
}

static int pick_threads(int cols) {
  int t = 32;
  while (t < cols && t < 256) {
    t *= 2;
  }
  return t;
}

extern "C" void cuda_softmax(int rows, int cols, const float *x, float *y) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_kernel<<<rows, pick_threads(cols)>>>(rows, cols, x, y);
}

extern "C" void cuda_online_softmax(int rows, int cols, const float *x,
                                    float *y) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  online_softmax_kernel<<<rows, pick_threads(cols)>>>(rows, cols, x, y);
}

extern "C" void cuda_layernorm(int rows, int cols, float eps, const float *x,
                               const float *gamma, const float *beta,
                               float *y) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  layernorm_kernel<<<rows, pick_threads(cols)>>>(rows, cols, eps, x, gamma, beta,
                                                 y);
}

extern "C" void cuda_rmsnorm(int rows, int cols, float eps, const float *x,
                             const float *weight, float *y) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  rmsnorm_kernel<<<rows, pick_threads(cols)>>>(rows, cols, eps, x, weight, y);
}

extern "C" void cuda_gelu(int n, const float *x, float *y) {
  if (n <= 0) {
    return;
  }
  int threads = 256;
  gelu_kernel<<<(n + threads - 1) / threads, threads>>>(n, x, y);
}

extern "C" void cuda_silu(int n, const float *x, float *y) {
  if (n <= 0) {
    return;
  }
  int threads = 256;
  silu_kernel<<<(n + threads - 1) / threads, threads>>>(n, x, y);
}

extern "C" void cuda_rope(int seq, int n_heads, int head_dim, const float *x,
                          const float *cos, const float *sin, float *y) {
  int half = head_dim / 2;
  int total = seq * n_heads * half;
  if (total <= 0) {
    return;
  }
  int threads = 256;
  rope_kernel<<<(total + threads - 1) / threads, threads>>>(
      seq, n_heads, head_dim, x, cos, sin, y);
}
