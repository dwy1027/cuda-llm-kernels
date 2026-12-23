#include "clk/cuda_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

/* SGEMM variants follow the progressive layout in Simon Boehm's worklog:
 * naive (poor coalescing) -> coalesced indexing -> shared-memory tiles ->
 * register blocking -> float4 vectorized loads.
 */

__global__ void sgemm_naive_kernel(int M, int N, int K, float alpha,
                                   const float *A, const float *B, float beta,
                                   float *C) {
  /* threadIdx.x walks rows, so a warp issues strided global loads. */
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float sum = 0.f;
    for (int p = 0; p < K; ++p) {
      sum += A[row * K + p] * B[p * N + col];
    }
    C[row * N + col] = alpha * sum + beta * C[row * N + col];
  }
}

__global__ void sgemm_coalesced_kernel(int M, int N, int K, float alpha,
                                       const float *A, const float *B,
                                       float beta, float *C) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float sum = 0.f;
    for (int p = 0; p < K; ++p) {
      sum += A[row * K + p] * B[p * N + col];
    }
    C[row * N + col] = alpha * sum + beta * C[row * N + col];
  }
}

template <int TILE>
__global__ void sgemm_smem_kernel(int M, int N, int K, float alpha,
                                  const float *A, const float *B, float beta,
                                  float *C) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int col = blockIdx.x * TILE + tx;
  int row = blockIdx.y * TILE + ty;

  float sum = 0.f;
  int tiles = (K + TILE - 1) / TILE;
  for (int t = 0; t < tiles; ++t) {
    int a_col = t * TILE + tx;
    int b_row = t * TILE + ty;
    As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.f;
    Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.f;
    __syncthreads();
    for (int p = 0; p < TILE; ++p) {
      sum += As[ty][p] * Bs[p][tx];
    }
    __syncthreads();
  }
  if (row < M && col < N) {
    C[row * N + col] = alpha * sum + beta * C[row * N + col];
  }
}

/* 2D register blocking: each thread owns TM x TN outputs.
 * BM=64, BN=64, BK=8, TM=4, TN=4 -> 16x16 threads.
 */
template <int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm_regblock_kernel(int M, int N, int K, float alpha,
                                      const float *A, const float *B,
                                      float beta, float *C) {
  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];

  const int threads_m = BM / TM;
  const int threads_n = BN / TN;
  int tx = threadIdx.x; /* 0 .. threads_n-1 */
  int ty = threadIdx.y; /* 0 .. threads_m-1 */
  int tid = ty * threads_n + tx;
  int nthreads = threads_m * threads_n;

  int row0 = blockIdx.y * BM;
  int col0 = blockIdx.x * BN;

  float acc[TM][TN];
  for (int i = 0; i < TM; ++i) {
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.f;
    }
  }

  for (int p0 = 0; p0 < K; p0 += BK) {
    for (int idx = tid; idx < BM * BK; idx += nthreads) {
      int r = idx / BK;
      int c = idx % BK;
      int gr = row0 + r;
      int gc = p0 + c;
      As[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.f;
    }
    for (int idx = tid; idx < BK * BN; idx += nthreads) {
      int r = idx / BN;
      int c = idx % BN;
      int gr = p0 + r;
      int gc = col0 + c;
      Bs[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.f;
    }
    __syncthreads();

    for (int p = 0; p < BK; ++p) {
      float a_reg[TM];
      float b_reg[TN];
      for (int i = 0; i < TM; ++i) {
        a_reg[i] = As[ty * TM + i][p];
      }
      for (int j = 0; j < TN; ++j) {
        b_reg[j] = Bs[p][tx * TN + j];
      }
      for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
          acc[i][j] += a_reg[i] * b_reg[j];
        }
      }
    }
    __syncthreads();
  }

  for (int i = 0; i < TM; ++i) {
    for (int j = 0; j < TN; ++j) {
      int gr = row0 + ty * TM + i;
      int gc = col0 + tx * TN + j;
      if (gr < M && gc < N) {
        C[gr * N + gc] = alpha * acc[i][j] + beta * C[gr * N + gc];
      }
    }
  }
}

/* Same 2D tiling as regblock, with float4 loads when K and N are multiples
 * of 4. Falls back to scalar loads on the tail tiles.
 */
template <int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm_vectorized_kernel(int M, int N, int K, float alpha,
                                        const float *A, const float *B,
                                        float beta, float *C) {
  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];

  const int threads_m = BM / TM;
  const int threads_n = BN / TN;
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int tid = ty * threads_n + tx;
  int nthreads = threads_m * threads_n;

  int row0 = blockIdx.y * BM;
  int col0 = blockIdx.x * BN;

  float acc[TM][TN];
  for (int i = 0; i < TM; ++i) {
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.f;
    }
  }

  const bool vec_a = (K % 4) == 0;
  const bool vec_b = (N % 4) == 0;

  for (int p0 = 0; p0 < K; p0 += BK) {
    if (vec_a && (BK % 4) == 0) {
      for (int idx = tid; idx < BM * (BK / 4); idx += nthreads) {
        int r = idx / (BK / 4);
        int c4 = idx % (BK / 4);
        int gr = row0 + r;
        int gc = p0 + c4 * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gr < M && gc + 3 < K) {
          v = *reinterpret_cast<const float4 *>(&A[gr * K + gc]);
        } else if (gr < M) {
          v.x = (gc < K) ? A[gr * K + gc] : 0.f;
          v.y = (gc + 1 < K) ? A[gr * K + gc + 1] : 0.f;
          v.z = (gc + 2 < K) ? A[gr * K + gc + 2] : 0.f;
          v.w = (gc + 3 < K) ? A[gr * K + gc + 3] : 0.f;
        }
        As[r][c4 * 4 + 0] = v.x;
        As[r][c4 * 4 + 1] = v.y;
        As[r][c4 * 4 + 2] = v.z;
        As[r][c4 * 4 + 3] = v.w;
      }
    } else {
      for (int idx = tid; idx < BM * BK; idx += nthreads) {
        int r = idx / BK;
        int c = idx % BK;
        int gr = row0 + r;
        int gc = p0 + c;
        As[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.f;
      }
    }

    if (vec_b && (BN % 4) == 0) {
      for (int idx = tid; idx < BK * (BN / 4); idx += nthreads) {
        int r = idx / (BN / 4);
        int c4 = idx % (BN / 4);
        int gr = p0 + r;
        int gc = col0 + c4 * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gr < K && gc + 3 < N) {
          v = *reinterpret_cast<const float4 *>(&B[gr * N + gc]);
        } else if (gr < K) {
          v.x = (gc < N) ? B[gr * N + gc] : 0.f;
          v.y = (gc + 1 < N) ? B[gr * N + gc + 1] : 0.f;
          v.z = (gc + 2 < N) ? B[gr * N + gc + 2] : 0.f;
          v.w = (gc + 3 < N) ? B[gr * N + gc + 3] : 0.f;
        }
        Bs[r][c4 * 4 + 0] = v.x;
        Bs[r][c4 * 4 + 1] = v.y;
        Bs[r][c4 * 4 + 2] = v.z;
        Bs[r][c4 * 4 + 3] = v.w;
      }
    } else {
      for (int idx = tid; idx < BK * BN; idx += nthreads) {
        int r = idx / BN;
        int c = idx % BN;
        int gr = p0 + r;
        int gc = col0 + c;
        Bs[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.f;
      }
    }
    __syncthreads();

    for (int p = 0; p < BK; ++p) {
      float a_reg[TM];
      float b_reg[TN];
      for (int i = 0; i < TM; ++i) {
        a_reg[i] = As[ty * TM + i][p];
      }
      for (int j = 0; j < TN; ++j) {
        b_reg[j] = Bs[p][tx * TN + j];
      }
      for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
          acc[i][j] += a_reg[i] * b_reg[j];
        }
      }
    }
    __syncthreads();
  }

  for (int i = 0; i < TM; ++i) {
    for (int j = 0; j < TN; ++j) {
      int gr = row0 + ty * TM + i;
      int gc = col0 + tx * TN + j;
      if (gr < M && gc < N) {
        C[gr * N + gc] = alpha * acc[i][j] + beta * C[gr * N + gc];
      }
    }
  }
}

__global__ void hgemm_naive_kernel(int M, int N, int K, float alpha,
                                   const half *A, const half *B, float beta,
                                   half *C) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float sum = 0.f;
    for (int p = 0; p < K; ++p) {
      sum += __half2float(A[row * K + p]) * __half2float(B[p * N + col]);
    }
    float c = __half2float(C[row * N + col]);
    C[row * N + col] = __float2half(alpha * sum + beta * c);
  }
}

template <int TILE>
__global__ void hgemm_smem_kernel(int M, int N, int K, float alpha,
                                  const half *A, const half *B, float beta,
                                  half *C) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int col = blockIdx.x * TILE + tx;
  int row = blockIdx.y * TILE + ty;
  float sum = 0.f;
  int tiles = (K + TILE - 1) / TILE;
  for (int t = 0; t < tiles; ++t) {
    int a_col = t * TILE + tx;
    int b_row = t * TILE + ty;
    As[ty][tx] =
        (row < M && a_col < K) ? __half2float(A[row * K + a_col]) : 0.f;
    Bs[ty][tx] =
        (b_row < K && col < N) ? __half2float(B[b_row * N + col]) : 0.f;
    __syncthreads();
    for (int p = 0; p < TILE; ++p) {
      sum += As[ty][p] * Bs[p][tx];
    }
    __syncthreads();
  }
  if (row < M && col < N) {
    float c = __half2float(C[row * N + col]);
    C[row * N + col] = __float2half(alpha * sum + beta * c);
  }
}

/* WMMA 16x16x16. One warp per 16x16 output tile. M, N, K multiples of 16.
 * Accumulate in float, then apply alpha/beta and write half.
 */
__global__ void hgemm_wmma_kernel(int M, int N, int K, float alpha,
                                  const half *A, const half *B, float beta,
                                  half *C) {
#if __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  int row = blockIdx.y * 16;
  int col = blockIdx.x * 16;
  if (row >= M || col >= N) {
    return;
  }

  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
  wmma::fill_fragment(acc_frag, 0.f);

  for (int p = 0; p < K; p += 16) {
    wmma::load_matrix_sync(a_frag, A + row * K + p, K);
    wmma::load_matrix_sync(b_frag, B + p * N + col, N);
    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
  }

  __shared__ float tile[16 * 16];
  wmma::store_matrix_sync(tile, acc_frag, 16, wmma::mem_row_major);
  __syncwarp();
  for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
    int i = idx / 16;
    int j = idx % 16;
    int gr = row + i;
    int gc = col + j;
    float cij = __half2float(C[gr * N + gc]);
    float out = alpha * tile[idx] + beta * cij;
    C[gr * N + gc] = __float2half(out);
  }
#else
  (void)M;
  (void)N;
  (void)K;
  (void)alpha;
  (void)A;
  (void)B;
  (void)beta;
  (void)C;
#endif
}

extern "C" void cuda_sgemm(int variant, int M, int N, int K, float alpha,
                           const float *A, const float *B, float beta,
                           float *C) {
  if (M <= 0 || N <= 0) {
    return;
  }
  switch (variant) {
  case CLK_SGEMM_NAIVE: {
    dim3 block(16, 16);
    dim3 grid((M + 15) / 16, (N + 15) / 16);
    sgemm_naive_kernel<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    break;
  }
  case CLK_SGEMM_COALESCED: {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    sgemm_coalesced_kernel<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    break;
  }
  case CLK_SGEMM_SMEM: {
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    sgemm_smem_kernel<32><<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    break;
  }
  case CLK_SGEMM_REGBLOCK: {
    dim3 block(16, 16); /* BN/TN x BM/TM */
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    sgemm_regblock_kernel<64, 64, 8, 4, 4>
        <<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    break;
  }
  case CLK_SGEMM_VECTORIZED:
  default: {
    dim3 block(16, 16);
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    sgemm_vectorized_kernel<64, 64, 8, 4, 4>
        <<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
    break;
  }
  }
}

extern "C" void cuda_hgemm(int variant, int M, int N, int K, float alpha,
                           const uint16_t *A, const uint16_t *B, float beta,
                           uint16_t *C) {
  const half *Ah = reinterpret_cast<const half *>(A);
  const half *Bh = reinterpret_cast<const half *>(B);
  half *Ch = reinterpret_cast<half *>(C);
  if (M <= 0 || N <= 0) {
    return;
  }
  if (variant == CLK_HGEMM_WMMA && (M % 16) == 0 && (N % 16) == 0 &&
      (K % 16) == 0) {
    dim3 block(32);
    dim3 grid(N / 16, M / 16);
    hgemm_wmma_kernel<<<grid, block>>>(M, N, K, alpha, Ah, Bh, beta, Ch);
    return;
  }
  if (variant == CLK_HGEMM_NAIVE || variant == CLK_HGEMM_WMMA) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    hgemm_naive_kernel<<<grid, block>>>(M, N, K, alpha, Ah, Bh, beta, Ch);
    return;
  }
  dim3 block(32, 32);
  dim3 grid((N + 31) / 32, (M + 31) / 32);
  hgemm_smem_kernel<32><<<grid, block>>>(M, N, K, alpha, Ah, Bh, beta, Ch);
}
