#include "clk/cuda_kernels.h"

#include <cuda_runtime.h>
#include <math.h>

/* Naive attention: one thread per (batch, head, query). Materializes the
 * score row in registers/global scratch via a per-thread loop. Used as a
 * correctness baseline against the tiled kernel.
 */
__global__ void attention_naive_kernel(int batch, int heads, int seq, int dim,
                                       const float *Q, const float *K,
                                       const float *V, float *O, int causal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = batch * heads * seq;
  if (idx >= total) {
    return;
  }
  int i = idx % seq;
  int bh = idx / seq;
  int stride = seq * dim;
  const float *Qh = Q + bh * stride;
  const float *Kh = K + bh * stride;
  const float *Vh = V + bh * stride;
  float *Oh = O + bh * stride;

  float scale = rsqrtf((float)dim);
  int last = causal ? i : (seq - 1);

  float m = -INFINITY;
  for (int j = 0; j <= last; ++j) {
    float dot = 0.f;
    for (int d = 0; d < dim; ++d) {
      dot += Qh[i * dim + d] * Kh[j * dim + d];
    }
    float s = dot * scale;
    if (s > m) {
      m = s;
    }
  }
  /* Second pass: accumulate weighted V. Scores are recomputed to avoid a
   * seq-length scratch buffer per thread.
   */
  float sum = 0.f;
  for (int d = 0; d < dim; ++d) {
    Oh[i * dim + d] = 0.f;
  }
  for (int j = 0; j <= last; ++j) {
    float dot = 0.f;
    for (int d = 0; d < dim; ++d) {
      dot += Qh[i * dim + d] * Kh[j * dim + d];
    }
    float p = expf(dot * scale - m);
    sum += p;
    for (int d = 0; d < dim; ++d) {
      Oh[i * dim + d] += p * Vh[j * dim + d];
    }
  }
  float inv = 1.f / sum;
  for (int d = 0; d < dim; ++d) {
    Oh[i * dim + d] *= inv;
  }
}

/* FlashAttention-style tiled attention (Dao et al., 2022).
 * One block owns Br query rows of one (batch, head). K/V are streamed in
 * tiles of Bc. Online softmax keeps running max m and normalizer l so the
 * full S = QK^T matrix is never written to HBM.
 *
 * Constraints of this implementation: dim <= 64, Br = Bc = 32.
 */
template <int Br, int Bc, int DMAX>
__global__ void flash_attention_kernel(int batch, int heads, int seq, int dim,
                                       const float *Q, const float *K,
                                       const float *V, float *O, int causal) {
  int bh = blockIdx.y;
  int q_tile = blockIdx.x;
  int i0 = q_tile * Br;
  if (bh >= batch * heads || i0 >= seq) {
    return;
  }

  int stride = seq * dim;
  const float *Qh = Q + bh * stride;
  const float *Kh = K + bh * stride;
  const float *Vh = V + bh * stride;
  float *Oh = O + bh * stride;

  __shared__ float Qs[Br][DMAX];
  __shared__ float Ks[Bc][DMAX];
  __shared__ float Vs[Bc][DMAX];
  __shared__ float Os[Br][DMAX];
  __shared__ float Ss[Br][Bc];
  __shared__ float ms[Br];
  __shared__ float ls[Br];

  int tid = threadIdx.x;
  int nthreads = blockDim.x;
  float scale = rsqrtf((float)dim);

  for (int idx = tid; idx < Br * dim; idx += nthreads) {
    int r = idx / dim;
    int d = idx % dim;
    int qi = i0 + r;
    Qs[r][d] = (qi < seq) ? Qh[qi * dim + d] : 0.f;
    Os[r][d] = 0.f;
  }
  for (int r = tid; r < Br; r += nthreads) {
    ms[r] = -INFINITY;
    ls[r] = 0.f;
  }
  __syncthreads();

  int br = (i0 + Br < seq) ? Br : (seq - i0);

  for (int j0 = 0; j0 < seq; j0 += Bc) {
    if (causal && j0 > i0 + br - 1) {
      break;
    }
    int bc = (j0 + Bc < seq) ? Bc : (seq - j0);

    for (int idx = tid; idx < Bc * dim; idx += nthreads) {
      int r = idx / dim;
      int d = idx % dim;
      int kj = j0 + r;
      Ks[r][d] = (r < bc && kj < seq) ? Kh[kj * dim + d] : 0.f;
      Vs[r][d] = (r < bc && kj < seq) ? Vh[kj * dim + d] : 0.f;
    }
    __syncthreads();

    /* Scores: each thread handles a subset of (query, key) pairs. */
    for (int idx = tid; idx < Br * Bc; idx += nthreads) {
      int r = idx / Bc;
      int c = idx % Bc;
      int qi = i0 + r;
      int kj = j0 + c;
      float s = -INFINITY;
      if (r < br && c < bc && qi < seq && kj < seq && (!causal || kj <= qi)) {
        float dot = 0.f;
        for (int d = 0; d < dim; ++d) {
          dot += Qs[r][d] * Ks[c][d];
        }
        s = dot * scale;
      }
      Ss[r][c] = s;
    }
    __syncthreads();

    /* Online softmax update, one thread per query row in the tile. */
    for (int r = tid; r < br; r += nthreads) {
      float m_tile = -INFINITY;
      for (int c = 0; c < bc; ++c) {
        m_tile = fmaxf(m_tile, Ss[r][c]);
      }
      float m_new = fmaxf(ms[r], m_tile);
      float alpha = expf(ms[r] - m_new);
      float l_tile = 0.f;
      for (int c = 0; c < bc; ++c) {
        float p = (Ss[r][c] == -INFINITY) ? 0.f : expf(Ss[r][c] - m_new);
        Ss[r][c] = p;
        l_tile += p;
      }
      for (int d = 0; d < dim; ++d) {
        Os[r][d] *= alpha;
      }
      for (int c = 0; c < bc; ++c) {
        float p = Ss[r][c];
        if (p == 0.f) {
          continue;
        }
        for (int d = 0; d < dim; ++d) {
          Os[r][d] += p * Vs[c][d];
        }
      }
      ls[r] = ls[r] * alpha + l_tile;
      ms[r] = m_new;
    }
    __syncthreads();
  }

  for (int idx = tid; idx < br * dim; idx += nthreads) {
    int r = idx / dim;
    int d = idx % dim;
    int qi = i0 + r;
    float inv = 1.f / ls[r];
    Oh[qi * dim + d] = Os[r][d] * inv;
  }
}

extern "C" void cuda_attention(int batch, int heads, int seq, int dim,
                               const float *Q, const float *K, const float *V,
                               float *O, int causal) {
  int total = batch * heads * seq;
  if (total <= 0) {
    return;
  }
  int threads = 128;
  attention_naive_kernel<<<(total + threads - 1) / threads, threads>>>(
      batch, heads, seq, dim, Q, K, V, O, causal);
}

extern "C" void cuda_flash_attention(int batch, int heads, int seq, int dim,
                                     const float *Q, const float *K,
                                     const float *V, float *O, int causal) {
  if (batch <= 0 || heads <= 0 || seq <= 0 || dim <= 0) {
    return;
  }
  if (dim > 64) {
    cuda_attention(batch, heads, seq, dim, Q, K, V, O, causal);
    return;
  }
  const int Br = 32;
  dim3 block(128);
  dim3 grid((seq + Br - 1) / Br, batch * heads);
  flash_attention_kernel<32, 32, 64>
      <<<grid, block>>>(batch, heads, seq, dim, Q, K, V, O, causal);
}
