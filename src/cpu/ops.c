#include "clk/cpu_kernels.h"

#include <math.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void cpu_softmax(int rows, int cols, const float *x, float *y) {
  for (int r = 0; r < rows; ++r) {
    const float *xr = x + r * cols;
    float *yr = y + r * cols;
    float m = xr[0];
    for (int c = 1; c < cols; ++c) {
      if (xr[c] > m) {
        m = xr[c];
      }
    }
    float sum = 0.f;
    for (int c = 0; c < cols; ++c) {
      yr[c] = expf(xr[c] - m);
      sum += yr[c];
    }
    float inv = 1.f / sum;
    for (int c = 0; c < cols; ++c) {
      yr[c] *= inv;
    }
  }
}

void cpu_online_softmax(int rows, int cols, const float *x, float *y) {
  for (int r = 0; r < rows; ++r) {
    const float *xr = x + r * cols;
    float *yr = y + r * cols;
    float m = -INFINITY;
    float l = 0.f;
    for (int c = 0; c < cols; ++c) {
      float m_new = xr[c] > m ? xr[c] : m;
      l = l * expf(m - m_new) + expf(xr[c] - m_new);
      m = m_new;
    }
    for (int c = 0; c < cols; ++c) {
      yr[c] = expf(xr[c] - m) / l;
    }
  }
}

void cpu_layernorm(int rows, int cols, float eps, const float *x,
                   const float *gamma, const float *beta, float *y) {
  for (int r = 0; r < rows; ++r) {
    const float *xr = x + r * cols;
    float *yr = y + r * cols;
    float mean = 0.f;
    for (int c = 0; c < cols; ++c) {
      mean += xr[c];
    }
    mean /= (float)cols;
    float var = 0.f;
    for (int c = 0; c < cols; ++c) {
      float d = xr[c] - mean;
      var += d * d;
    }
    var /= (float)cols;
    float inv = 1.f / sqrtf(var + eps);
    for (int c = 0; c < cols; ++c) {
      float g = gamma ? gamma[c] : 1.f;
      float b = beta ? beta[c] : 0.f;
      yr[c] = (xr[c] - mean) * inv * g + b;
    }
  }
}

void cpu_rmsnorm(int rows, int cols, float eps, const float *x,
                 const float *weight, float *y) {
  for (int r = 0; r < rows; ++r) {
    const float *xr = x + r * cols;
    float *yr = y + r * cols;
    float ms = 0.f;
    for (int c = 0; c < cols; ++c) {
      ms += xr[c] * xr[c];
    }
    ms /= (float)cols;
    float inv = 1.f / sqrtf(ms + eps);
    for (int c = 0; c < cols; ++c) {
      float w = weight ? weight[c] : 1.f;
      yr[c] = xr[c] * inv * w;
    }
  }
}

void cpu_gelu(int n, const float *x, float *y) {
  const float k = 0.7978845608028654f; /* sqrt(2/pi) */
  for (int i = 0; i < n; ++i) {
    float v = x[i];
    float u = k * (v + 0.044715f * v * v * v);
    y[i] = 0.5f * v * (1.f + tanhf(u));
  }
}

void cpu_gelu_erf(int n, const float *x, float *y) {
  const float inv_sqrt2 = 0.7071067811865475f;
  for (int i = 0; i < n; ++i) {
    float v = x[i];
    y[i] = 0.5f * v * (1.f + erff(v * inv_sqrt2));
  }
}

void cpu_silu(int n, const float *x, float *y) {
  for (int i = 0; i < n; ++i) {
    float v = x[i];
    y[i] = v / (1.f + expf(-v));
  }
}

void cpu_rope(int seq, int n_heads, int head_dim, const float *x,
              const float *cos, const float *sin, float *y) {
  int half = head_dim / 2;
  for (int s = 0; s < seq; ++s) {
    for (int h = 0; h < n_heads; ++h) {
      const float *xs = x + ((s * n_heads + h) * head_dim);
      float *ys = y + ((s * n_heads + h) * head_dim);
      const float *c = cos + s * half;
      const float *sn = sin + s * half;
      for (int i = 0; i < half; ++i) {
        float x0 = xs[i];
        float x1 = xs[i + half];
        ys[i] = x0 * c[i] - x1 * sn[i];
        ys[i + half] = x0 * sn[i] + x1 * c[i];
      }
    }
  }
}

static void attention_one(int seq, int dim, const float *Q, const float *K,
                          const float *V, float *O, int causal) {
  float scale = 1.f / sqrtf((float)dim);
  float *scores = (float *)malloc((size_t)seq * sizeof(float));
  if (!scores) {
    return;
  }
  for (int i = 0; i < seq; ++i) {
    int last = causal ? i : (seq - 1);
    float m = -INFINITY;
    for (int j = 0; j <= last; ++j) {
      float dot = 0.f;
      for (int d = 0; d < dim; ++d) {
        dot += Q[i * dim + d] * K[j * dim + d];
      }
      scores[j] = dot * scale;
      if (scores[j] > m) {
        m = scores[j];
      }
    }
    float sum = 0.f;
    for (int j = 0; j <= last; ++j) {
      scores[j] = expf(scores[j] - m);
      sum += scores[j];
    }
    float inv = 1.f / sum;
    for (int d = 0; d < dim; ++d) {
      float acc = 0.f;
      for (int j = 0; j <= last; ++j) {
        acc += scores[j] * inv * V[j * dim + d];
      }
      O[i * dim + d] = acc;
    }
  }
  free(scores);
}

void cpu_attention(int batch, int heads, int seq, int dim, const float *Q,
                   const float *K, const float *V, float *O, int causal) {
  int stride = seq * dim;
  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < heads; ++h) {
      int off = (b * heads + h) * stride;
      attention_one(seq, dim, Q + off, K + off, V + off, O + off, causal);
    }
  }
}

/* FlashAttention-style tiled online softmax. Same math as cpu_attention,
 * with running max / normalizer so the full score matrix is never stored.
 */
void cpu_flash_attention(int batch, int heads, int seq, int dim, const float *Q,
                         const float *K, const float *V, float *O, int causal) {
  const int Br = 32;
  const int Bc = 32;
  float scale = 1.f / sqrtf((float)dim);
  int stride = seq * dim;
  float *Oi = (float *)malloc((size_t)Br * (size_t)dim * sizeof(float));
  float *mi = (float *)malloc((size_t)Br * sizeof(float));
  float *li = (float *)malloc((size_t)Br * sizeof(float));
  float *S = (float *)malloc((size_t)Br * (size_t)Bc * sizeof(float));
  if (!Oi || !mi || !li || !S) {
    free(Oi);
    free(mi);
    free(li);
    free(S);
    return;
  }

  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < heads; ++h) {
      int off = (b * heads + h) * stride;
      const float *Qh = Q + off;
      const float *Kh = K + off;
      const float *Vh = V + off;
      float *Oh = O + off;

      for (int i0 = 0; i0 < seq; i0 += Br) {
        int br = i0 + Br < seq ? Br : seq - i0;
        for (int r = 0; r < br; ++r) {
          mi[r] = -INFINITY;
          li[r] = 0.f;
          for (int d = 0; d < dim; ++d) {
            Oi[r * dim + d] = 0.f;
          }
        }
        for (int j0 = 0; j0 < seq; j0 += Bc) {
          int bc = j0 + Bc < seq ? Bc : seq - j0;
          if (causal && j0 > i0 + br - 1) {
            break;
          }
          for (int r = 0; r < br; ++r) {
            int qi = i0 + r;
            float m_tile = -INFINITY;
            for (int c = 0; c < bc; ++c) {
              int kj = j0 + c;
              float s = -INFINITY;
              if (!causal || kj <= qi) {
                float dot = 0.f;
                for (int d = 0; d < dim; ++d) {
                  dot += Qh[qi * dim + d] * Kh[kj * dim + d];
                }
                s = dot * scale;
              }
              S[r * Bc + c] = s;
              if (s > m_tile) {
                m_tile = s;
              }
            }
            float m_new = mi[r] > m_tile ? mi[r] : m_tile;
            float alpha = expf(mi[r] - m_new);
            float l_tile = 0.f;
            for (int c = 0; c < bc; ++c) {
              float p = (S[r * Bc + c] == -INFINITY)
                            ? 0.f
                            : expf(S[r * Bc + c] - m_new);
              S[r * Bc + c] = p;
              l_tile += p;
            }
            for (int d = 0; d < dim; ++d) {
              Oi[r * dim + d] *= alpha;
            }
            for (int c = 0; c < bc; ++c) {
              int kj = j0 + c;
              float p = S[r * Bc + c];
              if (p == 0.f) {
                continue;
              }
              for (int d = 0; d < dim; ++d) {
                Oi[r * dim + d] += p * Vh[kj * dim + d];
              }
            }
            li[r] = li[r] * alpha + l_tile;
            mi[r] = m_new;
          }
        }
        for (int r = 0; r < br; ++r) {
          float inv = 1.f / li[r];
          int qi = i0 + r;
          for (int d = 0; d < dim; ++d) {
            Oh[qi * dim + d] = Oi[r * dim + d] * inv;
          }
        }
      }
    }
  }
  free(Oi);
  free(mi);
  free(li);
  free(S);
}
