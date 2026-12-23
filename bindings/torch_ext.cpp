#include <torch/extension.h>

#include "clk/cpu_kernels.h"

#ifdef CLK_WITH_CUDA
#include "clk/cuda_kernels.h"
#include <cuda_runtime.h>
#endif

#include <cstdint>
#include <vector>

namespace {

void check_cpu_f32(const torch::Tensor &t, const char *name) {
  TORCH_CHECK(t.device().is_cpu(), name, " must be a CPU tensor");
  TORCH_CHECK(t.dtype() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

#ifdef CLK_WITH_CUDA
void check_cuda_f32(const torch::Tensor &t, const char *name) {
  TORCH_CHECK(t.device().is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.dtype() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void cuda_sync_check() {
  cudaError_t err = cudaDeviceSynchronize();
  TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err));
  err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err));
}
#endif

} // namespace

torch::Tensor sgemm(torch::Tensor A, torch::Tensor B, torch::Tensor C,
                    double alpha, double beta, int64_t variant) {
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && C.dim() == 2, "GEMM expects 2D");
  TORCH_CHECK(A.size(1) == B.size(0), "K mismatch");
  TORCH_CHECK(C.size(0) == A.size(0) && C.size(1) == B.size(1), "C shape");
  int M = (int)A.size(0), K = (int)A.size(1), N = (int)B.size(1);
  auto out = C.clone();

  if (A.device().is_cpu()) {
    check_cpu_f32(A, "A");
    check_cpu_f32(B, "B");
    check_cpu_f32(out, "C");
    if (variant == 1) {
      cpu_sgemm_blocked(M, N, K, (float)alpha, A.data_ptr<float>(),
                        B.data_ptr<float>(), (float)beta, out.data_ptr<float>());
    } else {
      cpu_sgemm(M, N, K, (float)alpha, A.data_ptr<float>(), B.data_ptr<float>(),
                (float)beta, out.data_ptr<float>());
    }
    return out;
  }
#ifdef CLK_WITH_CUDA
  check_cuda_f32(A, "A");
  check_cuda_f32(B, "B");
  check_cuda_f32(out, "C");
  cuda_sgemm((int)variant, M, N, K, (float)alpha, A.data_ptr<float>(),
             B.data_ptr<float>(), (float)beta, out.data_ptr<float>());
  cuda_sync_check();
  return out;
#else
  TORCH_CHECK(false, "CUDA kernels were not built");
#endif
}

torch::Tensor hgemm(torch::Tensor A, torch::Tensor B, torch::Tensor C,
                    double alpha, double beta, int64_t variant) {
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && C.dim() == 2, "GEMM expects 2D");
  TORCH_CHECK(A.dtype() == torch::kFloat16 && B.dtype() == torch::kFloat16 &&
                  C.dtype() == torch::kFloat16,
              "HGEMM expects float16");
  TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && C.is_contiguous(),
              "contiguous");
  int M = (int)A.size(0), K = (int)A.size(1), N = (int)B.size(1);
  auto out = C.clone();
  auto *Ap = reinterpret_cast<const uint16_t *>(A.data_ptr<at::Half>());
  auto *Bp = reinterpret_cast<const uint16_t *>(B.data_ptr<at::Half>());
  auto *Cp = reinterpret_cast<uint16_t *>(out.data_ptr<at::Half>());

  if (A.device().is_cpu()) {
    cpu_hgemm(M, N, K, (float)alpha, Ap, Bp, (float)beta, Cp);
    return out;
  }
#ifdef CLK_WITH_CUDA
  TORCH_CHECK(A.device().is_cuda(), "A must be CUDA");
  cuda_hgemm((int)variant, M, N, K, (float)alpha, Ap, Bp, (float)beta, Cp);
  cuda_sync_check();
  return out;
#else
  TORCH_CHECK(false, "CUDA kernels were not built");
#endif
}

torch::Tensor softmax(torch::Tensor x, bool online) {
  TORCH_CHECK(x.dim() >= 1, "softmax expects at least 1D");
  auto xc = x.contiguous();
  int cols = (int)xc.size(-1);
  int rows = (int)(xc.numel() / cols);
  auto y = torch::empty_like(xc);
  if (xc.device().is_cpu()) {
    check_cpu_f32(xc, "x");
    if (online) {
      cpu_online_softmax(rows, cols, xc.data_ptr<float>(), y.data_ptr<float>());
    } else {
      cpu_softmax(rows, cols, xc.data_ptr<float>(), y.data_ptr<float>());
    }
    return y.view(x.sizes());
  }
#ifdef CLK_WITH_CUDA
  check_cuda_f32(xc, "x");
  if (online) {
    cuda_online_softmax(rows, cols, xc.data_ptr<float>(), y.data_ptr<float>());
  } else {
    cuda_softmax(rows, cols, xc.data_ptr<float>(), y.data_ptr<float>());
  }
  cuda_sync_check();
  return y.view(x.sizes());
#else
  TORCH_CHECK(false, "CUDA kernels were not built");
#endif
}

torch::Tensor layernorm(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta,
                        double eps) {
  auto xc = x.contiguous();
  int cols = (int)xc.size(-1);
  int rows = (int)(xc.numel() / cols);
  auto y = torch::empty_like(xc);
  auto g = gamma.contiguous();
  auto b = beta.contiguous();
  if (xc.device().is_cpu()) {
    check_cpu_f32(xc, "x");
    check_cpu_f32(g, "gamma");
    check_cpu_f32(b, "beta");
    cpu_layernorm(rows, cols, (float)eps, xc.data_ptr<float>(),
                  g.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>());
    return y.view(x.sizes());
  }
#ifdef CLK_WITH_CUDA
  check_cuda_f32(xc, "x");
  cuda_layernorm(rows, cols, (float)eps, xc.data_ptr<float>(),
                 g.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>());
  cuda_sync_check();
  return y.view(x.sizes());
#else
  TORCH_CHECK(false, "CUDA kernels were not built");
#endif
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor weight, double eps) {
  auto xc = x.contiguous();
  int cols = (int)xc.size(-1);
  int rows = (int)(xc.numel() / cols);
  auto y = torch::empty_like(xc);
  auto w = weight.contiguous();
  if (xc.device().is_cpu()) {
    check_cpu_f32(xc, "x");
    cpu_rmsnorm(rows, cols, (float)eps, xc.data_ptr<float>(), w.data_ptr<float>(),
                y.data_ptr<float>());
    return y.view(x.sizes());
  }
#ifdef CLK_WITH_CUDA
  check_cuda_f32(xc, "x");
  cuda_rmsnorm(rows, cols, (float)eps, xc.data_ptr<float>(), w.data_ptr<float>(),
               y.data_ptr<float>());
  cuda_sync_check();
  return y.view(x.sizes());
#else
  TORCH_CHECK(false, "CUDA kernels were not built");
#endif
}

torch::Tensor gelu(torch::Tensor x) {
  auto xc = x.contiguous();
  auto y = torch::empty_like(xc);
  int n = (int)xc.numel();
  if (xc.device().is_cpu()) {
    check_cpu_f32(xc, "x");
    cpu_gelu(n, xc.data_ptr<float>(), y.data_ptr<float>());
    return y.view(x.sizes());
  }
#ifdef CLK_WITH_CUDA
  check_cuda_f32(xc, "x");
  cuda_gelu(n, xc.data_ptr<float>(), y.data_ptr<float>());
  cuda_sync_check();
  return y.view(x.sizes());
#else
  TORCH_CHECK(false, "CUDA kernels were not built");
#endif
}

torch::Tensor silu(torch::Tensor x) {
  auto xc = x.contiguous();
  auto y = torch::empty_like(xc);
  int n = (int)xc.numel();
  if (xc.device().is_cpu()) {
    check_cpu_f32(xc, "x");
    cpu_silu(n, xc.data_ptr<float>(), y.data_ptr<float>());
    return y.view(x.sizes());
  }
#ifdef CLK_WITH_CUDA
  check_cuda_f32(xc, "x");
  cuda_silu(n, xc.data_ptr<float>(), y.data_ptr<float>());
  cuda_sync_check();
  return y.view(x.sizes());
#else
  TORCH_CHECK(false, "CUDA kernels were not built");
#endif
}

torch::Tensor rope(torch::Tensor x, torch::Tensor cos, torch::Tensor sin) {
  TORCH_CHECK(x.dim() == 3, "rope expects [seq, heads, dim]");
  auto xc = x.contiguous();
  auto cc = cos.contiguous();
  auto sc = sin.contiguous();
  auto y = torch::empty_like(xc);
  int seq = (int)xc.size(0);
  int heads = (int)xc.size(1);
  int dim = (int)xc.size(2);
  TORCH_CHECK(dim % 2 == 0, "head_dim must be even");
  if (xc.device().is_cpu()) {
    check_cpu_f32(xc, "x");
    cpu_rope(seq, heads, dim, xc.data_ptr<float>(), cc.data_ptr<float>(),
             sc.data_ptr<float>(), y.data_ptr<float>());
    return y;
  }
#ifdef CLK_WITH_CUDA
  check_cuda_f32(xc, "x");
  cuda_rope(seq, heads, dim, xc.data_ptr<float>(), cc.data_ptr<float>(),
            sc.data_ptr<float>(), y.data_ptr<float>());
  cuda_sync_check();
  return y;
#else
  TORCH_CHECK(false, "CUDA kernels were not built");
#endif
}

torch::Tensor attention(torch::Tensor Q, torch::Tensor K, torch::Tensor V,
                        bool causal, bool flash) {
  TORCH_CHECK(Q.dim() == 4, "attention expects [B, H, S, D]");
  auto Qc = Q.contiguous();
  auto Kc = K.contiguous();
  auto Vc = V.contiguous();
  auto O = torch::empty_like(Qc);
  int B = (int)Qc.size(0);
  int H = (int)Qc.size(1);
  int S = (int)Qc.size(2);
  int D = (int)Qc.size(3);
  if (Qc.device().is_cpu()) {
    check_cpu_f32(Qc, "Q");
    if (flash) {
      cpu_flash_attention(B, H, S, D, Qc.data_ptr<float>(), Kc.data_ptr<float>(),
                          Vc.data_ptr<float>(), O.data_ptr<float>(),
                          causal ? 1 : 0);
    } else {
      cpu_attention(B, H, S, D, Qc.data_ptr<float>(), Kc.data_ptr<float>(),
                    Vc.data_ptr<float>(), O.data_ptr<float>(), causal ? 1 : 0);
    }
    return O;
  }
#ifdef CLK_WITH_CUDA
  check_cuda_f32(Qc, "Q");
  if (flash) {
    cuda_flash_attention(B, H, S, D, Qc.data_ptr<float>(), Kc.data_ptr<float>(),
                         Vc.data_ptr<float>(), O.data_ptr<float>(),
                         causal ? 1 : 0);
  } else {
    cuda_attention(B, H, S, D, Qc.data_ptr<float>(), Kc.data_ptr<float>(),
                   Vc.data_ptr<float>(), O.data_ptr<float>(), causal ? 1 : 0);
  }
  cuda_sync_check();
  return O;
#else
  TORCH_CHECK(false, "CUDA kernels were not built");
#endif
}

bool cuda_built() {
#ifdef CLK_WITH_CUDA
  return true;
#else
  return false;
#endif
}

bool cuda_available() {
#ifdef CLK_WITH_CUDA
  return clk_cuda_available() != 0;
#else
  return false;
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sgemm", &sgemm, "SGEMM");
  m.def("hgemm", &hgemm, "HGEMM");
  m.def("softmax", &softmax, "Softmax");
  m.def("layernorm", &layernorm, "LayerNorm");
  m.def("rmsnorm", &rmsnorm, "RMSNorm");
  m.def("gelu", &gelu, "GELU (tanh approx)");
  m.def("silu", &silu, "SiLU");
  m.def("rope", &rope, "Rotary embedding");
  m.def("attention", &attention, "Attention");
  m.def("cuda_built", &cuda_built, "Whether CUDA kernels were compiled");
  m.def("cuda_available", &cuda_available, "Whether a CUDA device is present");
}
