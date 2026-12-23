"""Hand-written kernels for a GPT-2-style forward pass."""

from __future__ import annotations

from typing import Optional

import torch

from . import reference

try:
    from . import _C  # type: ignore
except ImportError:
    try:
        import cuda_llm_kernels_C as _C  # type: ignore
    except ImportError:
        _C = None

__all__ = [
    "sgemm",
    "hgemm",
    "softmax",
    "layernorm",
    "rmsnorm",
    "gelu",
    "silu",
    "rope",
    "attention",
    "flash_attention",
    "cuda_built",
    "cuda_available",
    "extension_loaded",
]


def extension_loaded() -> bool:
    return _C is not None


def cuda_built() -> bool:
    return bool(_C is not None and _C.cuda_built())


def cuda_available() -> bool:
    return bool(_C is not None and _C.cuda_available())


def _use_ext(t: torch.Tensor) -> bool:
    if _C is None:
        return False
    if t.device.type == "cuda":
        return cuda_built() and cuda_available()
    return True


def sgemm(A: torch.Tensor, B: torch.Tensor, C: Optional[torch.Tensor] = None,
          alpha: float = 1.0, beta: float = 0.0, variant: int = 4) -> torch.Tensor:
    if C is None:
        C = torch.zeros(A.size(0), B.size(1), dtype=A.dtype, device=A.device)
        beta = 0.0
    if _use_ext(A):
        cpu_variant = 1 if A.device.type == "cpu" else variant
        return _C.sgemm(A.contiguous(), B.contiguous(), C.contiguous(),
                        alpha, beta, cpu_variant)
    out = alpha * (A @ B)
    if beta != 0.0:
        out = out + beta * C
    return out


def hgemm(A: torch.Tensor, B: torch.Tensor, C: Optional[torch.Tensor] = None,
          alpha: float = 1.0, beta: float = 0.0, variant: int = 1) -> torch.Tensor:
    if C is None:
        C = torch.zeros(A.size(0), B.size(1), dtype=A.dtype, device=A.device)
        beta = 0.0
    if _use_ext(A):
        return _C.hgemm(A.contiguous(), B.contiguous(), C.contiguous(),
                        alpha, beta, variant)
    out = alpha * (A.float() @ B.float())
    if beta != 0.0:
        out = out + beta * C.float()
    return out.to(dtype=A.dtype)


def softmax(x: torch.Tensor, online: bool = False) -> torch.Tensor:
    if _use_ext(x):
        return _C.softmax(x.contiguous(), online)
    return torch.softmax(x, dim=-1)


def layernorm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
              eps: float = 1e-5) -> torch.Tensor:
    if _use_ext(x):
        return _C.layernorm(x.contiguous(), gamma.contiguous(), beta.contiguous(),
                            eps)
    return torch.nn.functional.layer_norm(x, (x.size(-1),), gamma, beta, eps)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    if _use_ext(x):
        return _C.rmsnorm(x.contiguous(), weight.contiguous(), eps)
    ms = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * weight


def gelu(x: torch.Tensor) -> torch.Tensor:
    if _use_ext(x):
        return _C.gelu(x.contiguous())
    return reference.torch_gelu_new(x)


def silu(x: torch.Tensor) -> torch.Tensor:
    if _use_ext(x):
        return _C.silu(x.contiguous())
    return torch.nn.functional.silu(x)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if _use_ext(x):
        return _C.rope(x.contiguous(), cos.contiguous(), sin.contiguous())
    half = x.size(-1) // 2
    x0, x1 = x[..., :half], x[..., half:]
    c = cos[:, None, :]
    s = sin[:, None, :]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.cat([y0, y1], dim=-1)


def attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
              causal: bool = True) -> torch.Tensor:
    if _use_ext(Q):
        return _C.attention(Q.contiguous(), K.contiguous(), V.contiguous(),
                            causal, False)
    return reference.torch_attention(Q, K, V, causal)


def flash_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                    causal: bool = True) -> torch.Tensor:
    if _use_ext(Q):
        return _C.attention(Q.contiguous(), K.contiguous(), V.contiguous(),
                            causal, True)
    return reference.torch_attention(Q, K, V, causal)
