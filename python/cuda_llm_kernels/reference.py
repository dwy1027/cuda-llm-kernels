"""NumPy / PyTorch reference implementations used by tests and the GPT-2 path."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def sgemm(A: np.ndarray, B: np.ndarray, C: np.ndarray | None = None,
          alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
    A = np.asarray(A, dtype=np.float32)
    B = np.asarray(B, dtype=np.float32)
    out = alpha * (A @ B)
    if C is None or beta == 0.0:
        return out.astype(np.float32)
    return (out + beta * np.asarray(C, dtype=np.float32)).astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
              eps: float = 1e-5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    y = (x - mean) / np.sqrt(var + eps)
    return (y * gamma + beta).astype(np.float32)


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ms + eps)
    return (y * weight).astype(np.float32)


def gelu(x: np.ndarray) -> np.ndarray:
    """GPT-2 gelu_new (tanh approximation)."""
    x = np.asarray(x, dtype=np.float32)
    k = np.float32(math.sqrt(2.0 / math.pi))
    u = k * (x + np.float32(0.044715) * x * x * x)
    return (0.5 * x * (1.0 + np.tanh(u))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    y0 = x0 * cos[:, None, :] - x1 * sin[:, None, :]
    y1 = x0 * sin[:, None, :] + x1 * cos[:, None, :]
    return np.concatenate([y0, y1], axis=-1).astype(np.float32)


def attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray,
              causal: bool = True) -> np.ndarray:
    Q = np.asarray(Q, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)
    V = np.asarray(V, dtype=np.float32)
    scale = 1.0 / math.sqrt(Q.shape[-1])
    scores = np.matmul(Q, np.swapaxes(K, -1, -2)) * scale
    if causal:
        seq = Q.shape[-2]
        mask = np.triu(np.ones((seq, seq), dtype=bool), k=1)
        scores = np.where(mask, np.float32(-1e9), scores)
    w = softmax(scores)
    return np.matmul(w, V).astype(np.float32)


def torch_gelu_new(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(
        math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def torch_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                    causal: bool = True) -> torch.Tensor:
    scale = 1.0 / math.sqrt(Q.size(-1))
    scores = torch.matmul(Q, K.transpose(-1, -2)) * scale
    if causal:
        seq = Q.size(-2)
        mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool, device=Q.device),
                          diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    w = F.softmax(scores, dim=-1)
    return torch.matmul(w, V)
