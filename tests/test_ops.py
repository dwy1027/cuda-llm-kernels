import math

import numpy as np
import pytest
import torch

import cuda_llm_kernels as clk
from cuda_llm_kernels import reference


def _max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def test_extension_loads():
    assert clk.extension_loaded(), "C++/CUDA extension failed to import"


def test_sgemm_matches_numpy():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((17, 13), dtype=np.float32)
    B = rng.standard_normal((13, 9), dtype=np.float32)
    C = rng.standard_normal((17, 9), dtype=np.float32)
    got = clk.sgemm(torch.from_numpy(A), torch.from_numpy(B),
                    torch.from_numpy(C.copy()), alpha=0.7, beta=0.3)
    ref = reference.sgemm(A, B, C, alpha=0.7, beta=0.3)
    assert _max_abs(got.numpy(), ref) < 1e-4


def test_hgemm_matches_numpy():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((16, 16), dtype=np.float32)
    B = rng.standard_normal((16, 16), dtype=np.float32)
    C = np.zeros((16, 16), dtype=np.float32)
    At = torch.from_numpy(A).half()
    Bt = torch.from_numpy(B).half()
    Ct = torch.from_numpy(C).half()
    got = clk.hgemm(At, Bt, Ct).float().numpy()
    ref = (At.float().numpy() @ Bt.float().numpy())
    assert _max_abs(got, ref) < 2e-2


def test_softmax_safe_and_online():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((8, 33), dtype=np.float32) * 5
    xt = torch.from_numpy(x)
    safe = clk.softmax(xt, online=False).numpy()
    online = clk.softmax(xt, online=True).numpy()
    ref = reference.softmax(x)
    assert _max_abs(safe, ref) < 1e-5
    assert _max_abs(online, ref) < 1e-5
    # numerical stability with large logits
    big = torch.tensor([[1000.0, 1001.0, 999.0]])
    y = clk.softmax(big)
    assert torch.isfinite(y).all()
    assert abs(float(y.sum()) - 1.0) < 1e-5


def test_layernorm_rmsnorm():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((5, 64), dtype=np.float32)
    g = rng.standard_normal((64,), dtype=np.float32)
    b = rng.standard_normal((64,), dtype=np.float32)
    y = clk.layernorm(torch.from_numpy(x), torch.from_numpy(g),
                      torch.from_numpy(b)).numpy()
    ref = reference.layernorm(x, g, b)
    assert _max_abs(y, ref) < 1e-5
    yr = clk.rmsnorm(torch.from_numpy(x), torch.from_numpy(g)).numpy()
    refr = reference.rmsnorm(x, g)
    assert _max_abs(yr, refr) < 1e-5


def test_gelu_silu():
    x = torch.linspace(-4, 4, 101)
    g = clk.gelu(x)
    gref = reference.torch_gelu_new(x)
    assert float((g - gref).abs().max()) < 1e-5
    s = clk.silu(x)
    sref = torch.nn.functional.silu(x)
    assert float((s - sref).abs().max()) < 1e-5


def test_rope():
    rng = np.random.default_rng(4)
    seq, heads, dim = 7, 3, 8
    x = rng.standard_normal((seq, heads, dim), dtype=np.float32)
    half = dim // 2
    pos = np.arange(seq)[:, None]
    idx = np.arange(half)[None, :]
    freqs = 1.0 / (10000 ** (idx / half))
    ang = pos * freqs
    cos = np.cos(ang).astype(np.float32)
    sin = np.sin(ang).astype(np.float32)
    y = clk.rope(torch.from_numpy(x), torch.from_numpy(cos),
                 torch.from_numpy(sin)).numpy()
    ref = reference.rope(x, cos, sin)
    assert _max_abs(y, ref) < 1e-5


def test_attention_and_flash():
    rng = np.random.default_rng(5)
    B, H, S, D = 2, 3, 20, 16
    Q = rng.standard_normal((B, H, S, D), dtype=np.float32)
    K = rng.standard_normal((B, H, S, D), dtype=np.float32)
    V = rng.standard_normal((B, H, S, D), dtype=np.float32)
    Qt, Kt, Vt = map(torch.from_numpy, (Q, K, V))
    ref = reference.attention(Q, K, V, causal=True)
    naive = clk.attention(Qt, Kt, Vt, causal=True).numpy()
    flash = clk.flash_attention(Qt, Kt, Vt, causal=True).numpy()
    assert _max_abs(naive, ref) < 1e-4
    assert _max_abs(flash, ref) < 1e-4
    ref_nc = reference.attention(Q, K, V, causal=False)
    flash_nc = clk.flash_attention(Qt, Kt, Vt, causal=False).numpy()
    assert _max_abs(flash_nc, ref_nc) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_kernels_match_cpu():
    if not clk.cuda_available():
        pytest.skip("CUDA kernels not built or no device")
    rng = np.random.default_rng(6)
    A = torch.from_numpy(rng.standard_normal((32, 32), dtype=np.float32)).cuda()
    B = torch.from_numpy(rng.standard_normal((32, 32), dtype=np.float32)).cuda()
    C = torch.zeros(32, 32, device="cuda")
    for variant in range(5):
        got = clk.sgemm(A, B, C, variant=variant)
        ref = A @ B
        assert float((got - ref).abs().max()) < 1e-3
    x = torch.randn(4, 64, device="cuda")
    assert float((clk.softmax(x) - torch.softmax(x, dim=-1)).abs().max()) < 1e-5
    g = torch.ones(64, device="cuda")
    b = torch.zeros(64, device="cuda")
    y = clk.layernorm(x, g, b)
    yref = torch.nn.functional.layer_norm(x, (64,), g, b)
    assert float((y - yref).abs().max()) < 1e-4
    Q = torch.randn(1, 2, 16, 32, device="cuda")
    K = torch.randn(1, 2, 16, 32, device="cuda")
    V = torch.randn(1, 2, 16, 32, device="cuda")
    out = clk.flash_attention(Q, K, V, causal=True)
    ref = reference.torch_attention(Q, K, V, causal=True)
    assert float((out - ref).abs().max()) < 1e-3
