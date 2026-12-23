"""GPT-2 wiring test with random weights (no download required)."""

import torch

from cuda_llm_kernels.gpt2 import GPT2, GPT2Config, torch_reference_forward


def _rand_weights(cfg: GPT2Config, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    C = cfg.n_embd
    w = {
        "transformer.wte.weight": torch.randn(cfg.vocab_size, C, generator=g) * 0.02,
        "transformer.wpe.weight": torch.randn(cfg.n_positions, C, generator=g) * 0.02,
        "transformer.ln_f.weight": torch.ones(C),
        "transformer.ln_f.bias": torch.zeros(C),
    }
    for i in range(cfg.n_layer):
        p = f"transformer.h.{i}."
        w[p + "ln_1.weight"] = torch.ones(C)
        w[p + "ln_1.bias"] = torch.zeros(C)
        w[p + "attn.c_attn.weight"] = torch.randn(C, 3 * C, generator=g) * 0.02
        w[p + "attn.c_attn.bias"] = torch.zeros(3 * C)
        w[p + "attn.c_proj.weight"] = torch.randn(C, C, generator=g) * 0.02
        w[p + "attn.c_proj.bias"] = torch.zeros(C)
        w[p + "ln_2.weight"] = torch.ones(C)
        w[p + "ln_2.bias"] = torch.zeros(C)
        w[p + "mlp.c_fc.weight"] = torch.randn(C, 4 * C, generator=g) * 0.02
        w[p + "mlp.c_fc.bias"] = torch.zeros(4 * C)
        w[p + "mlp.c_proj.weight"] = torch.randn(4 * C, C, generator=g) * 0.02
        w[p + "mlp.c_proj.bias"] = torch.zeros(C)
    return w


def test_tiny_gpt2_matches_pytorch():
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=16, n_positions=32, vocab_size=50)
    weights = _rand_weights(cfg)
    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    model = GPT2(cfg, weights, use_flash=True)
    with torch.no_grad():
        got = model.forward(ids)
        ref = torch_reference_forward(cfg, weights, ids)
    assert got.shape == ref.shape
    assert float((got - ref).abs().max()) < 1e-4
