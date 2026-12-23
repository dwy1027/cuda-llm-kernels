"""Minimal GPT-2 small forward pass using this repository's kernels."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import attention, flash_attention, gelu, layernorm, sgemm


@dataclass
class GPT2Config:
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    n_positions: int = 1024
    vocab_size: int = 50257
    layer_norm_epsilon: float = 1e-5


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """HuggingFace GPT-2 Conv1D: weight is [in, out], y = x @ W + b."""
    orig = x.shape
    x2 = x.reshape(-1, orig[-1]).contiguous()
    y = sgemm(x2, weight.contiguous(), alpha=1.0, beta=0.0)
    y = y + bias
    return y.reshape(*orig[:-1], weight.size(1))


def load_hf_state(weights_dir: str | Path) -> tuple[GPT2Config, dict[str, torch.Tensor]]:
    weights_dir = Path(weights_dir)
    cfg_path = weights_dir / "config.json"
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text())
        cfg = GPT2Config(
            n_layer=int(raw.get("n_layer", 12)),
            n_head=int(raw.get("n_head", 12)),
            n_embd=int(raw.get("n_embd", 768)),
            n_positions=int(raw.get("n_positions", raw.get("n_ctx", 1024))),
            vocab_size=int(raw.get("vocab_size", 50257)),
            layer_norm_epsilon=float(raw.get("layer_norm_epsilon", 1e-5)),
        )
    else:
        cfg = GPT2Config()

    st_path = weights_dir / "model.safetensors"
    bin_path = weights_dir / "pytorch_model.bin"
    tensors: dict[str, torch.Tensor] = {}
    if st_path.exists():
        from safetensors.torch import load_file
        tensors = {k: v.float().contiguous() for k, v in load_file(str(st_path)).items()}
    elif bin_path.exists():
        blob = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        tensors = {k: v.float().contiguous() for k, v in blob.items()}
    else:
        npz = weights_dir / "gpt2_small.npz"
        if not npz.exists():
            raise FileNotFoundError(
                f"No model.safetensors, pytorch_model.bin, or gpt2_small.npz in {weights_dir}"
            )
        data = np.load(npz)
        tensors = {k: torch.from_numpy(data[k]).float().contiguous() for k in data.files}
    return cfg, tensors


class GPT2:
    def __init__(self, cfg: GPT2Config, weights: dict[str, torch.Tensor],
                 use_flash: bool = True):
        self.cfg = cfg
        self.w = weights
        self.use_flash = use_flash

    def _w(self, name: str) -> torch.Tensor:
        if name in self.w:
            return self.w[name]
        alt = name.replace("transformer.", "")
        if alt in self.w:
            return self.w[alt]
        raise KeyError(name)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids: [batch, seq] int64. Returns logits [batch, seq, vocab]."""
        cfg = self.cfg
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        B, T = input_ids.shape
        assert T <= cfg.n_positions
        device = input_ids.device
        wte = self._w("transformer.wte.weight").to(device)
        wpe = self._w("transformer.wpe.weight").to(device)
        tok = wte[input_ids]  # [B, T, C]
        pos = wpe[torch.arange(T, device=device)]
        x = tok + pos

        head_dim = cfg.n_embd // cfg.n_head
        attn_fn = flash_attention if self.use_flash else attention

        for i in range(cfg.n_layer):
            p = f"transformer.h.{i}."
            residual = x
            h = layernorm(x, self._w(p + "ln_1.weight").to(device),
                          self._w(p + "ln_1.bias").to(device),
                          cfg.layer_norm_epsilon)
            qkv = _linear(h, self._w(p + "attn.c_attn.weight").to(device),
                          self._w(p + "attn.c_attn.bias").to(device))
            q, k, v = qkv.split(cfg.n_embd, dim=-1)
            q = q.view(B, T, cfg.n_head, head_dim).transpose(1, 2).contiguous()
            k = k.view(B, T, cfg.n_head, head_dim).transpose(1, 2).contiguous()
            v = v.view(B, T, cfg.n_head, head_dim).transpose(1, 2).contiguous()
            y = attn_fn(q, k, v, causal=True)
            y = y.transpose(1, 2).contiguous().view(B, T, cfg.n_embd)
            y = _linear(y, self._w(p + "attn.c_proj.weight").to(device),
                        self._w(p + "attn.c_proj.bias").to(device))
            x = residual + y

            residual = x
            h = layernorm(x, self._w(p + "ln_2.weight").to(device),
                          self._w(p + "ln_2.bias").to(device),
                          cfg.layer_norm_epsilon)
            h = _linear(h, self._w(p + "mlp.c_fc.weight").to(device),
                        self._w(p + "mlp.c_fc.bias").to(device))
            h = gelu(h)
            h = _linear(h, self._w(p + "mlp.c_proj.weight").to(device),
                        self._w(p + "mlp.c_proj.bias").to(device))
            x = residual + h

        x = layernorm(x, self._w("transformer.ln_f.weight").to(device),
                      self._w("transformer.ln_f.bias").to(device),
                      cfg.layer_norm_epsilon)
        # Weight tying: logits = x @ wte^T
        logits = torch.matmul(x, wte.t())
        return logits


def torch_reference_forward(cfg: GPT2Config, weights: dict[str, torch.Tensor],
                            input_ids: torch.Tensor) -> torch.Tensor:
    """PyTorch reference GPT-2 forward used to check the kernel path."""
    def W(name: str) -> torch.Tensor:
        if name in weights:
            return weights[name]
        return weights[name.replace("transformer.", "")]

    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    B, T = input_ids.shape
    wte = W("transformer.wte.weight")
    wpe = W("transformer.wpe.weight")
    x = wte[input_ids] + wpe[torch.arange(T)]
    head_dim = cfg.n_embd // cfg.n_head
    scale = 1.0 / math.sqrt(head_dim)

    for i in range(cfg.n_layer):
        p = f"transformer.h.{i}."
        residual = x
        h = torch.nn.functional.layer_norm(
            x, (cfg.n_embd,), W(p + "ln_1.weight"), W(p + "ln_1.bias"),
            cfg.layer_norm_epsilon)
        qkv = h @ W(p + "attn.c_attn.weight") + W(p + "attn.c_attn.bias")
        q, k, v = qkv.split(cfg.n_embd, dim=-1)
        q = q.view(B, T, cfg.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, cfg.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, cfg.n_head, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        y = torch.matmul(torch.softmax(scores, dim=-1), v)
        y = y.transpose(1, 2).contiguous().view(B, T, cfg.n_embd)
        y = y @ W(p + "attn.c_proj.weight") + W(p + "attn.c_proj.bias")
        x = residual + y

        residual = x
        h = torch.nn.functional.layer_norm(
            x, (cfg.n_embd,), W(p + "ln_2.weight"), W(p + "ln_2.bias"),
            cfg.layer_norm_epsilon)
        h = h @ W(p + "mlp.c_fc.weight") + W(p + "mlp.c_fc.bias")
        h = 0.5 * h * (1.0 + torch.tanh(
            math.sqrt(2.0 / math.pi) * (h + 0.044715 * torch.pow(h, 3.0))))
        h = h @ W(p + "mlp.c_proj.weight") + W(p + "mlp.c_proj.bias")
        x = residual + h

    x = torch.nn.functional.layer_norm(
        x, (cfg.n_embd,), W("transformer.ln_f.weight"), W("transformer.ln_f.bias"),
        cfg.layer_norm_epsilon)
    return torch.matmul(x, wte.t())
