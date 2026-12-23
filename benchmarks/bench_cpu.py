#!/usr/bin/env python3
"""CPU timings for the reference kernels vs NumPy / PyTorch."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import cuda_llm_kernels as clk

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
torch.set_num_threads(1)


def median_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return samples[len(samples) // 2]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/cpu_bench.csv")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--iters", type=int, default=31)
    args = p.parse_args()

    rows = []
    rng = np.random.default_rng(0)

    for n in (64, 128, 256):
        A = torch.from_numpy(rng.standard_normal((n, n), dtype=np.float32))
        B = torch.from_numpy(rng.standard_normal((n, n), dtype=np.float32))
        C = torch.zeros(n, n)
        An, Bn = A.numpy(), B.numpy()

        def run_clk():
            clk.sgemm(A, B, C)

        def run_np():
            An @ Bn

        def run_torch():
            A @ B

        rows.append(("sgemm", n, "clk_cpu", median_ms(run_clk, args.warmup, args.iters)))
        rows.append(("sgemm", n, "numpy", median_ms(run_np, args.warmup, args.iters)))
        rows.append(("sgemm", n, "pytorch", median_ms(run_torch, args.warmup, args.iters)))

    x = torch.from_numpy(rng.standard_normal((128, 768), dtype=np.float32))
    g = torch.ones(768)
    b = torch.zeros(768)
    rows.append(("softmax", 768, "clk_cpu",
                 median_ms(lambda: clk.softmax(x), args.warmup, args.iters)))
    rows.append(("softmax", 768, "pytorch",
                 median_ms(lambda: torch.softmax(x, dim=-1), args.warmup, args.iters)))
    rows.append(("layernorm", 768, "clk_cpu",
                 median_ms(lambda: clk.layernorm(x, g, b), args.warmup, args.iters)))
    rows.append(("layernorm", 768, "pytorch",
                 median_ms(lambda: torch.nn.functional.layer_norm(x, (768,), g, b),
                           args.warmup, args.iters)))
    rows.append(("gelu", 768, "clk_cpu",
                 median_ms(lambda: clk.gelu(x), args.warmup, args.iters)))
    rows.append(("gelu", 768, "pytorch",
                 median_ms(lambda: torch.nn.functional.gelu(x, approximate="tanh"),
                           args.warmup, args.iters)))

    Q = torch.from_numpy(rng.standard_normal((1, 12, 64, 64), dtype=np.float32))
    K = torch.from_numpy(rng.standard_normal((1, 12, 64, 64), dtype=np.float32))
    V = torch.from_numpy(rng.standard_normal((1, 12, 64, 64), dtype=np.float32))
    rows.append(("flash_attention", 64, "clk_cpu",
                 median_ms(lambda: clk.flash_attention(Q, K, V, True),
                           args.warmup, args.iters)))
    rows.append(("attention_naive", 64, "clk_cpu",
                 median_ms(lambda: clk.attention(Q, K, V, True),
                           args.warmup, args.iters)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["op", "size", "impl", "median_ms"])
        for r in rows:
            w.writerow(r)
            print(f"{r[0]:16s} size={r[1]:<4d} {r[2]:10s} {r[3]:.4f} ms")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
