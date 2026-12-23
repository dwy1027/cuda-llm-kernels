#!/usr/bin/env python3
"""GPU benchmarks: each SGEMM/HGEMM variant vs cuBLAS, plus fused ops vs PyTorch.

If no CUDA device is present, writes a CSV whose numeric fields are the
literal string 'not measured' and prints the command to run on a GPU host.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import cuda_llm_kernels as clk

SGEMM_NAMES = {
    0: "naive",
    1: "coalesced",
    2: "smem",
    3: "regblock",
    4: "vectorized",
}
HGEMM_NAMES = {0: "naive", 1: "smem", 2: "wmma"}


def cuda_median_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def write_not_measured(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["op", "size", "impl", "median_ms", "gflops", "status"]
    rows = []
    for n in (256, 512, 1024, 2048):
        for name in SGEMM_NAMES.values():
            rows.append(["sgemm", n, name, "not measured", "not measured",
                         "not measured"])
        rows.append(["sgemm", n, "cublas", "not measured", "not measured",
                     "not measured"])
        for name in HGEMM_NAMES.values():
            rows.append(["hgemm", n, name, "not measured", "not measured",
                         "not measured"])
        rows.append(["hgemm", n, "cublas", "not measured", "not measured",
                     "not measured"])
    for op in ("softmax", "layernorm", "rmsnorm", "gelu", "silu",
               "flash_attention", "attention"):
        rows.append([op, 1024, "clk_cuda", "not measured", "not measured",
                     "not measured"])
        rows.append([op, 1024, "pytorch", "not measured", "not measured",
                     "not measured"])
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("CUDA device not available. GPU numbers: not measured.")
    print("On a machine with an NVIDIA GPU, CUDA toolkit, and a CUDA build of")
    print("PyTorch, run:")
    print("  make")
    print("  python benchmarks/bench_cuda.py --out results/cuda_bench.csv")
    print("  python benchmarks/plot_results.py")
    print(f"wrote {path}")


def gflops_gemm(n: int, ms: float) -> float:
    return (2.0 * n * n * n) / (ms * 1e6)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/cuda_bench.csv")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()
    out = Path(args.out)

    if not (torch.cuda.is_available() and clk.cuda_available()):
        write_not_measured(out)
        return 0

    rows = []
    for n in (256, 512, 1024, 2048):
        A = torch.randn(n, n, device="cuda")
        B = torch.randn(n, n, device="cuda")
        C = torch.zeros(n, n, device="cuda")
        for v, name in SGEMM_NAMES.items():
            ms = cuda_median_ms(lambda v=v: clk.sgemm(A, B, C, variant=v),
                                args.warmup, args.iters)
            rows.append(["sgemm", n, name, f"{ms:.6f}", f"{gflops_gemm(n, ms):.3f}",
                         "measured"])
            print(f"sgemm n={n} {name:12s} {ms:.4f} ms")
        ms = cuda_median_ms(lambda: torch.mm(A, B), args.warmup, args.iters)
        rows.append(["sgemm", n, "cublas", f"{ms:.6f}", f"{gflops_gemm(n, ms):.3f}",
                     "measured"])
        print(f"sgemm n={n} {'cublas':12s} {ms:.4f} ms")

        Ah, Bh = A.half(), B.half()
        Ch = torch.zeros(n, n, device="cuda", dtype=torch.float16)
        for v, name in HGEMM_NAMES.items():
            ms = cuda_median_ms(lambda v=v: clk.hgemm(Ah, Bh, Ch, variant=v),
                                args.warmup, args.iters)
            rows.append(["hgemm", n, name, f"{ms:.6f}", f"{gflops_gemm(n, ms):.3f}",
                         "measured"])
            print(f"hgemm n={n} {name:12s} {ms:.4f} ms")
        ms = cuda_median_ms(lambda: torch.mm(Ah, Bh), args.warmup, args.iters)
        rows.append(["hgemm", n, "cublas", f"{ms:.6f}", f"{gflops_gemm(n, ms):.3f}",
                     "measured"])

    n = 1024
    x = torch.randn(n, n, device="cuda")
    g = torch.ones(n, device="cuda")
    b = torch.zeros(n, device="cuda")
    pairs = [
        ("softmax", lambda: clk.softmax(x), lambda: torch.softmax(x, dim=-1)),
        ("layernorm", lambda: clk.layernorm(x, g, b),
         lambda: torch.nn.functional.layer_norm(x, (n,), g, b)),
        ("rmsnorm", lambda: clk.rmsnorm(x, g),
         lambda: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * g),
        ("gelu", lambda: clk.gelu(x),
         lambda: torch.nn.functional.gelu(x, approximate="tanh")),
        ("silu", lambda: clk.silu(x), lambda: torch.nn.functional.silu(x)),
    ]
    for op, fk, fp in pairs:
        ms_k = cuda_median_ms(fk, args.warmup, args.iters)
        ms_p = cuda_median_ms(fp, args.warmup, args.iters)
        rows.append([op, n, "clk_cuda", f"{ms_k:.6f}", "", "measured"])
        rows.append([op, n, "pytorch", f"{ms_p:.6f}", "", "measured"])
        print(f"{op} clk={ms_k:.4f} ms pytorch={ms_p:.4f} ms")

    Q = torch.randn(1, 16, 256, 64, device="cuda")
    K = torch.randn(1, 16, 256, 64, device="cuda")
    V = torch.randn(1, 16, 256, 64, device="cuda")
    ms_f = cuda_median_ms(lambda: clk.flash_attention(Q, K, V, True),
                          args.warmup, args.iters)
    ms_a = cuda_median_ms(lambda: clk.attention(Q, K, V, True),
                          args.warmup, args.iters)
    rows.append(["flash_attention", 256, "clk_cuda", f"{ms_f:.6f}", "", "measured"])
    rows.append(["attention", 256, "clk_cuda", f"{ms_a:.6f}", "", "measured"])

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["op", "size", "impl", "median_ms", "gflops", "status"])
        w.writerows(rows)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
