#!/usr/bin/env python3
"""Plot benchmark CSVs. Skips series marked 'not measured'."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot_cpu(rows, out: Path) -> None:
    sgemm = [r for r in rows if r["op"] == "sgemm"]
    if not sgemm:
        return
    sizes = sorted({int(r["size"]) for r in sgemm})
    impls = ["clk_cpu", "numpy", "pytorch"]
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.25
    xs = list(range(len(sizes)))
    for i, impl in enumerate(impls):
        ys = []
        for n in sizes:
            match = [r for r in sgemm if int(r["size"]) == n and r["impl"] == impl]
            ys.append(float(match[0]["median_ms"]) if match else 0.0)
        ax.bar([x + (i - 1) * width for x in xs], ys, width=width, label=impl)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_xlabel("matrix size N (N x N)")
    ax.set_ylabel("median time (ms)")
    ax.set_title("CPU SGEMM")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def plot_cuda(rows, out: Path) -> None:
    measured = [r for r in rows if r.get("status") == "measured"]
    fig, ax = plt.subplots(figsize=(7, 4))
    if not measured:
        ax.text(0.5, 0.5, "GPU results: not measured\n(no CUDA device in this run)",
                ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"wrote {out} (not measured)")
        return
    sgemm = [r for r in measured if r["op"] == "sgemm"]
    sizes = sorted({int(r["size"]) for r in sgemm})
    impls = []
    for r in sgemm:
        if r["impl"] not in impls:
            impls.append(r["impl"])
    for impl in impls:
        ys = []
        for n in sizes:
            match = [r for r in sgemm if int(r["size"]) == n and r["impl"] == impl]
            ys.append(float(match[0]["gflops"]) if match else 0.0)
        ax.plot(sizes, ys, marker="o", label=impl)
    ax.set_xlabel("matrix size N")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("CUDA SGEMM vs cuBLAS")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", default="results/cpu_bench.csv")
    p.add_argument("--cuda", default="results/cuda_bench.csv")
    p.add_argument("--outdir", default="results")
    args = p.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cpu_path = Path(args.cpu)
    cuda_path = Path(args.cuda)
    if cpu_path.exists():
        plot_cpu(load(cpu_path), outdir / "cpu_sgemm.png")
    if cuda_path.exists():
        plot_cuda(load(cuda_path), outdir / "cuda_sgemm.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
