#!/usr/bin/env python3
"""Compare the kernel GPT-2 forward pass against a PyTorch reference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from cuda_llm_kernels.gpt2 import GPT2, load_hf_state, torch_reference_forward


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="data/gpt2")
    p.add_argument("--prompt-ids", default="15496,11,314,1101,257,3303,2746,11")
    p.add_argument("--out", default="results/gpt2_verify.json")
    args = p.parse_args()

    cfg, weights = load_hf_state(args.weights)
    ids = torch.tensor([[int(x) for x in args.prompt_ids.split(",")]],
                       dtype=torch.long)
    model = GPT2(cfg, weights, use_flash=True)
    with torch.no_grad():
        logits_k = model.forward(ids)
        logits_r = torch_reference_forward(cfg, weights, ids)
    diff = (logits_k - logits_r).abs()
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    pred_k = int(logits_k[0, -1].argmax())
    pred_r = int(logits_r[0, -1].argmax())
    result = {
        "weights": str(args.weights),
        "input_ids": ids[0].tolist(),
        "shape": list(logits_k.shape),
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "argmax_kernel": pred_k,
        "argmax_reference": pred_r,
        "argmax_match": pred_k == pred_r,
        "pass": bool(max_abs < 2e-3 and pred_k == pred_r),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
