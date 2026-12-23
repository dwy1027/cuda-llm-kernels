#!/usr/bin/env python3
"""Print nvcc -gencode flags for the local GPU.

Resolution order:
  1. TORCH_CUDA_ARCH_LIST (PyTorch style: "8.6", "8.9+PTX", "8.6;8.9")
  2. CUDA_ARCH (86, 8.6, 89, 120, or "auto")
  3. nvidia-smi compute_cap of GPU 0
  4. Fallback: sm_70 SASS plus compute_70 PTX so newer drivers can JIT
"""

from __future__ import annotations

import os
import subprocess
import sys


def normalize_arch(value: str) -> str:
    text = value.strip().lower().replace("+ptx", "")
    text = text.replace("sm_", "").replace("compute_", "")
    text = text.replace(".", "")
    if not text.isdigit():
        raise SystemExit(f"invalid CUDA arch: {value!r}")
    return text


def detect_compute_cap() -> str | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    line = out.strip().splitlines()
    if not line:
        return None
    cap = line[0].strip()
    if not cap or cap.lower() in {"n/a", "[n/a]"}:
        return None
    try:
        return normalize_arch(cap)
    except SystemExit:
        return None


def flags_for_arch(arch: str, ptx: bool = True) -> list[str]:
    flags = [f"-gencode=arch=compute_{arch},code=sm_{arch}"]
    if ptx:
        flags.append(f"-gencode=arch=compute_{arch},code=compute_{arch}")
    return flags


def resolve_flags() -> list[str]:
    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if arch_list:
        flags: list[str] = []
        parts = [p.strip() for p in arch_list.replace(",", ";").split(";") if p.strip()]
        for i, part in enumerate(parts):
            want_ptx = part.upper().endswith("+PTX") or i == len(parts) - 1
            flags.extend(flags_for_arch(normalize_arch(part), ptx=want_ptx))
        return flags

    requested = os.environ.get("CUDA_ARCH", "auto").strip()
    if requested and requested.lower() != "auto":
        return flags_for_arch(normalize_arch(requested), ptx=True)

    detected = detect_compute_cap()
    if detected:
        return flags_for_arch(detected, ptx=True)
    return flags_for_arch("70", ptx=True)


def main() -> int:
    flags = resolve_flags()
    if "--arch" in sys.argv:
        # First sm_XX in the flag list, without the sm_ prefix.
        for flag in flags:
            if ",code=sm_" in flag:
                print(flag.split(",code=sm_")[1])
                return 0
        print("70")
        return 0
    print(" ".join(flags))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
