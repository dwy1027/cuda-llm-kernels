#!/usr/bin/env python3
"""Download GPT-2 small weights from Hugging Face (not committed to git)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/gpt2/resolve/main"
FILES = [
    "config.json",
    "model.safetensors",
]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"GET {url}")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)
    print(f"wrote {dest} ({dest.stat().st_size} bytes)")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/gpt2", help="output directory")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = out / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"already present: {dest}")
            continue
        download(f"{BASE}/{name}", dest)
    cfg = json.loads((out / "config.json").read_text())
    print("config:", {k: cfg[k] for k in ("n_layer", "n_head", "n_embd",
                                          "n_positions", "vocab_size")
                      if k in cfg})
    weights = out / "model.safetensors"
    print("sha256(model.safetensors) =", sha256(weights))
    return 0


if __name__ == "__main__":
    sys.exit(main())
