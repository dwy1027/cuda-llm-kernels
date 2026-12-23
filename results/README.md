# Results

CPU numbers were measured on the host that assembled the repository (`results/env.log`: no `nvidia-smi`, PyTorch 2.16.0+cpu, nvcc 12.0). GPU numbers were measured on an RTX 4090 and committed in `cuda_bench.csv`, `cuda_bench.log`, `cuda_sgemm.png`, `gpt2_verify.json`, and `gpt2_verify.log`.

## Commands

```bash
# environment
nvidia-smi
nvcc --version
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# build and test
make
python3 -m pytest -q tests

# CUDA compile
make cuda-compile
make cuda-selftest
./build/cuda_selftest

# CPU timings
python3 benchmarks/bench_cpu.py --out results/cpu_bench.csv --warmup 8 --iters 31

# GPU timings
CLK_CUDA=1 make
make bench-cuda
make plot

# GPT-2 small
python3 scripts/download_gpt2.py --out data/gpt2
python3 scripts/verify_gpt2.py --weights data/gpt2 --out results/gpt2_verify.json
```

## Files

| file | contents |
| --- | --- |
| `env.log` | CPU-host `nvidia-smi`, nvcc, torch, CPU |
| `pytest.log` | CPU-host pytest: 10 passed, 1 skipped |
| `cuda_compile.log` | nvcc compile of the four `.cu` files |
| `cuda_selftest_build.log` | link of `build/cuda_selftest` |
| `cuda_selftest_run.log` | CPU host: `no CUDA device`, exit 2 |
| `cpu_bench.csv` / `cpu_bench.log` | measured CPU medians |
| `cuda_bench.csv` / `cuda_bench.log` | RTX 4090 GPU medians |
| `cpu_sgemm.png` | CPU SGEMM bar chart |
| `cuda_sgemm.png` | RTX 4090 CUDA SGEMM vs cuBLAS |
| `download_gpt2.log` | Hugging Face download of GPT-2 small |
| `gpt2_verify.json` / `gpt2_verify.log` | RTX 4090 logit comparison vs PyTorch |

## RTX 4090 environment

NVIDIA GeForce RTX 4090 (`sm_89`), WSL2 Ubuntu 24.04, CUDA 13.2 (`V13.2.86`), driver/KMD 610.62, PyTorch 2.16.0+cu132, Python 3.12.3.

## Measured GPT-2 check (RTX 4090)

From `gpt2_verify.json`:

- input ids: 15496, 11, 314, 1101, 257, 3303, 2746, 11
- logits shape: [1, 8, 50257]
- max abs diff: 0.00020599365234375
- mean abs diff: 6.55405965517275e-05
- last-token argmax: 407 (kernel and reference)
- pass: true

## Measured GPU GEMM (n=2048, from `cuda_bench.csv`)

| op | impl | median_ms | gflops |
| --- | --- | ---: | ---: |
| sgemm | naive | 12.929440 | 1328.740 |
| sgemm | vectorized | 0.610656 | 28133.464 |
| sgemm | cublas | 0.312320 | 55007.267 |
| hgemm | wmma | 0.830176 | 20694.249 |
| hgemm | cublas | 0.105120 | 163431.018 |

The full table is `cuda_bench.csv`. The plot is `cuda_sgemm.png`.

## Repeat the GPU run

See the README section **Testing on a Windows PC with an NVIDIA GPU (WSL2)**. Summary:

```bash
# CUDA toolkit 13.2 + PyTorch 2.16.0 from the cu132 index
CLK_CUDA=1 make
python3 -m pytest -q tests
make cuda-selftest && ./build/cuda_selftest
make download-gpt2
make verify-gpt2
make bench-cuda
make plot
```
