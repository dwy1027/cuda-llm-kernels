# Results from this environment

GPU numbers were not measured. `nvidia-smi` is not available and PyTorch reports `cuda_available == False`. CUDA sources were compiled with nvcc 12.0; they were not executed on a device.

## Commands

```bash
# environment
nvidia-smi
nvcc --version
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# build and test
make
python3 -m pytest -q tests

# CUDA compile only
make cuda-compile
make cuda-selftest
./build/cuda_selftest

# CPU timings
python3 benchmarks/bench_cpu.py --out results/cpu_bench.csv --warmup 8 --iters 31

# GPU timings (writes "not measured" when no device is present)
python3 benchmarks/bench_cuda.py --out results/cuda_bench.csv
python3 benchmarks/plot_results.py

# GPT-2 small
python3 scripts/download_gpt2.py --out data/gpt2
python3 scripts/verify_gpt2.py --weights data/gpt2 --out results/gpt2_verify.json
```

## Files

| file | contents |
| --- | --- |
| `env.log` | `nvidia-smi`, nvcc, torch, CPU |
| `pytest.log` | 10 passed, 1 skipped |
| `cuda_compile.log` | nvcc compile of the four `.cu` files |
| `cuda_selftest_build.log` | link of `build/cuda_selftest` |
| `cuda_selftest_run.log` | `no CUDA device`, exit 2 |
| `cpu_bench.csv` / `cpu_bench.log` | measured CPU medians |
| `cuda_bench.csv` / `cuda_bench.log` | GPU fields = `not measured` |
| `cpu_sgemm.png` | CPU SGEMM bar chart |
| `cuda_sgemm.png` | placeholder stating GPU results were not measured |
| `download_gpt2.log` | Hugging Face download of GPT-2 small |
| `gpt2_verify.json` / `gpt2_verify.log` | logit comparison vs PyTorch |

## Measured GPT-2 check

- input ids: 15496, 11, 314, 1101, 257, 3303, 2746, 11
- logits shape: [1, 8, 50257]
- max abs diff: 0.000152587890625
- mean abs diff: 6.0513961216202006e-05
- last-token argmax: 407 (kernel and reference)
- pass: true

## What the owner should run on a GPU machine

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

Then commit `results/cuda_bench.csv`, `results/cuda_bench.log`, `results/cuda_sgemm.png`, and the GPT-2 / pytest logs. GPU numbers in this directory are still `not measured` until that run.
