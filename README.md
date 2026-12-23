# cuda-llm-kernels

Hand-written CUDA kernels for a GPT-2-small-style inference forward pass, with a CPU reference path so correctness tests run on machines without a GPU.

The kernels cover the operators that dominate a decoder-only transformer: GEMM (SGEMM and HGEMM, with progressive CUDA optimizations), softmax, LayerNorm / RMSNorm, GELU / SiLU, rotary embeddings, and tiled attention in the style of FlashAttention. Those pieces are wired into a tiny GPT-2 forward that loads the public GPT-2 small weights and is checked against a PyTorch reference.

## Motivation

Library GEMM and fused attention hide a lot of the hardware story. This repository rebuilds that story in the open: start from a naive kernel, fix memory access, add shared-memory tiles, keep more work in registers, vectorize loads, and (for HGEMM) issue Tensor Core WMMA fragments. The same operators then run a real model so numerical error is visible at the logits, not only on isolated unit tests.

## Architecture

```
                    +---------------------------+
                    |  Python API               |
                    |  cuda_llm_kernels         |
                    +-------------+-------------+
                                  |
                    +-------------v-------------+
                    |  PyTorch C++ extension    |
                    |  bindings/torch_ext.cpp   |
                    +------+-------------+------+
                           |             |
              CPU tensors  |             |  CUDA tensors
                           v             v
              +----------------+   +------------------+
              | src/cpu/*.c    |   | src/cuda/*.cu    |
              | reference ops  |   | device kernels   |
              +----------------+   +--------+---------+
                                            |
                         SGEMM: naive -> coalesced -> smem
                                -> register blocking -> float4
                         HGEMM: naive -> smem -> WMMA
                         softmax / LayerNorm / RMSNorm
                         GELU / SiLU / RoPE
                         attention + FlashAttention tiling
                                            |
                    +-----------------------v--------+
                    | GPT-2 small forward (gpt2.py)  |
                    | embeddings, 12 blocks, logits  |
                    +--------------------------------+
```

GPT-2 uses learned absolute positions, so the model path does not apply RoPE. RoPE is implemented and tested as a standalone kernel for decoder stacks that need it.

Host dispatch:

- CPU tensors call the C reference kernels.
- CUDA tensors call the matching device kernels when the extension was built with `nvcc` and a device is present.
- Tests that need a GPU skip when `torch.cuda.is_available()` is false.

## Repository layout

```
include/clk/          C headers for CPU and CUDA entry points
src/cpu/              CPU reference kernels (also used as the no-GPU path)
src/cuda/             CUDA kernels
bindings/torch_ext.cpp
python/cuda_llm_kernels/
tests/                pytest suite; CUDA cases skip without a device
benchmarks/           CPU and CUDA timing scripts, CSV + plots
scripts/              GPT-2 weight download and logit check
results/              measured logs, CSVs, and plots from this environment
```

Model weights are not stored in git. `scripts/download_gpt2.py` fetches them from Hugging Face.

## Build, test, run

Requirements: Python 3.10+, a C++17 compiler, PyTorch, NumPy. CUDA toolkit is optional; without `nvcc` the extension builds CPU-only. A GPU is required only to *run* the CUDA kernels.

```bash
python3 -m pip install -r requirements.txt
# CPU-only PyTorch is enough for the reference tests:
# python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu

make            # build the extension in-place
make test       # pytest; CUDA tests skip if no GPU
make bench      # CPU timings, CUDA bench (or "not measured"), plots
make cuda-compile   # nvcc compile of the .cu files, no GPU needed
```

GPT-2 small check (downloads ~500 MB of weights into `data/gpt2`, which is gitignored):

```bash
make download-gpt2
make verify-gpt2
```

On a GPU machine, install a CUDA build of PyTorch, then:

```bash
make
python -m pytest -q tests
python benchmarks/bench_cuda.py --out results/cuda_bench.csv
python benchmarks/plot_results.py
```

`CLK_CUDA=0` forces a CPU-only extension even if `nvcc` is on `PATH`. `CLK_CUDA=1` forces a CUDA build (requires a CUDA build of PyTorch and `nvcc`).

CUDA device code is selected as follows:

- `TORCH_CUDA_ARCH_LIST` if set (PyTorch style, for example `8.6` or `8.9+PTX`)
- otherwise `CUDA_ARCH` (`make cuda-selftest CUDA_ARCH=89`)
- otherwise `nvidia-smi --query-gpu=compute_cap` (`8.6` becomes `sm_86`)
- otherwise `sm_70` SASS plus `compute_70` PTX, so a newer driver can JIT the kernels

Each selected arch also embeds PTX. `make env` prints the resolved flags.

## Testing on a Windows PC with an NVIDIA GPU (WSL2)

Use the Windows NVIDIA driver only. Do not install a Linux GPU driver, `cuda-drivers`, or `nvidia-open` inside WSL.

1. On Windows, install the current GeForce / RTX driver from https://www.nvidia.com/drivers/ and confirm the GPU appears in `nvidia-smi` (PowerShell).
2. Install WSL2 Ubuntu (`wsl.exe --install`, then `wsl.exe --update`). Open the Ubuntu shell.
3. Install the CUDA toolkit from NVIDIA's `wsl-ubuntu` repository. CUDA 13.2 matches the PyTorch `cu132` wheel recommended below. RTX 50-series (`sm_120`) needs CUDA 12.8 or newer; 13.2 covers RTX 30/40/50.

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-13-2 python3-dev python3-pip g++
export PATH=/usr/local/cuda-13.2/bin:/usr/lib/wsl/lib:$PATH
export CUDA_HOME=/usr/local/cuda-13.2
nvcc --version
nvidia-smi
```

4. Install a CUDA build of PyTorch (not the `+cpu` wheel) and the Python dependencies:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu132
python3 -m pip install numpy matplotlib pytest safetensors
python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The version string should end in `+cu132`, `torch.version.cuda` should be `13.2`, and `cuda_available` should be `True`.

5. Build and run from the repository root:

```bash
make env
CLK_CUDA=1 make
python3 -m pytest -q tests
make cuda-selftest
./build/cuda_selftest
make download-gpt2
make verify-gpt2
make bench-cuda
make plot
```

`make bench-cuda` writes `results/cuda_bench.csv` and `results/cuda_bench.log`. `make plot` writes `results/cuda_sgemm.png` (and `results/cpu_sgemm.png` if the CPU CSV is present). Optional: `make bench-cpu` refreshes the CPU CSV.

To target a specific GPU arch: `make cuda-selftest CUDA_ARCH=89` (RTX 40) or `CUDA_ARCH=86` / `CUDA_ARCH=120`.

6. Commit the measured files from WSL after the GPU run (do not commit `data/gpt2` weights):

```bash
git add results/cuda_bench.csv results/cuda_bench.log results/cuda_sgemm.png \
        results/gpt2_verify.json results/gpt2_verify.log results/pytest.log
git status
git commit -m "Record GPU benchmark and GPT-2 verification results"
git push
```


## Results

Every number in this section was produced by running the commands below on the machine that assembled the repository. Raw logs, CSVs, and plots are under `results/`. GPU kernel throughput was **not measured**: `nvidia-smi` is not installed and there is no CUDA device.

Environment (see `results/env.log`):

- `nvidia-smi`: command not found
- `nvcc`: CUDA compilation tools, release 12.0, V12.0.140
- PyTorch 2.16.0+cpu, `torch.cuda.is_available() == False`
- CPU: Intel Xeon, 4 cores

Correctness:

```bash
python3 -m pytest -q tests
```

Result (`results/pytest.log`): `10 passed, 1 skipped`. The skipped case is `test_cuda_kernels_match_cpu` (no CUDA device).

GPT-2 small logits, kernel path vs PyTorch reference, prompt token ids `[15496, 11, 314, 1101, 257, 3303, 2746, 11]`:

```bash
python3 scripts/download_gpt2.py --out data/gpt2
python3 scripts/verify_gpt2.py --weights data/gpt2 --out results/gpt2_verify.json
```

From `results/gpt2_verify.json`: `max_abs_diff = 0.000152587890625`, `mean_abs_diff = 6.0513961216202006e-05`, last-token argmax `407` on both paths, `pass: true`.

CPU timings, median of 31 samples after 8 warmup runs, one thread (`results/cpu_bench.csv`, command `python3 benchmarks/bench_cpu.py --out results/cpu_bench.csv --warmup 8 --iters 31`):

| op | size | clk_cpu (ms) | numpy (ms) | pytorch (ms) |
| --- | ---: | ---: | ---: | ---: |
| SGEMM | 64 | 0.0330 | 0.0047 | 0.0050 |
| SGEMM | 128 | 0.2570 | 0.0310 | 0.0245 |
| SGEMM | 256 | 2.5576 | 0.0839 | 0.1965 |
| softmax | 768 | 0.3912 | — | 0.0608 |
| LayerNorm | 768 | 0.1845 | — | 0.0327 |
| GELU | 768 | 2.3705 | — | 0.1943 |
| FlashAttention (CPU tiled) | seq 64 | 2.6882 | — | — |
| attention naive (CPU) | seq 64 | 2.7006 | — | — |

Softmax / LayerNorm / GELU inputs are `[128, 768]`. Attention inputs are `[1, 12, 64, 64]`. The CPU SGEMM path is a scalar reference, so it is slower than NumPy/PyTorch; the table records that measurement.

CUDA compile (no device required):

```bash
make cuda-compile
make cuda-selftest
./build/cuda_selftest
```

`nvcc` produced the four kernel objects and linked `build/cuda_selftest`. Running the binary here printed `no CUDA device` and exited 2 (`results/cuda_selftest_run.log`).

GPU benchmarks (`results/cuda_bench.csv`): every `median_ms` and `gflops` field is `not measured`. On a GPU host, follow **Testing on a Windows PC with an NVIDIA GPU (WSL2)** or the same `CLK_CUDA=1 make` / `make bench-cuda` / `make plot` sequence on native Linux.


## Limitations

- CUDA kernels are written for correctness and for the usual optimization steps; they are not autotuned and will not match cuBLAS or a production FlashAttention implementation.
- FlashAttention tiling assumes head dimension `<= 64` (GPT-2 small uses 64). Larger heads fall back to the naive attention kernel on GPU.
- WMMA HGEMM requires `M`, `N`, and `K` multiples of 16 and a GPU with compute capability `>= 7.0`. Other shapes use the shared-memory HGEMM kernel.
- The GPT-2 path is a forward pass only: no KV cache, no sampling loop, no mixed-precision runtime.
- Online softmax on GPU currently uses a serial scan in one thread per row for the running statistics, then a parallel write of the normalized values. The safe softmax kernel is the fully reduced version.
- This environment has no NVIDIA GPU, so CUDA numerical checks and all GPU timings remain for the owner to run.

## Tech Stack

- CUDA C++ kernels (`nvcc`), C reference kernels
- PyTorch C++ / CUDA extension (`torch.utils.cpp_extension`)
- Python 3, NumPy, pytest, Matplotlib
- Hugging Face GPT-2 small weights (`safetensors`)
- GNU Make, GitHub Actions (CPU tests on `ubuntu-latest`)

## References

- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. "Attention Is All You Need." NeurIPS 2017. https://arxiv.org/abs/1706.03762
- Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. "Language Models are Unsupervised Multitask Learners." OpenAI, 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness." NeurIPS 2022. https://arxiv.org/abs/2205.14135
- Tri Dao. "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." 2023. https://arxiv.org/abs/2307.08691
- Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision." 2024. https://arxiv.org/abs/2407.08608
- Maxim Milakov, Natalia Gimelshein. "Online normalizer calculation for softmax." 2018. https://arxiv.org/abs/1805.02867
- Dan Hendrycks, Kevin Gimpel. "Gaussian Error Linear Units (GELUs)." 2016. https://arxiv.org/abs/1606.08415
- Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. "RoFormer: Enhanced Transformer with Rotary Position Embedding." 2021. https://arxiv.org/abs/2104.09864
- Biao Zhang, Rico Sennrich. "Root Mean Square Layer Normalization." NeurIPS 2019. https://arxiv.org/abs/1910.07467
- Simon Boehm. "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog." https://siboehm.com/articles/22/CUDA-MMM
- NVIDIA. "CUDA C++ Programming Guide." https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- NVIDIA. "CUDA C++ Best Practices Guide." https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- NVIDIA. "Warp Matrix Functions (WMMA)." CUDA C++ Programming Guide, warp matrix functions chapter. https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma
- NVIDIA CUTLASS. https://github.com/NVIDIA/cutlass
- Andrej Karpathy. llm.c: LLM training in simple C/CUDA. https://github.com/karpathy/llm.c
- Hugging Face GPT-2 model card and weights. https://huggingface.co/gpt2
- PyTorch C++ extensions. https://pytorch.org/tutorials/advanced/cpp_extension.html

## License

MIT. See `LICENSE`. Copyright (c) 2026 Wenyu Dong.
