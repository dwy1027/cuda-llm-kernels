# Single entry point for build, test, bench, and GPT-2 verification.
PYTHON ?= python3
export CXX ?= g++
export CC ?= gcc
export PYTHONPATH := $(CURDIR)/python:$(PYTHONPATH)
export CUDA_HOME ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda; elif ls /usr/local/cuda-*/bin/nvcc >/dev/null 2>&1; then dirname $$(dirname $$(ls -d /usr/local/cuda-*/bin/nvcc | sort -V | tail -n 1)); elif [ -x /usr/bin/nvcc ]; then echo /usr; fi)
# CPU-only PyTorch cannot load CUDAExtension; keep the default CPU build here.
TORCH_CUDA := $(shell $(PYTHON) -c "import torch; print(int(bool(torch.version.cuda)))" 2>/dev/null)
ifeq ($(TORCH_CUDA),0)
export CLK_CUDA ?= 0
endif

# CUDA_ARCH=auto detects compute capability via nvidia-smi (8.6 -> 86).
# Override with e.g. make cuda-selftest CUDA_ARCH=89
# TORCH_CUDA_ARCH_LIST, if set, takes precedence (same as the PyTorch extension).
CUDA_ARCH ?= auto
export CUDA_ARCH
NVCC_GENCODE := $(shell CUDA_ARCH="$(CUDA_ARCH)" TORCH_CUDA_ARCH_LIST="$(TORCH_CUDA_ARCH_LIST)" $(PYTHON) scripts/nvcc_gencode.py)
CUDA_ARCH_RESOLVED := $(shell CUDA_ARCH="$(CUDA_ARCH)" TORCH_CUDA_ARCH_LIST="$(TORCH_CUDA_ARCH_LIST)" $(PYTHON) scripts/nvcc_gencode.py --arch)

.PHONY: all build test bench bench-cpu bench-cuda plot download-gpt2 verify-gpt2 \
	cuda-compile cuda-selftest clean env

all: build

env:
	@echo "python: $$($(PYTHON) -V)"
	@echo "CUDA_HOME: $(CUDA_HOME)"
	@echo "CUDA_ARCH: $(CUDA_ARCH) (resolved $(CUDA_ARCH_RESOLVED))"
	@echo "nvcc gencode: $(NVCC_GENCODE)"
	@echo "TORCH_CUDA_ARCH_LIST: $${TORCH_CUDA_ARCH_LIST:-}"
	@echo "CLK_CUDA: $${CLK_CUDA:-auto}"
	@command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi || echo "nvidia-smi: not found (no GPU driver)"
	@command -v nvcc >/dev/null 2>&1 && nvcc --version | tail -n 1 || echo "nvcc: not found"
	@$(PYTHON) -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cuda_available', torch.cuda.is_available())"

build:
	$(PYTHON) setup.py build_ext --inplace

# Compile CUDA translation units to object files without requiring a GPU.
cuda-compile:
	@if ! command -v nvcc >/dev/null 2>&1; then echo "nvcc not found"; exit 1; fi
	mkdir -p build/cuda
	nvcc -O3 -std=c++17 -ccbin $(CXX) -Iinclude -c src/cuda/device.cu -o build/cuda/device.o \
		$(NVCC_GENCODE)
	nvcc -O3 -std=c++17 -ccbin $(CXX) -Iinclude -c src/cuda/gemm.cu -o build/cuda/gemm.o \
		$(NVCC_GENCODE)
	nvcc -O3 -std=c++17 -ccbin $(CXX) -Iinclude -c src/cuda/ops.cu -o build/cuda/ops.o \
		$(NVCC_GENCODE)
	nvcc -O3 -std=c++17 -ccbin $(CXX) -Iinclude -c src/cuda/attention.cu -o build/cuda/attention.o \
		$(NVCC_GENCODE)
	@echo "CUDA objects compiled for arch $(CUDA_ARCH_RESOLVED) (runtime still needs a GPU)."

# Host binary for GPU machines. Links CPU reference + CUDA kernels.
cuda-selftest: cuda-compile
	nvcc -O3 -std=c++17 -ccbin $(CXX) -Iinclude src/cuda/selftest.cu src/cpu/gemm.c src/cpu/ops.c src/cpu/half.c \
		build/cuda/device.o build/cuda/gemm.o build/cuda/ops.o build/cuda/attention.o \
		-o build/cuda_selftest $(NVCC_GENCODE)
	@echo "built build/cuda_selftest for arch $(CUDA_ARCH_RESOLVED) (run on a GPU host)"

test: build
	$(PYTHON) -m pytest -q tests

bench-cpu: build
	mkdir -p results
	$(PYTHON) benchmarks/bench_cpu.py --out results/cpu_bench.csv | tee results/cpu_bench.log

bench-cuda: build
	mkdir -p results
	$(PYTHON) benchmarks/bench_cuda.py --out results/cuda_bench.csv | tee results/cuda_bench.log

plot:
	mkdir -p results
	$(PYTHON) benchmarks/plot_results.py --cpu results/cpu_bench.csv --cuda results/cuda_bench.csv --outdir results

bench: bench-cpu bench-cuda plot

download-gpt2:
	$(PYTHON) scripts/download_gpt2.py --out data/gpt2

verify-gpt2: build
	mkdir -p results
	$(PYTHON) scripts/verify_gpt2.py --weights data/gpt2 --out results/gpt2_verify.json | tee results/gpt2_verify.log

clean:
	rm -rf build dist *.egg-info python/cuda_llm_kernels/*.so python/*.so
	find . -name '__pycache__' -type d -exec rm -rf {} +
