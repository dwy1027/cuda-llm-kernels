import os
import shutil
import sys
from pathlib import Path

from setuptools import setup


def _detect_cuda_home() -> str | None:
    candidates = [os.environ.get("CUDA_HOME"), "/usr/local/cuda"]
    local = Path("/usr/local")
    if local.is_dir():
        candidates.extend(sorted((str(p) for p in local.glob("cuda-*")), reverse=True))
    candidates.append("/usr")
    for cand in candidates:
        if not cand:
            continue
        nvcc = Path(cand) / "bin" / "nvcc"
        if nvcc.exists() or (cand == "/usr" and shutil.which("nvcc")):
            return cand
    if shutil.which("nvcc"):
        return "/usr"
    return None


_cuda_home = _detect_cuda_home()
if _cuda_home and not os.environ.get("CUDA_HOME"):
    os.environ["CUDA_HOME"] = _cuda_home

import torch
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CppExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
include_dirs = [str(ROOT / "include")]
sys.path.insert(0, str(ROOT / "scripts"))
from nvcc_gencode import resolve_flags  # noqa: E402

cpu_sources = [
    "bindings/torch_ext.cpp",
    "src/cpu/gemm.c",
    "src/cpu/ops.c",
    "src/cpu/half.c",
]
cuda_sources = [
    "src/cuda/device.cu",
    "src/cuda/gemm.cu",
    "src/cuda/ops.cu",
    "src/cuda/attention.cu",
]


force = os.environ.get("CLK_CUDA", "auto").lower()
cuda_home = CUDA_HOME or _cuda_home
torch_has_cuda = bool(torch.version.cuda) and torch.cuda._is_compiled()
nvcc_ok = shutil.which("nvcc") is not None or (
    cuda_home is not None and (Path(cuda_home) / "bin" / "nvcc").exists()
)
use_cuda = force == "1" or (
    force == "auto" and cuda_home is not None and torch_has_cuda
)
if force == "1" and not torch_has_cuda:
    raise SystemExit(
        "CLK_CUDA=1 requires a CUDA build of PyTorch. "
        "This interpreter has torch.version.cuda="
        f"{torch.version.cuda!r}."
    )
if force == "1" and not nvcc_ok:
    raise SystemExit("CLK_CUDA=1 requires nvcc on PATH or CUDA_HOME/bin/nvcc.")

if use_cuda:
    nvcc_flags = ["-O3", "-std=c++20", "-lineinfo"] + resolve_flags()
    ext = CUDAExtension(
        name="cuda_llm_kernels._C",
        sources=cpu_sources + cuda_sources,
        include_dirs=include_dirs,
        define_macros=[("CLK_WITH_CUDA", "1")],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++20"],
            "nvcc": nvcc_flags,
        },
    )
else:
    ext = CppExtension(
        name="cuda_llm_kernels._C",
        sources=cpu_sources,
        include_dirs=include_dirs,
        extra_compile_args=["-O3", "-std=c++20"],
    )

setup(
    name="cuda_llm_kernels",
    version="0.1.0",
    package_dir={"": "python"},
    packages=["cuda_llm_kernels"],
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension},
)
