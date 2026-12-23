import pytest
import torch

import cuda_llm_kernels as clk


def test_cuda_path_skips_cleanly_without_device():
    if torch.cuda.is_available() and clk.cuda_available():
        pytest.skip("GPU present; covered by test_cuda_kernels_match_cpu")
    x = torch.randn(2, 8)
    # CPU path still works
    y = clk.softmax(x)
    assert y.shape == x.shape
    # Asking for CUDA tensors without a device is not required; document skip.
    assert not torch.cuda.is_available() or not clk.cuda_available()
