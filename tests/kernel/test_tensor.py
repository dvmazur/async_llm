import pytest
import torch

from minisgl.kernel import test_tensor as match_sample_tensors


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="the sample matcher requires cuda:1")
def test_matching_tensor_devices():
    x = torch.empty((12, 2048), dtype=torch.int32, device="cpu")[:, :1024]
    y = torch.empty((12, 1024), dtype=torch.int64, device="cuda:1")
    match_sample_tensors(x, y)
