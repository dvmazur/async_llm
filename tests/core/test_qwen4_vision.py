"""CPU checks for packed Qwen4 vision without a full model checkpoint."""

from dataclasses import asdict

import pytest
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionConfig, Qwen3_5VisionModel

from minisgl.models.config import VisionConfig
from minisgl.models.qwen4_vision import Qwen4VisionModel, get_vision_interpolation_indices_and_weights
from minisgl.utils import torch_dtype


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_packed_vision_matches_eager(dtype):
    # Transformers 5.14 has the same eager ViT in Qwen3.5. These grids have
    # exactly representable interpolation coordinates in both HF implementations.
    config = VisionConfig(
        depth=2,
        hidden_size=144,
        num_heads=2,
        intermediate_size=96,
        in_channels=3,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=32,
        num_position_embeddings=16,
        hidden_act="gelu_pytorch_tanh",
    )
    hf_config = Qwen3_5VisionConfig(**asdict(config), attn_implementation="eager")
    with torch.random.fork_rng(devices=[]), torch_dtype(dtype):
        torch.random.default_generator.manual_seed(0)
        reference = Qwen3_5VisionModel(hf_config).eval()
        with torch.device("meta"):
            tower = Qwen4VisionModel(config)
    prefix = "model.visual"
    weights = reference.state_dict(prefix=prefix + ".")
    assert tower.state_dict(prefix=prefix).keys() == weights.keys()
    tower.load_state_dict(weights.copy(), prefix=prefix)
    loaded = tower.state_dict()
    for name, weight in reference.state_dict().items():
        assert loaded[name].data_ptr() == weight.data_ptr()

    grid = torch.tensor([[1, 2, 4], [2, 4, 4]])
    pixels = torch.randn(40, 24, generator=torch.Generator().manual_seed(1))
    expected = reference(pixels, grid_thw=grid).pooler_output
    actual = tower.forward(pixels, grid)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(tower.module.rotary_pos_emb.inv_freq, reference.rotary_pos_emb.inv_freq, rtol=0, atol=0)


@pytest.mark.parametrize("merge, grids", [
    (1, [(1, 1, 5), (1, 4, 1)]),
    (2, [(1, 4, 6), (2, 8, 14)]),
    (3, [(2, 9, 15)]),
])
def test_bilinear_positions_follow_patch_merge_order(merge, grids):
    side = 3
    indices, weights = get_vision_interpolation_indices_and_weights(torch.tensor(grids), side, merge)
    table = torch.arange(side**2, dtype=torch.float32).view(side**2, 1)
    actual = (table[indices] * weights[:, :, None]).sum(1)
    expected = []
    for frames, height, width in grids:
        image = torch.nn.functional.interpolate(
            table.view(1, 1, side, side), size=(height, width), mode="bilinear", align_corners=True
        )
        patches = image.view(height // merge, merge, width // merge, merge).transpose(1, 2)
        expected.append(patches.reshape(-1, 1).repeat(frames, 1))
    torch.testing.assert_close(actual, torch.cat(expected))


def test_bilinear_weights_match_hf_rounding():
    indices, weights = get_vision_interpolation_indices_and_weights(torch.tensor([[1, 4, 6]]), 3, 2)
    # Patch 12 is at (2, 0). HF rounds 4/3 to FP32 before subtracting 1, unlike torch.linspace.
    frac = torch.tensor(4 / 3, dtype=torch.float32) - 1
    expected = torch.tensor([1 - frac, 0, frac, 0], dtype=torch.float32)
    assert indices[12].tolist() == [3, 4, 6, 7]
    torch.testing.assert_close(weights[12], expected, rtol=0, atol=0)
