"""
Unit Tests for W8A8 Quantization Module
Verifies INT8 weight and activation quantization, clipping protection, and layer replacement.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from src.quantization.w8a8 import W8A8Linear, quantize_model_w8a8


class MockLLM(nn.Module):
    """Lightweight neural network for module replacement testing."""

    def __init__(self, dim: int = 32):
        super().__init__()
        self.embed_tokens = nn.Embedding(50, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.down_proj = nn.Linear(dim * 2, dim)
        self.lm_head = nn.Linear(dim, 50)


def test_w8a8_clipping_and_rounding():
    """Verifies W8A8Linear clipping and rounding behaviors under extreme activation outliers."""
    torch.manual_seed(42)
    linear = nn.Linear(16, 32)
    # Set activation clipping to 5.0 and scale to 5.0 / 127
    qlayer = W8A8Linear.from_linear(linear, act_scale=5.0 / 127.0, act_clip_max=5.0)

    # Simulate input tensor with an extreme outlier spike (e.g., 500.0)
    x = torch.tensor([[[0.5, -2.0, 500.0] + [0.1] * 13]])
    x_q = qlayer.quantize_activation(x)

    # Verify spike at 500.0 is clipped and capped near 5.0
    spike_val = x_q[0, 0, 2].item()
    assert abs(spike_val) <= 5.05, f"Spike clipping failed: {spike_val}"

    # Verify forward pass executes cleanly without NaNs
    out = qlayer(x)
    assert not torch.isnan(out).any()
    assert out.shape == (1, 1, 32)


def test_w8a8_selective_replacement():
    """Verifies that W8A8 replacement preserves sensitive Embedding and lm_head layers."""
    model = MockLLM(dim=32)
    quantize_model_w8a8(model)

    assert isinstance(model.q_proj, W8A8Linear)
    assert isinstance(model.down_proj, W8A8Linear)
    assert isinstance(model.embed_tokens, nn.Embedding)
    assert isinstance(model.lm_head, nn.Linear)


def test_w8a8_unclipped_and_weight_cache_equivalence():
    """Verifies unclipped calibration lookup and bit-identical cached vs uncached weight forward."""
    from src.quantization.utils import find_calib_scale_and_clip

    calib = {
        "q_proj": {
            "abs_max": 127.0,
            "clip_max_9999": 12.7,
            "scales": {"int8_sym_scale": 0.1},
        }
    }
    scale_u, clip_u = find_calib_scale_and_clip(calib, "model.layers.0.self_attn.q_proj", unclipped=True)
    assert abs(scale_u - 1.0) < 1e-6 and clip_u is None

    scale_c, clip_c = find_calib_scale_and_clip(calib, "model.layers.0.self_attn.q_proj", unclipped=False)
    assert abs(scale_c - 0.1) < 1e-6 and abs(clip_c - 12.7) < 1e-6

    torch.manual_seed(0)
    linear = nn.Linear(16, 32)
    q_cached = W8A8Linear.from_linear(linear, act_scale=0.5, act_clip_max=None, cache_dequant_weight=True)
    q_uncached = W8A8Linear.from_linear(linear, act_scale=0.5, act_clip_max=None, cache_dequant_weight=False)
    x = torch.randn(2, 4, 16)
    assert torch.equal(q_cached(x), q_uncached(x))


def test_exact_loop_stopping_criteria():
    """Verifies ExactLoopStoppingCriteria stops only on consecutive periodic token cycles."""
    from src.models.inference import ExactLoopStoppingCriteria

    criteria = ExactLoopStoppingCriteria(prompt_len=10, cycle_len=4, min_repeats=3)
    cycle = torch.tensor([[101, 102, 103, 104]])
    prompt = torch.zeros((1, 10), dtype=torch.long)

    non_loop = torch.cat([prompt, cycle, cycle, torch.tensor([[101, 102, 103, 999]])], dim=1)
    assert criteria(non_loop, None) is False

    loop = torch.cat([prompt, cycle, cycle, cycle], dim=1)
    assert criteria(loop, None) is True

    short = torch.cat([prompt, cycle, cycle], dim=1)
    assert criteria(short, None) is False

    batch = torch.cat([loop, non_loop], dim=0)
    batch_res = criteria(batch, None)
    assert torch.equal(batch_res, torch.tensor([True, False]))

    import pytest
    with pytest.raises(ValueError):
        ExactLoopStoppingCriteria(prompt_len=10, cycle_len=4, min_repeats=1)


def test_w8a8_fp16_floor_and_state_dict_compat():
    """Verifies float16 tiny act_scale produces no NaNs and state_dict loads cleanly across cache modes."""
    from src.quantization.utils import find_calib_scale_and_clip, load_calib_layers
    import pytest

    with pytest.raises(FileNotFoundError):
        load_calib_layers("/nonexistent/calib_file.pt")

    calib = {"model.layers.0.self_attn.q_proj": {"min_val": -25.4, "max_val": 10.0, "scales": {"int8_sym_scale": 0.1}}}
    scale_u, clip_u = find_calib_scale_and_clip(calib, "model.layers.0.self_attn.q_proj", unclipped=True)
    assert abs(scale_u - 25.4 / 127.0) < 1e-6 and clip_u is None

    linear = nn.Linear(16, 32).half()
    q_tiny = W8A8Linear.from_linear(linear, act_scale=1e-12, act_clip_max=None, cache_dequant_weight=True)
    x_fp16 = torch.zeros((1, 4, 16), dtype=torch.float16)
    out = q_tiny(x_fp16)
    assert not torch.isnan(out).any()

    q_uncached = W8A8Linear.from_linear(linear, act_scale=0.5, act_clip_max=None, cache_dequant_weight=False)
    q_cached = W8A8Linear.from_linear(linear, act_scale=0.5, act_clip_max=None, cache_dequant_weight=True)
    q_cached.load_state_dict(q_uncached.state_dict())
    assert q_cached.weight_dequant_cache is None
    assert torch.equal(q_cached(x_fp16), q_uncached(x_fp16))


def test_apply_quantization_no_weight_cache():
    """Verifies downstream apply_quantization respects cache_dequant_weight=False."""
    import json
    import tempfile
    from src.eval.downstream import apply_quantization

    model = MockLLM(dim=32)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"layers": {}}, f)
        calib_path = f.name
    try:
        apply_quantization(model, "w8a8", calib_file=calib_path, cache_dequant_weight=False)
        assert model.q_proj.weight_dequant_cache is None
    finally:
        os.remove(calib_path)


if __name__ == "__main__":
    test_w8a8_clipping_and_rounding()
    test_w8a8_selective_replacement()
    test_w8a8_unclipped_and_weight_cache_equivalence()
    test_exact_loop_stopping_criteria()
    test_w8a8_fp16_floor_and_state_dict_compat()
    print("🎉 All W8A8 unit tests passed successfully!")
