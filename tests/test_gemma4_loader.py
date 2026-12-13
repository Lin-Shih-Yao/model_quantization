"""
Unit Tests for Gemma 4 Pure-Text Extraction, bfloat16 Guard, and Sliding-Window BOS Preservation
"""

import functools
import math
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import torch
import torch.nn as nn
from types import SimpleNamespace
from unittest.mock import patch

from transformers.models.gemma4 import (
    Gemma4Config,
    Gemma4TextConfig,
    Gemma4ForConditionalGeneration,
    Gemma4ForCausalLM,
)
from src.models.loader import _unwrap_gemma4_text_model, load_causal_model
from src.eval.ppl import evaluate_ppl


def _tiny_text_cfg() -> Gemma4TextConfig:
    return Gemma4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        hidden_size_per_layer_input=16,
    )


def test_unwrap_gemma4_text_model_preserves_logits_and_metadata():
    """Verifies pure-text extraction preserves logits, weight tying, zero meta tensors, and generate()."""
    cond = Gemma4ForConditionalGeneration(Gemma4Config(text_config=_tiny_text_cfg())).to(torch.bfloat16).eval()
    cond.generation_config = None
    causal = _unwrap_gemma4_text_model(cond)

    assert isinstance(causal, Gemma4ForCausalLM)
    assert causal.lm_head.weight is causal.model.embed_tokens.weight
    assert not any(p.device.type == "meta" for p in causal.parameters())
    assert not any(b.device.type == "meta" for b in causal.buffers())

    ids = torch.tensor([[2, 10, 20, 30, 40]])
    with torch.no_grad():
        out_cond = cond(input_ids=ids, labels=ids)
        out_causal = causal(input_ids=ids, labels=ids)

    assert torch.allclose(out_cond.logits, out_causal.logits)
    assert torch.allclose(out_cond.loss, out_causal.loss)
    gen = causal.generate(ids, max_new_tokens=2, do_sample=False)
    assert gen.shape[1] >= ids.shape[1]


def test_unwrap_gemma4_skips_non_gemma4_and_accelerate_hooks():
    """Verifies passthrough for non-Gemma4 models and hooked multi-device models."""
    plain = nn.Linear(4, 4)
    assert _unwrap_gemma4_text_model(plain) is plain

    cond = Gemma4ForConditionalGeneration(Gemma4Config(text_config=_tiny_text_cfg())).eval()
    cond._hf_hook = object()
    assert _unwrap_gemma4_text_model(cond) is cond


def test_load_causal_model_upgrades_gemma4_float16_to_bfloat16():
    """Verifies Gemma 4 checkpoints automatically upgrade float16 requests to bfloat16."""
    tiny_causal = Gemma4ForCausalLM(_tiny_text_cfg()).to(torch.bfloat16).eval()
    fake_cfg = SimpleNamespace(model_type="gemma4")
    with patch("src.models.loader.AutoConfig.from_pretrained", return_value=fake_cfg), patch(
        "src.models.loader.AutoModelForCausalLM.from_pretrained", return_value=tiny_causal
    ) as mock_load:
        load_causal_model("custom/local_checkpoint", device="cpu", dtype=torch.float16)
        assert mock_load.call_args.kwargs["torch_dtype"] == torch.bfloat16


def test_evaluate_ppl_bos_window_and_valid_token_accounting():
    """Verifies BOS prepending never exceeds max_length and 1-token trailing windows do not yield NaN."""
    model = Gemma4ForCausalLM(_tiny_text_cfg()).eval()
    seen_lengths: list[int] = []

    orig_forward = model.forward

    @functools.wraps(orig_forward)
    def spy_forward(*args, **kwargs):
        seen_lengths.append(kwargs["input_ids"].shape[1])
        return orig_forward(*args, **kwargs)

    model.forward = spy_forward

    class FakeTokenizer:
        bos_token_id = 2

        def __call__(self, text, return_tensors="pt"):
            # Length 17 with stride=8, max_length=8 leaves a 1-token trailing window
            ids = torch.tensor([[2] + list(range(10, 26))], dtype=torch.long)
            return SimpleNamespace(input_ids=ids)

    with patch("src.eval.ppl.load_dataset", return_value={"text": ["dummy text"]}):
        res = evaluate_ppl(model, FakeTokenizer(), device="cpu", max_length=8, stride=8)

    assert all(length <= 8 for length in seen_lengths)
    assert not math.isnan(res["ppl"]) and res["ppl"] > 0.0
    assert res["total_tokens"] == 16  # 17 tokens -> 16 shifted next-token targets

    with pytest.raises(ValueError):
        evaluate_ppl(model, FakeTokenizer(), device="cpu", max_length=8, stride=16)


def test_chunked_nll_matches_huggingface_loss():
    """Verifies _compute_chunked_nll matches Gemma4ForCausalLM outputs.loss * valid_tokens exactly."""
    from src.eval.ppl import _compute_chunked_nll

    model = Gemma4ForCausalLM(_tiny_text_cfg()).eval()
    ids = torch.tensor([[2, 10, 20, 30, 40, 50, 60, 70]], dtype=torch.long)
    labels = ids.clone()
    labels[:, :3] = -100
    valid_tokens = int((labels[:, 1:] != -100).sum().item())

    with torch.no_grad():
        ref_out = model(input_ids=ids, labels=labels)
        ref_nll = ref_out.loss.item() * valid_tokens

        full_out = model(input_ids=ids, use_cache=False)
        chunked_nll = _compute_chunked_nll(full_out.logits[:, :-1, :], labels[:, 1:], chunk_size=2)

    assert math.isclose(chunked_nll, ref_nll, rel_tol=1e-5, abs_tol=1e-5)

    # Edge cases: bfloat16, all -100 labels, invalid chunk_size, shape mismatch
    bf16_nll = _compute_chunked_nll(full_out.logits[:, :-1, :].bfloat16(), labels[:, 1:], chunk_size=2)
    assert math.isclose(bf16_nll, ref_nll, rel_tol=2e-2, abs_tol=2e-2)

    all_masked = torch.full_like(labels[:, 1:], -100)
    assert _compute_chunked_nll(full_out.logits[:, :-1, :], all_masked, chunk_size=2) == 0.0

    with pytest.raises(ValueError):
        _compute_chunked_nll(full_out.logits[:, :-1, :], labels[:, 1:], chunk_size=0)
    with pytest.raises(ValueError):
        _compute_chunked_nll(full_out.logits[:, :-2, :], labels[:, 1:], chunk_size=2)


def test_evaluate_ppl_logits_to_keep_and_minimal_forward():
    """Verifies logits_to_keep path on sliding steps matches full-logits loss and fallback works."""
    from src.eval.ppl import _compute_chunked_nll

    model = Gemma4ForCausalLM(_tiny_text_cfg()).eval()
    seen_keep_args: list[int | None] = []
    orig_forward = model.forward

    @functools.wraps(orig_forward)
    def spy_forward(*args, **kwargs):
        seen_keep_args.append(kwargs.get("logits_to_keep"))
        return orig_forward(*args, **kwargs)

    model.forward = spy_forward

    class FakeTokenizer:
        bos_token_id = 2

        def __call__(self, text, return_tensors="pt"):
            ids = torch.tensor([[2] + list(range(10, 22))], dtype=torch.long)  # length 13
            return SimpleNamespace(input_ids=ids)

    with patch("src.eval.ppl.load_dataset", return_value={"text": ["dummy text"]}):
        res_keep = evaluate_ppl(model, FakeTokenizer(), device="cpu", max_length=8, stride=4)

    # Step 0 keeps full (logits_to_keep omitted), sliding steps pass logits_to_keep=5
    assert seen_keep_args[0] is None
    assert any(k == 5 for k in seen_keep_args[1:])

    # Minimal wrapper without logits_to_keep or use_cache must fall back cleanly and match PPL
    class MinimalWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids):
            return self.inner(input_ids=input_ids, use_cache=False)

    with patch("src.eval.ppl.load_dataset", return_value={"text": ["dummy text"]}):
        res_fallback = evaluate_ppl(MinimalWrapper(model), FakeTokenizer(), device="cpu", max_length=8, stride=4)

    assert math.isclose(res_keep["ppl"], res_fallback["ppl"], rel_tol=1e-5, abs_tol=1e-5)
