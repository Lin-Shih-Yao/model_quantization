"""
Unified Model & Tokenizer Loader Module
Safely loads causal language models without peak VRAM surges and without breaking forward dependencies.
"""

import copy
import os
import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    PreTrainedTokenizerBase,
)


def get_optimal_device() -> str:
    """Returns 'cuda' if GPU available, 'mps' on Apple Silicon, otherwise 'cpu'."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_model_path(model_id: str, base_dir: str = "./models") -> str:
    """Resolves model ID to local directory if already downloaded, otherwise returns model ID."""
    if os.path.exists(model_id):
        return os.path.abspath(model_id)

    short_name = model_id.replace("/", "_")
    local_dir = os.path.abspath(os.path.join(base_dir, short_name))
    if os.path.exists(local_dir):
        return local_dir

    return model_id


def load_tokenizer(model_id_or_path: str, **kwargs) -> PreTrainedTokenizerBase:
    """
    Loads Tokenizer and ensures pad_token is defined.
    - Attempts standard text AutoTokenizer first.
    - If model is multimodal or packaged as a Processor, falls back to extracting tokenizer from AutoProcessor.
    """
    resolved_path = resolve_model_path(model_id_or_path)
    tok_kwargs = {"trust_remote_code": True, **kwargs}
    try:
        tokenizer = AutoTokenizer.from_pretrained(resolved_path, **tok_kwargs)
    except (ValueError, KeyError, AttributeError):
        processor = AutoProcessor.from_pretrained(resolved_path, **tok_kwargs)
        tokenizer = getattr(processor, "tokenizer", processor)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def _unwrap_gemma4_text_model(model: torch.nn.Module) -> torch.nn.Module:
    """Extracts pure-text Gemma4ForCausalLM from Gemma4ForConditionalGeneration without duplicating weights."""
    if model.__class__.__name__ != "Gemma4ForConditionalGeneration":
        return model
    # Preserve outer Accelerate multi-device / offload dispatch hooks when present
    if hasattr(model, "_hf_hook"):
        return model
    hf_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_map, dict) and (
        len(set(hf_map.values())) > 1 or any(dev in ("cpu", "disk") for dev in hf_map.values())
    ):
        return model

    inner = getattr(model, "model", None)
    language_model = getattr(inner, "language_model", None)
    if language_model is None or not hasattr(model, "lm_head"):
        return model

    from transformers import Gemma4ForCausalLM

    text_config = copy.deepcopy(model.config.get_text_config())
    text_config.tie_word_embeddings = model.lm_head.weight is language_model.embed_tokens.weight
    if not getattr(text_config, "name_or_path", "") and getattr(model.config, "name_or_path", ""):
        text_config.name_or_path = model.config.name_or_path

    with torch.device("meta"):
        causal_model = Gemma4ForCausalLM(text_config)
    causal_model.model = language_model
    causal_model.lm_head = model.lm_head
    if getattr(model, "generation_config", None) is not None:
        causal_model.generation_config = model.generation_config
    if isinstance(hf_map, dict) and hf_map:
        causal_model.hf_device_map = {"": next(iter(hf_map.values()))}
    causal_model.eval()
    return causal_model


def _is_gemma4_model(resolved_path: str) -> bool:
    """Detects Gemma 4 checkpoints via AutoConfig model_type with path-name fallback."""
    try:
        cfg = AutoConfig.from_pretrained(resolved_path, trust_remote_code=True)
        if getattr(cfg, "model_type", "") in ("gemma4", "gemma4_text"):
            return True
    except Exception:
        pass
    lower = resolved_path.lower()
    return "gemma-4" in lower or "gemma4" in lower


def load_causal_model(
    model_id_or_path: str,
    device: str | None = None,
    dtype: torch.dtype | None = None,
    torch_dtype: torch.dtype | None = None,
    device_map: str | dict | None = None,
    **kwargs,
) -> torch.nn.Module:
    """
    Loads Causal LM weights safely onto targeted hardware (CUDA / MPS / CPU).
    - CUDA: Defaults to direct device placement to facilitate custom quantized layer swapping.
    - MPS / CPU: Uses explicit .to(device) to prevent Accelerate dispatch conflicts.
    """
    resolved_path = resolve_model_path(model_id_or_path)
    actual_device = device or get_optimal_device()
    actual_dtype = dtype or torch_dtype or torch.bfloat16
    if actual_dtype == torch.float16 and _is_gemma4_model(resolved_path):
        print("⚠️ Gemma 4 overflows in float16; upgrading dtype to bfloat16.")
        actual_dtype = torch.bfloat16

    # For single GPU CUDA, prefer explicit 'cuda' mapping unless custom device_map specified
    if device_map is None and actual_device == "cuda":
        resolved_device_map = "cuda"
    else:
        resolved_device_map = device_map

    load_kwargs = {
        "torch_dtype": actual_dtype,
        "low_cpu_mem_usage": True,
        "device_map": resolved_device_map,
        "trust_remote_code": True,
        **kwargs,
    }

    try:
        model = AutoModelForCausalLM.from_pretrained(resolved_path, **load_kwargs)
    except (ValueError, KeyError, AttributeError):
        model = AutoModelForImageTextToText.from_pretrained(resolved_path, **load_kwargs)

    model = _unwrap_gemma4_text_model(model)

    if resolved_device_map is None and actual_device:
        model = model.to(actual_device)

    model.eval()
    return model


def load_pure_text_model_and_tokenizer(
    model_id_or_path: str,
    device: str | None = None,
    dtype: torch.dtype | None = None,
    **kwargs,
) -> tuple[torch.nn.Module, PreTrainedTokenizerBase]:
    """
    Unified public coordinator: sequentially loads tokenizer and causal LM model onto target hardware.
    """
    target_device = device or get_optimal_device()
    tokenizer = load_tokenizer(model_id_or_path)
    model = load_causal_model(model_id_or_path, device=target_device, dtype=dtype, **kwargs)
    return model, tokenizer
