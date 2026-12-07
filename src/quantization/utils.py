"""
Quantization Utility Functions & Shared Helpers
Provides common weight quantization math, calibration lookup, and module tree replacements.
Every function is kept strictly concise (< 20 lines) for readability.
"""

import json
import os
import torch
import torch.nn as nn

TARGET_MODULE_NAMES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
)


def quantize_weight_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes per-channel symmetric scales and rounds weight tensor into INT8 integers."""
    w = weight.float()
    scales = torch.clamp(w.abs().amax(dim=1, keepdim=True) / 127.0, min=1e-8)
    w_int8 = torch.clamp(torch.round(w / scales), -127, 127).to(torch.int8)
    return w_int8, scales


def replace_linear_with_factory(
    module: nn.Module,
    factory_fn,
    target_names: tuple = TARGET_MODULE_NAMES,
    prefix: str = "",
) -> int:
    """Generic recursive traverser replacing target Linear modules with quantized layers from factory_fn."""
    count = 0
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and any(t in name for t in target_names):
            setattr(module, name, factory_fn(child, full_name))
            count += 1
        else:
            count += replace_linear_with_factory(child, factory_fn, target_names, prefix=full_name)
    return count


def load_calib_layers(calib_file: str | None = None) -> dict:
    """Loads layers statistics dictionary from calibration .pt or .json file."""
    if calib_file is None:
        return {}
    if not os.path.exists(calib_file):
        raise FileNotFoundError(f"Calibration file not found: {calib_file}")
    if calib_file.endswith(".json"):
        with open(calib_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = torch.load(calib_file, map_location="cpu")
    layers = data.get("layers", data)
    print(f"📖 Successfully loaded calibration artifact: {calib_file} ({len(layers)} layers)")
    return layers


def _extract_layer_info(calib_layers: dict, module_full_name: str) -> dict | None:
    """Finds calibration entry by exact name first, then substring fallback."""
    if module_full_name in calib_layers:
        return calib_layers[module_full_name]
    for key, info in calib_layers.items():
        if key in module_full_name or module_full_name in key:
            return info
    return None


def find_calib_scale_and_clip(
    calib_layers: dict,
    module_full_name: str,
    unclipped: bool = True,
) -> tuple[float, float | None]:
    """Locates matching activation scale and optional clipping threshold from calibration dict."""
    info = _extract_layer_info(calib_layers, module_full_name)
    if info is None:
        return 1.0, None

    scales = info.get("scales") or {}
    if unclipped:
        abs_max = info.get("abs_max")
        if abs_max is not None:
            return max(float(abs_max), 1e-8) / 127.0, None
        raw_min = info.get("min_val") if info.get("min_val") is not None else info.get("min")
        raw_max = info.get("max_val") if info.get("max_val") is not None else info.get("max")
        if raw_min is not None or raw_max is not None:
            min_v = abs(float(raw_min)) if raw_min is not None else 0.0
            max_v = abs(float(raw_max)) if raw_max is not None else 0.0
            return max(min_v, max_v, 1e-8) / 127.0, None
        return float(scales.get("int8_sym_scale", 1.0)), None

    scale = float(scales.get("int8_sym_scale", 1.0))
    clip_max = info.get("clip_max_9999", None)
    return scale, clip_max
