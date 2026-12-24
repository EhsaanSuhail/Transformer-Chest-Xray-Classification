"""Device selection and mixed-precision settings (GPU when available, CPU fallback)."""
from __future__ import annotations

import logging

import torch

log = logging.getLogger("cxr")


def resolve_device(preference: str = "auto") -> torch.device:
    """``"auto"`` picks CUDA when available, otherwise CPU. Explicit ``"cuda"`` fails loudly if absent."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(preference)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is False. Install a CUDA build "
            "of PyTorch or run with --device cpu."
        )
    return device


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        return (f"cuda:{index} {props.name} ({props.total_memory / 1024**3:.1f} GiB, "
                f"compute {props.major}.{props.minor}, CUDA runtime {torch.version.cuda})")
    return "cpu"


def amp_settings(device: torch.device, enabled: bool, dtype_name: str = "float16") -> tuple[bool, torch.dtype]:
    """Return ``(use_amp, autocast_dtype)``.

    Mixed precision is only used on CUDA. ``float16`` requires a GradScaler;
    ``bfloat16`` needs Ampere or newer and falls back to ``float16`` otherwise.
    """
    if not enabled or device.type != "cuda":
        return False, torch.float32
    if dtype_name == "bfloat16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        log.warning("bfloat16 autocast is not supported on this GPU; using float16 instead")
    elif dtype_name != "float16":
        raise ValueError(f"train.amp_dtype must be 'float16' or 'bfloat16', got {dtype_name!r}")
    return True, torch.float16
