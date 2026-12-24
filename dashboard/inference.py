"""Inference for the Pneumora dashboard: the three frozen research models, built on the project's own code.

Nothing here re-implements a model or the preprocessing. Each model is built from ITS OWN run folder:
  - config.yaml  → models.build_model (DenseNet-121, ViT-S/16 or the CNN-Transformer hybrid) and the evaluation
                   transform data.transforms.build_transforms("eval", ...) = ToTensor() + Normalize([0.5], [0.5])
  - best.pt      → training.checkpoint.load_checkpoint (strict, weights-only); refused unless its SHA-256 equals
                   both the hash frozen in thresholds.json and the hash recorded in the model-selection freeze
  - thresholds.json → the five validation-selected thresholds of THAT model (never shared between models)
The image step mirrors data.dataset.load_grayscale: 8-bit grayscale, then a bilinear resize to 224×224 only if
needed. Upload-only additions (not part of the dataset pipeline, whose images are already 8-bit 224×224 PNGs):
JPEG EXIF orientation, transparency composited on black, and 16-bit/float images rescaled to 8-bit (min-max).
Nothing in the project is written or modified.
"""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import LABELS  # noqa: E402
from data.transforms import MEAN, STD, build_transforms  # noqa: E402
from models import build_model  # noqa: E402
from training.checkpoint import file_sha256, load_checkpoint  # noqa: E402
from utils.config import load_config  # noqa: E402


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str            # display name
    short: str           # compact display name
    family: str          # config model.name
    run: str             # run folder under outputs/
    sha256: str          # frozen checkpoint hash (model_selection_freeze.json)
    thresholds: tuple    # validation-selected thresholds, 6 decimals, in LABELS order

    @property
    def run_dir(self) -> Path:
        return PROJECT_ROOT / "outputs" / self.run


MODELS: dict[str, ModelSpec] = {
    "densenet": ModelSpec("densenet", "DenseNet-121", "DenseNet", "cnn", "cnn_bce_20261026-171105",
                          "4c3f3f782592f389e55f48e8990bba685d56a6c8527de4d065df7c8cf0f68bf1",
                          (0.158435, 0.296145, 0.454321, 0.281109, 0.237753)),
    "vit": ModelSpec("vit", "Vision Transformer (ViT-S/16)", "ViT", "vit", "vit_bce_20261026-173948",
                     "e230db8e2d64caf67bd977af319b6718c6575f05552baa42de60cf7304e3031a",
                     (0.192236, 0.414425, 0.284874, 0.272508, 0.121895)),
    "hybrid": ModelSpec("hybrid", "Hybrid CNN + Transformer", "Hybrid", "hybrid", "hybrid_bce_20261026-181516",
                        "1397de0f10269c377ad6ac09f6ad4c5d6773e8cde6e0bde8f40870ad018be519",
                        (0.088662, 0.273089, 0.384161, 0.205296, 0.096706)),
}
MODEL_KEYS = tuple(MODELS)
MIN_SIDE = 32  # pixels


class ModelLoadError(RuntimeError):
    """A checkpoint, config or threshold file is missing, unreadable or not the frozen one."""


class ImageLoadError(ValueError):
    """The uploaded file is not a readable image."""


@dataclass
class Finding:
    name: str
    probability: float  # sigmoid output in [0, 1]
    threshold: float    # this model's frozen validation threshold for this finding
    positive: bool      # probability >= threshold

    @property
    def percent(self) -> float:
        return 100.0 * self.probability


@dataclass
class ImageInfo:
    original_size: tuple[int, int]
    original_mode: str
    resized: bool
    aspect_changed: bool
    notes: list[str] = field(default_factory=list)


@dataclass
class Classifier:
    spec: ModelSpec
    model: torch.nn.Module
    transform: object
    labels: list[str]
    thresholds: list[float]
    image_size: int
    device: torch.device
    checkpoint_path: Path
    checkpoint_sha256: str
    best_epoch: int
    parameters: int
    load_seconds: float
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


def pick_device() -> torch.device:
    """CUDA when available, otherwise CPU; CXR_DASHBOARD_DEVICE=cpu forces the CPU."""
    if os.environ.get("CXR_DASHBOARD_DEVICE", "auto").lower() == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def load_classifier(key: str = "densenet", device: torch.device | None = None,
                    run_dir: Path | None = None) -> Classifier:
    """Build one frozen model from its own run folder. ``run_dir`` overrides the folder (used by tests)."""
    if key not in MODELS:
        raise ModelLoadError(f"Unknown model {key!r}; choose one of {list(MODELS)}")
    spec = MODELS[key]
    t0 = time.perf_counter()
    run_dir = Path(run_dir) if run_dir is not None else spec.run_dir
    ckpt, cfg_path, thr_path = run_dir / "best.pt", run_dir / "config.yaml", run_dir / "thresholds.json"
    for p in (ckpt, cfg_path, thr_path):
        if not p.is_file():
            raise ModelLoadError(f"{spec.name}: required file not found: {p}")
    try:
        cfg = load_config(cfg_path)
        frozen = json.loads(thr_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelLoadError(f"{spec.name}: could not read the run configuration: {exc}") from exc
    if cfg["model"]["name"] != spec.family:
        raise ModelLoadError(f"{spec.name}: {cfg_path} is a {cfg['model']['name']!r} run, expected {spec.family!r}")
    if frozen.get("labels") != LABELS:
        raise ModelLoadError(f"{spec.name}: label order in thresholds.json differs from {LABELS}")
    sha = file_sha256(ckpt)
    if sha != frozen.get("checkpoint_sha256") or sha != spec.sha256:
        raise ModelLoadError(f"{spec.name}: best.pt does not match the frozen checkpoint (SHA-256 mismatch); "
                             "refusing to use it")
    thresholds = [float(frozen["thresholds"][n]) for n in LABELS]
    for n, t, ref in zip(LABELS, thresholds, spec.thresholds):
        if abs(t - ref) > 5e-7:
            raise ModelLoadError(f"{spec.name}: threshold for {n} in thresholds.json ({t}) is not the frozen value")
    device = device or pick_device()
    try:
        model = build_model({**cfg["model"], "pretrained": False}, image_size=int(cfg["data"]["image_size"]))
        state = load_checkpoint(ckpt, model, map_location="cpu")  # strict: every tensor name and shape must match
    except Exception as exc:
        raise ModelLoadError(f"{spec.name}: could not load the checkpoint into the architecture: {exc}") from exc
    model.to(device).eval()
    return Classifier(spec=spec, model=model, transform=build_transforms("eval", cfg["data"], cfg.get("preprocessing")),
                      labels=list(LABELS), thresholds=thresholds, image_size=int(cfg["data"]["image_size"]),
                      device=device, checkpoint_path=ckpt, checkpoint_sha256=sha,
                      best_epoch=int(state.get("epoch", frozen["best_epoch"])),
                      parameters=sum(p.numel() for p in model.parameters()), load_seconds=time.perf_counter() - t0)


# ---------------------------------------------------------------- images
def _to_8bit_gray(img: Image.Image, notes: list[str]) -> Image.Image:
    """8-bit grayscale (mode L). High-bit-depth images are min-max rescaled; colour images use PIL's luminance."""
    if img.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        arr = np.zeros_like(arr) if hi <= lo else (arr - lo) / (hi - lo) * 255.0
        notes.append(f"{img.mode} image rescaled to 8-bit (upload handling)")
        return Image.fromarray(np.round(arr).astype(np.uint8), mode="L")
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        notes.append("transparency composited on black (upload handling)")
        rgba = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", rgba.size, (0, 0, 0, 255)), rgba)
    if img.mode != "L":
        if img.mode not in ("1", "P"):
            notes.append(f"{img.mode} converted to grayscale")
        img = img.convert("L")
    return img


def decode(data: bytes) -> tuple[Image.Image, ImageInfo]:
    """Decode uploaded bytes: returns the upright image as decoded (any mode) and its info."""
    if not data:
        raise ImageLoadError("The file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            orientation = im.getexif().get(0x0112, 1)
            img = ImageOps.exif_transpose(im) or im.copy()
            original_size, original_mode, fmt = im.size, im.mode, (im.format or "").upper()
    except Image.DecompressionBombError as exc:
        raise ImageLoadError("The image is too large to process safely.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageLoadError("This file could not be read as a PNG or JPEG image.") from exc
    if fmt not in ("PNG", "JPEG", "MPO"):
        raise ImageLoadError(f"Unsupported image format ({fmt or 'unknown'}); please upload a PNG or JPEG file.")
    notes = ["EXIF orientation applied (upload handling)"] if orientation != 1 else []
    if min(img.size) < MIN_SIDE:
        w, h = img.size
        raise ImageLoadError(f"The image is too small ({w}×{h} px); at least {MIN_SIDE}×{MIN_SIDE} px is needed.")
    return img, ImageInfo(original_size=original_size, original_mode=original_mode, resized=False,
                          aspect_changed=False, notes=notes)


def load_image(data: bytes) -> tuple[Image.Image, ImageInfo]:
    """Uploaded bytes → 8-bit grayscale image (original resolution) plus info."""
    img, info = decode(data)
    return _to_8bit_gray(img, info.notes), info


def model_input(gray: Image.Image, image_size: int = 224) -> tuple[Image.Image, bool, bool]:
    """Same as data.dataset.load_grayscale: bilinear resize to image_size×image_size only if needed."""
    if gray.size == (image_size, image_size):
        return gray, False, False
    w, h = gray.size
    return gray.resize((image_size, image_size), Image.Resampling.BILINEAR), True, abs(w / h - 1.0) > 0.02


def preprocessing_stages(data: bytes, image_size: int = 224) -> dict:
    """Every stage of the pipeline for one upload, for the preprocessing page."""
    original, info = decode(data)
    gray = _to_8bit_gray(original, info.notes)
    resized, info.resized, info.aspect_changed = model_input(gray, image_size)
    tensor = build_transforms("eval", {"augment": {"enabled": False}}, None)(resized)  # ToTensor + Normalize
    raw = np.asarray(resized, dtype=np.float64)
    t = tensor.numpy()
    display = original if original.mode in ("RGB", "L") else gray
    return {"original": display, "gray": gray, "resized": resized, "tensor": tensor, "info": info,
            "pixel_range": (float(raw.min()), float(raw.max())), "pixel_mean": float(raw.mean()),
            "tensor_range": (float(t.min()), float(t.max())), "tensor_mean": float(t.mean()),
            "tensor_shape": (1, *tuple(tensor.shape)), "mean": MEAN[0], "std": STD[0]}


# ---------------------------------------------------------------- prediction
def predict(clf: Classifier, gray: Image.Image) -> tuple[list[Finding], float]:
    """Five independent sigmoid probabilities, each compared with this model's own frozen threshold.
    Returns the findings and the model forward time in seconds."""
    img, _, _ = model_input(gray, clf.image_size)
    x = clf.transform(img).unsqueeze(0).to(clf.device)
    if tuple(x.shape) != (1, 1, clf.image_size, clf.image_size):
        raise RuntimeError(f"unexpected input tensor shape {tuple(x.shape)}")
    with clf._lock, torch.inference_mode():
        if clf.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = clf.model(x).float()
        if clf.device.type == "cuda":
            torch.cuda.synchronize()
        forward_s = time.perf_counter() - t0
    probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    if probs.shape != (1, len(clf.labels)):
        raise RuntimeError(f"model returned shape {probs.shape}, expected (1, {len(clf.labels)})")
    probs = probs[0]
    if not (np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all()):
        raise RuntimeError("model returned probabilities that are not finite values in [0, 1]")
    return [Finding(n, float(p), t, bool(p >= t)) for n, p, t in zip(clf.labels, probs, clf.thresholds)], forward_s


def classify_bytes(clf: Classifier, data: bytes) -> tuple[list[Finding], ImageInfo, dict]:
    """Decode, preprocess and classify one upload. Returns findings, image info and timings (seconds)."""
    t0 = time.perf_counter()
    gray, info = load_image(data)
    _, info.resized, info.aspect_changed = model_input(gray, clf.image_size)
    findings, forward_s = predict(clf, gray)
    return findings, info, {"forward_s": forward_s, "total_s": time.perf_counter() - t0}


def agreement(results: dict[str, list[Finding]]) -> list[dict]:
    """Per finding: whether the models' Positive/Negative calls agree. Agreement is not a diagnosis."""
    rows = []
    for j, name in enumerate(LABELS):
        calls = {k: r[j].positive for k, r in results.items()}
        n_pos = sum(calls.values())
        status = ("All positive" if n_pos == len(calls) else "All negative" if n_pos == 0 else "Models differ")
        rows.append({"finding": name, "calls": calls, "n_positive": n_pos, "status": status})
    return rows
