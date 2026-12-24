"""Image transforms. Training augmentation is conservative; evaluation is deterministic.

All pipelines end with ``ToTensor()`` ([0, 1]) and ``Normalize([0.5], [0.5])`` ([-1, 1]).
No vertical flips; horizontal flips are opt-in because laterality carries
diagnostic information (e.g. the heart's position for Cardiomegaly).

Optional CLAHE (``preprocessing.clahe``, OFF by default)
--------------------------------------------------------
The baseline pipeline above is the default and is unchanged when CLAHE is disabled.
When enabled, ``ClaheTransform`` (OpenCV Contrast Limited Adaptive Histogram
Equalization) is inserted as the FIRST step of every split's pipeline, directly on
the 8-bit grayscale image and before any augmentation, ``ToTensor`` or ``Normalize``::

    train: CLAHE -> [flip] -> RandomAffine -> ColorJitter -> ToTensor -> Normalize
    eval : CLAHE -> ToTensor -> Normalize

It is a deterministic per-image function: nothing is estimated from any dataset
split, it draws no random numbers, and it is applied exactly once per image, with
identical settings for training, validation and test. It runs before the random
augmentations so that (a) evaluation sees exactly the images the model was trained
on up to augmentation, and (b) the black fill created by ``RandomAffine`` cannot
distort the local tile histograms and brightness/contrast jitter is not partly
undone by equalization.

CLAHE changes local contrast and can amplify noise or remove absolute-intensity cues,
so it is an experiment to be judged on validation data only, never a default.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from PIL import Image
from torchvision import transforms as T

MEAN = [0.5]
STD = [0.5]

CLAHE_KEYS = ("enabled", "clip_limit", "tile_grid_size")
_OPENCV_THREADS_SET = False


def _import_cv2():
    try:
        import cv2
    except ImportError as exc:  # only reached when CLAHE is actually requested
        raise ImportError(
            "preprocessing.clahe.enabled=true needs OpenCV. Install it with "
            "`pip install opencv-python-headless` (the baseline pipeline does not need it)."
        ) from exc
    return cv2


class ClaheTransform:
    """Deterministic CLAHE for one 8-bit grayscale PIL image (mode ``"L"``).

    Takes and returns a PIL image of mode ``"L"`` with the same size, so it composes
    with the torchvision transforms that follow. Equalization works on the integer
    gray levels 0-255 (``uint8``), exactly as stored in the dataset PNG files; the
    output stays in 0-255, so ``ToTensor`` and ``Normalize([0.5], [0.5])`` still map
    it onto [0, 1] and then [-1, 1].

    ``clip_limit`` is OpenCV's contrast limit (> 0; larger means more local contrast).
    ``tile_grid_size`` is (tiles across, tiles down); each tile gets its own histogram.
    """

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: Sequence[int] = (8, 8)):
        if isinstance(clip_limit, bool) or not isinstance(clip_limit, (int, float)) or not clip_limit > 0:
            raise ValueError(f"clahe.clip_limit must be a number > 0, got {clip_limit!r}")
        grid = tuple(tile_grid_size) if isinstance(tile_grid_size, (list, tuple)) else None
        if (grid is None or len(grid) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in grid)):
            raise ValueError(f"clahe.tile_grid_size must be two positive integers, got {tile_grid_size!r}")
        _import_cv2()  # fail at pipeline construction, not in a DataLoader worker mid-epoch
        self.clip_limit = float(clip_limit)
        self.tile_grid_size = (int(grid[0]), int(grid[1]))
        self._clahe = None  # created lazily in each process; OpenCV objects cannot be pickled

    def _get_clahe(self):
        global _OPENCV_THREADS_SET
        cv2 = _import_cv2()
        if not _OPENCV_THREADS_SET:
            # Tiny images: OpenCV's own thread pool only oversubscribes the DataLoader workers.
            cv2.setNumThreads(0)
            _OPENCV_THREADS_SET = True
        if self._clahe is None:
            self._clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        return self._clahe

    def __call__(self, image: Image.Image) -> Image.Image:
        if not isinstance(image, Image.Image) or image.mode != "L":
            mode = getattr(image, "mode", type(image).__name__)
            raise ValueError(f"ClaheTransform expects an 8-bit grayscale PIL image (mode 'L'), got {mode!r}; "
                             "the dataset loader already returns mode 'L'")
        array = np.array(image, dtype=np.uint8)  # writable uint8 [H, W] copy of the stored gray levels
        return Image.fromarray(self._get_clahe().apply(array))

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_clahe"] = None
        return state

    def __repr__(self) -> str:
        return f"{type(self).__name__}(clip_limit={self.clip_limit}, tile_grid_size={self.tile_grid_size})"


def clahe_settings(cfg_preprocessing: dict | None) -> dict | None:
    """Validated ``preprocessing.clahe`` settings, or ``None`` when CLAHE is disabled or not configured."""
    clahe = ((cfg_preprocessing or {}).get("clahe")) or {}
    unknown = sorted(set(clahe) - set(CLAHE_KEYS))
    if unknown:
        raise ValueError(f"unknown preprocessing.clahe key(s) {unknown}; allowed: {list(CLAHE_KEYS)}")
    enabled = clahe.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"preprocessing.clahe.enabled must be true or false, got {enabled!r}")
    if not enabled:
        return None
    return {"clip_limit": clahe.get("clip_limit", 2.0), "tile_grid_size": clahe.get("tile_grid_size", [8, 8])}


def preprocessing_summary(cfg_preprocessing: dict | None) -> str:
    """One line for logs: which preprocessing variant a run uses."""
    settings = clahe_settings(cfg_preprocessing)
    if settings is None:
        return "baseline (no CLAHE)"
    return f"baseline + CLAHE (clip_limit={settings['clip_limit']}, tile_grid_size={list(settings['tile_grid_size'])})"


def build_transforms(split: str, cfg_data: dict, cfg_preprocessing: dict | None = None) -> T.Compose:
    """``split="train"`` gives the augmented pipeline; anything else the deterministic one.

    ``cfg_preprocessing`` is the optional ``preprocessing`` config section. With ``None`` or
    ``clahe.enabled: false`` the pipelines are exactly the baseline ones.
    """
    settings = clahe_settings(cfg_preprocessing)
    clahe = [ClaheTransform(**settings)] if settings is not None else []  # built once per pipeline
    to_tensor = [T.ToTensor(), T.Normalize(mean=MEAN, std=STD)]
    aug = cfg_data.get("augment", {})
    if split != "train" or not aug.get("enabled", True):
        return T.Compose(clahe + to_tensor)

    steps = []
    if aug.get("horizontal_flip", False):
        steps.append(T.RandomHorizontalFlip(p=float(aug.get("horizontal_flip_p", 0.5))))
    translate = float(aug.get("translate", 0.0))
    steps.append(T.RandomAffine(
        degrees=float(aug.get("rotation_degrees", 0.0)),
        translate=(translate, translate) if translate > 0 else None,
        interpolation=T.InterpolationMode.BILINEAR,
        fill=0,
    ))
    brightness, contrast = float(aug.get("brightness", 0.0)), float(aug.get("contrast", 0.0))
    if brightness > 0 or contrast > 0:
        steps.append(T.ColorJitter(brightness=brightness, contrast=contrast))
    return T.Compose(clahe + steps + to_tensor)
