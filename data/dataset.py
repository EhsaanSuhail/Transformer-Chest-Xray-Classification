"""CSV parsing, image-path resolution, the PyTorch Dataset and DataLoaders.

Expected layout (the existing patient-level split is used as-is)::

    <root>/{train,validation,test}/labels.csv
    <root>/{train,validation,test}/images/<Image Index>

Each ``labels.csv`` row holds a bare PNG filename, a patient identifier and one
0/1 column per finding. ``No Finding`` images are rows whose five labels are 0.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from data.transforms import build_transforms
from utils.seed import make_generator, seed_worker

# Output order of the five logits. Never reorder: checkpoints, thresholds and
# metric files all index findings by position.
LABELS = ["Pneumonia", "Atelectasis", "Cardiomegaly", "Effusion", "Fibrosis"]
SPLITS = ("train", "validation", "test")
IMAGE_DIRNAME = "images"
CSV_NAME = "labels.csv"


def resolve_image_path(split_dir: Path, entry: str) -> Path:
    """Map a CSV image entry to a file path.

    Bare filenames (the CXR_5_Disease format) live in ``<split>/images/``.
    Relative paths are taken relative to the split directory; absolute paths
    are used unchanged. Backslashes are accepted so Windows-made CSVs work on Linux.
    """
    p = Path(entry.replace("\\", "/"))
    if p.is_absolute():
        return p
    if len(p.parts) > 1:
        return split_dir / p
    return split_dir / IMAGE_DIRNAME / p


def read_split_table(
    data_root: str | os.PathLike,
    split: str,
    image_col: str = "Image Index",
    patient_col: str | None = "Patient ID",
    labels: Sequence[str] = LABELS,
) -> pd.DataFrame:
    """Read ``<root>/<split>/labels.csv`` into a normalised table.

    Columns: ``split, image_id, patient_id, <labels...>, path``. Label values are
    parsed as numbers with invalid entries turned into NaN; this function does not
    reject bad rows, so ``data.validation`` can report every problem at once.
    """
    split_dir = Path(data_root) / split
    csv_path = split_dir / CSV_NAME
    if not csv_path.is_file():
        raise FileNotFoundError(f"{csv_path} not found. Check data.root (currently {data_root}).")
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    raw.columns = [c.strip() for c in raw.columns]
    missing = [c for c in (image_col, *labels) if c not in raw.columns]
    if missing:
        raise KeyError(f"{csv_path}: missing column(s) {missing}; found {list(raw.columns)}")

    table = pd.DataFrame({"split": split, "image_id": raw[image_col].str.strip()})
    if patient_col and patient_col in raw.columns:
        table["patient_id"] = raw[patient_col].str.strip().replace("", pd.NA)
    else:
        table["patient_id"] = pd.NA
    for name in labels:
        table[name] = pd.to_numeric(raw[name].str.strip(), errors="coerce")
    table["path"] = [str(resolve_image_path(split_dir, entry)) for entry in table["image_id"]]
    return table


def read_split_tables(cfg_data: dict, splits: Sequence[str]) -> dict[str, pd.DataFrame]:
    return {
        split: read_split_table(cfg_data["root"], split, cfg_data["image_col"], cfg_data.get("patient_col"))
        for split in splits
    }


def limit_table(table: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    """Fixed random subset of ``limit`` rows (for quick runs); the full table when ``limit`` is None."""
    if limit is None or limit >= len(table):
        return table
    return table.sample(n=int(limit), random_state=seed).sort_index().reset_index(drop=True)


def load_grayscale(path: str, image_size: int | None = None) -> Image.Image:
    """Load an image as 8-bit grayscale (mode ``L``), resizing only if it is not ``image_size``."""
    with Image.open(path) as im:
        image = im.copy() if im.mode == "L" else im.convert("L")
    if image_size is not None and image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return image


class ChestXrayDataset(Dataset):
    """Returns ``(image [1, H, W] float32, labels [5] float32, row index)``.

    The row index lets predictions be mapped back to ``image_id``/``patient_id``.
    """

    def __init__(self, table: pd.DataFrame, transform=None, image_size: int = 224,
                 labels: Sequence[str] = LABELS):
        targets = table[list(labels)].to_numpy(dtype=np.float64)
        if not np.isin(targets, (0.0, 1.0)).all():
            raise ValueError("labels must be 0/1 with no missing values; run `python -m data.validation`")
        self.table = table.reset_index(drop=True)
        self.labels = list(labels)
        self.targets = targets.astype(np.float32)
        self.paths = self.table["path"].tolist()
        self.transform = transform
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = load_grayscale(self.paths[index], self.image_size)
        x = self.transform(image) if self.transform is not None else TF.to_tensor(image)
        y = torch.from_numpy(self.targets[index].copy())
        return x, y, index


def build_dataset(table: pd.DataFrame, cfg_data: dict, train: bool,
                  cfg_preprocessing: dict | None = None) -> ChestXrayDataset:
    """``cfg_preprocessing`` is the optional ``preprocessing`` config section (CLAHE); ``None`` = baseline."""
    split = "train" if train else "eval"
    return ChestXrayDataset(table, build_transforms(split, cfg_data, cfg_preprocessing), cfg_data["image_size"])


def build_dataloader(dataset: Dataset, cfg_data: dict, train: bool, seed: int,
                     device_type: str = "cpu") -> DataLoader:
    num_workers = int(cfg_data["num_workers"])
    return DataLoader(
        dataset,
        batch_size=int(cfg_data["batch_size"] if train else cfg_data["eval_batch_size"]),
        shuffle=train,
        # Avoid a trailing batch of size 1, which BatchNorm cannot train on.
        drop_last=train,
        num_workers=num_workers,
        pin_memory=bool(cfg_data["pin_memory"]) and device_type == "cuda",
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )
