"""Dataset integrity and leakage checks. Read-only: the dataset is never modified.

Checks per split: required columns, label values in {0, 1}, empty/duplicate image
entries, missing image files, orphan images, image format/mode/size, row counts.
Across splits: image entries listed in more than one split and patient overlap.

Run standalone::

    python -m data.validation --image-check full
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from PIL import Image

from data.dataset import IMAGE_DIRNAME, LABELS, SPLITS, read_split_tables

MAX_EXAMPLES = 5


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_errors(self) -> None:
        if self.errors:
            raise ValueError("dataset validation failed:\n  - " + "\n  - ".join(self.errors))

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "stats": self.stats}

    def summary(self) -> str:
        lines = []
        for split, s in self.stats.get("splits", {}).items():
            prev = ", ".join(f"{k} {v:.3f}" for k, v in s["prevalence"].items())
            lines.append(f"{split:10s} images={s['rows']:6d} patients={s['patients']:5d} "
                         f"no-finding={s['all_negative']:5d} | prevalence: {prev}")
        overlap = self.stats.get("patient_overlap")
        if overlap is not None:
            lines.append("patient overlap: " + ", ".join(f"{k}={v}" for k, v in overlap.items()))
        lines += [f"WARNING: {w}" for w in self.warnings]
        lines += [f"ERROR: {e}" for e in self.errors]
        lines.append("validation " + ("PASSED" if self.ok else "FAILED"))
        return "\n".join(lines)


def _examples(values) -> str:
    values = list(values)
    more = f" (+{len(values) - MAX_EXAMPLES} more)" if len(values) > MAX_EXAMPLES else ""
    return ", ".join(map(str, values[:MAX_EXAMPLES])) + more


def _inspect_image(path: str, full: bool) -> tuple[str | None, str | None, tuple[int, int] | None, str | None]:
    """Return ``(format, mode, size, error)`` for one image file."""
    try:
        with Image.open(path) as im:
            fmt, mode, size = im.format, im.mode, im.size
            if full:
                im.load()  # decodes all pixel data; raises on truncated/corrupt files
        return fmt, mode, size, None
    except Exception as exc:  # noqa: BLE001 - report every unreadable file, whatever the cause
        return None, None, None, f"{type(exc).__name__}: {exc}"


def validate_tables(
    tables: dict[str, pd.DataFrame],
    labels: Sequence[str] = LABELS,
    image_check: str = "header",
    image_size: int = 224,
    expected_mode: str = "L",
    expected_counts: dict[str, int] | None = None,
    reference_patients: dict[str, set] | None = None,
    max_workers: int = 8,
) -> ValidationReport:
    """Validate split tables produced by ``read_split_table``.

    ``reference_patients`` adds patient-ID sets (e.g. the test split's) to the
    overlap check without inspecting those splits' labels or images.
    """
    if image_check not in ("none", "header", "full"):
        raise ValueError(f"image_check must be none|header|full, got {image_check!r}")
    report = ValidationReport(stats={"splits": {}})
    labels = list(labels)

    for split, t in tables.items():
        n = len(t)
        s: dict = {"rows": n}

        empty = t["image_id"].eq("")
        if empty.any():
            report.errors.append(f"{split}: {int(empty.sum())} row(s) with an empty image entry")

        bad_label = ~t[labels].isin([0, 1]).all(axis=1)
        if bad_label.any():
            report.errors.append(f"{split}: {int(bad_label.sum())} row(s) with labels outside {{0,1}} or "
                                 f"missing, e.g. {_examples(t.loc[bad_label, 'image_id'])}")

        dup_ids = t["image_id"][t["image_id"].duplicated(keep=False) & ~empty]
        if len(dup_ids):
            report.errors.append(f"{split}: duplicate image entries: {_examples(sorted(set(dup_ids)))}")
        norm_paths = t["path"].map(lambda p: os.path.normcase(os.path.abspath(p)))
        dup_paths = norm_paths[norm_paths.duplicated(keep=False)]
        if len(dup_paths) and not len(dup_ids):
            report.errors.append(f"{split}: different entries resolve to the same file: {_examples(sorted(set(dup_paths)))}")

        exists = np.array([os.path.isfile(p) for p in t["path"]], dtype=bool)
        if not exists.all():
            report.errors.append(f"{split}: {int((~exists).sum())} image file(s) missing, "
                                 f"e.g. {_examples(t.loc[~exists, 'image_id'])}")
        s["missing_files"] = int((~exists).sum())

        image_dirs = {os.path.normcase(str(Path(p).parent)) for p in t["path"]}
        if len(image_dirs) == 1:
            image_dir = Path(t["path"].iloc[0]).parent
            if image_dir.name == IMAGE_DIRNAME and image_dir.is_dir():
                on_disk = {e.name for e in os.scandir(image_dir) if e.is_file()}
                orphans = on_disk - set(t["image_id"])
                s["orphan_images"] = len(orphans)
                if orphans:
                    report.warnings.append(f"{split}: {len(orphans)} image file(s) not listed in labels.csv, "
                                           f"e.g. {_examples(sorted(orphans))}")

        if expected_counts and split in expected_counts and expected_counts[split] is not None:
            if n != int(expected_counts[split]):
                report.warnings.append(f"{split}: {n} rows in labels.csv, expected {expected_counts[split]}")

        valid = ~bad_label
        y = t.loc[valid, labels].to_numpy(dtype=np.int64)
        s["positives"] = dict(zip(labels, y.sum(axis=0).tolist()))
        s["prevalence"] = dict(zip(labels, (y.mean(axis=0) if len(y) else np.zeros(len(labels))).tolist()))
        s["all_negative"] = int((y.sum(axis=1) == 0).sum())
        s["labels_per_image"] = {int(k): int(v) for k, v in sorted(Counter(y.sum(axis=1).tolist()).items())}

        has_pid = t["patient_id"].notna()
        s["patients"] = int(t.loc[has_pid, "patient_id"].nunique())
        if not has_pid.all():
            report.warnings.append(f"{split}: {int((~has_pid).sum())} row(s) without a patient ID; "
                                   "patient-overlap check is incomplete")

        if image_check != "none":
            paths = t.loc[exists, "path"].tolist()
            full = image_check == "full"
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                results = list(pool.map(lambda p: _inspect_image(p, full), paths))
            unreadable = [(p, r[3]) for p, r in zip(paths, results) if r[3] is not None]
            formats = Counter(r[0] for r in results if r[3] is None)
            modes = Counter(r[1] for r in results if r[3] is None)
            sizes = Counter(r[2] for r in results if r[3] is None)
            s["image_formats"] = dict(formats)
            s["image_modes"] = dict(modes)
            s["image_sizes"] = {f"{w}x{h}": c for (w, h), c in sizes.items()}
            if unreadable:
                report.errors.append(f"{split}: {len(unreadable)} unreadable image(s), e.g. "
                                     f"{_examples(f'{Path(p).name} ({e})' for p, e in unreadable)}")
            wrong_mode = [Path(p).name for p, r in zip(paths, results) if r[3] is None and r[1] != expected_mode]
            if wrong_mode:
                report.errors.append(f"{split}: {len(wrong_mode)} image(s) not mode {expected_mode!r} "
                                     f"(found {dict(modes)}), e.g. {_examples(wrong_mode)}")
            wrong_size = [Path(p).name for p, r in zip(paths, results)
                          if r[3] is None and r[2] != (image_size, image_size)]
            if wrong_size:
                report.errors.append(f"{split}: {len(wrong_size)} image(s) not {image_size}x{image_size}, "
                                     f"e.g. {_examples(wrong_size)}")
            non_png = sum(c for f, c in formats.items() if f != "PNG")
            if non_png:
                report.warnings.append(f"{split}: {non_png} image(s) are not PNG ({dict(formats)})")

        report.stats["splits"][split] = s

    # Cross-split checks.
    names = list(tables)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(tables[a]["image_id"]) & set(tables[b]["image_id"])
            shared.discard("")
            if shared:
                report.errors.append(f"image entries listed in both {a} and {b}: {_examples(sorted(shared))}")

    patient_sets = {k: set(t["patient_id"].dropna()) for k, t in tables.items()}
    for k, v in (reference_patients or {}).items():
        patient_sets.setdefault(k, set(v))
    overlap = {}
    keys = list(patient_sets)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            shared = patient_sets[a] & patient_sets[b]
            overlap[f"{a}&{b}"] = len(shared)
            if shared:
                report.errors.append(f"patient leakage: {len(shared)} patient(s) in both {a} and {b}, "
                                     f"e.g. {_examples(sorted(shared))}")
    report.stats["patient_overlap"] = overlap
    report.stats["total_patients"] = len(set().union(*patient_sets.values())) if patient_sets else 0
    return report


def validate_from_config(cfg_data: dict, splits: Sequence[str] = SPLITS, image_check: str | None = None,
                         reference_splits: Sequence[str] = ()) -> ValidationReport:
    """Validate ``splits`` fully; ``reference_splits`` contribute patient IDs to the overlap check only."""
    tables = read_split_tables(cfg_data, splits)
    reference = {name: set(t["patient_id"].dropna())
                 for name, t in read_split_tables(cfg_data, reference_splits).items()}
    return validate_tables(
        tables,
        image_check=image_check or cfg_data.get("image_check", "header"),
        image_size=int(cfg_data["image_size"]),
        expected_counts=cfg_data.get("expected_counts"),
        reference_patients=reference,
    )


def main(argv: Sequence[str] | None = None) -> int:
    from utils.config import load_config
    from utils.io_utils import save_json

    default_cfg = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    parser = argparse.ArgumentParser(description="Check CXR_5_Disease integrity and patient leakage (read-only).")
    parser.add_argument("--config", default=str(default_cfg))
    parser.add_argument("--data-root", help="override data.root")
    parser.add_argument("--image-check", choices=["none", "header", "full"], default="full")
    parser.add_argument("--out", help="write the report as JSON to this path")
    args = parser.parse_args(argv)

    overrides = [f"data.root={args.data_root}"] if args.data_root else []
    cfg = load_config(args.config, overrides)
    print(f"data root: {cfg['data']['root']}")
    report = validate_from_config(cfg["data"], image_check=args.image_check)
    print(report.summary())
    if args.out:
        save_json(report.to_dict(), args.out)
        print(f"report written to {args.out}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
