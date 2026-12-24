"""Prediction, metric/plot export, and the final evaluation of a trained run.

The test split is only evaluated with frozen artefacts: ``best.pt`` (selected on
validation macro AUROC) and ``thresholds.json`` (tuned on validation). The
checkpoint's SHA-256 must match the hash recorded when the thresholds were frozen,
and every test evaluation is appended to ``test_access_log.csv``.

    python evaluate.py --run-dir outputs/<run>                      # test split
    python evaluate.py --run-dir outputs/<run> --split validation
"""
from __future__ import annotations

import argparse
import csv
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from data.dataset import LABELS, build_dataloader, build_dataset, read_split_table
from data.transforms import preprocessing_summary
from evaluation.metrics import bootstrap_ci, compute_metrics, metrics_table
from evaluation.plots import plot_confusion_matrices, plot_pr_curves, plot_roc_curves
from models import build_model
from training.checkpoint import file_sha256, load_checkpoint
from utils.config import load_config
from utils.device import amp_settings, describe_device, resolve_device
from utils.io_utils import load_json, save_json, setup_logging

log = logging.getLogger("cxr")


@dataclass
class Predictions:
    probs: np.ndarray      # [N, 5] sigmoid(logits)
    targets: np.ndarray    # [N, 5] 0/1
    indices: np.ndarray    # [N] row positions in the dataset table
    loss: float | None     # mean training-criterion loss, when a loss function is given
    bce: float             # mean unweighted BCE (comparable across loss functions)


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device, use_amp: bool = False,
            amp_dtype: torch.dtype = torch.float16, loss_fn: nn.Module | None = None,
            progress: bool = False) -> Predictions:
    model.eval()
    logits_all, targets_all, index_all = [], [], []
    loss_sum, seen = 0.0, 0
    for images, targets, index in tqdm(loader, desc="predict", leave=False, disable=not progress):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
        logits = logits.float()
        if loss_fn is not None:
            loss_sum += loss_fn(logits, targets.to(device, non_blocking=True)).item() * images.shape[0]
        logits_all.append(logits.cpu())
        targets_all.append(targets)
        index_all.append(index)
        seen += images.shape[0]
    logits = torch.cat(logits_all)
    targets = torch.cat(targets_all)
    return Predictions(
        probs=torch.sigmoid(logits).numpy(),  # sigmoid only here, for evaluation
        targets=targets.numpy(),
        indices=torch.cat(index_all).numpy(),
        loss=loss_sum / seen if loss_fn is not None else None,
        bce=F.binary_cross_entropy_with_logits(logits, targets).item(),
    )


def predictions_frame(pred: Predictions, table: pd.DataFrame, labels: Sequence[str] = LABELS) -> pd.DataFrame:
    rows = table.iloc[pred.indices]
    frame = pd.DataFrame({"image_id": rows["image_id"].to_numpy(), "patient_id": rows["patient_id"].to_numpy()})
    for j, name in enumerate(labels):
        frame[f"y_{name}"] = pred.targets[:, j].astype(int)
    for j, name in enumerate(labels):
        frame[f"p_{name}"] = pred.probs[:, j]
    return frame


def write_split_report(out_dir: Path, split: str, pred: Predictions, table: pd.DataFrame,
                       thresholds: Sequence[float], title: str, bootstrap_samples: int = 0,
                       bootstrap_seed: int = 0) -> dict:
    """Metrics at 0.5 and at the frozen thresholds; JSON, CSV, predictions and plots."""
    out_dir = Path(out_dir)
    at_half = compute_metrics(pred.targets, pred.probs, 0.5)
    at_tuned = compute_metrics(pred.targets, pred.probs, thresholds)
    report = {
        "split": split,
        "n_images": int(len(pred.targets)),
        "loss": pred.loss,
        "bce": pred.bce,
        "thresholds": dict(zip(LABELS, map(float, thresholds))),
        "at_threshold_0.5": at_half,
        "at_tuned_thresholds": at_tuned,
    }
    patients = table["patient_id"].iloc[pred.indices]
    if bootstrap_samples > 0 and patients.notna().all():
        log.info("patient-level bootstrap (%d resamples)...", bootstrap_samples)
        report["bootstrap_ci"] = bootstrap_ci(pred.targets, pred.probs, patients.to_numpy(),
                                              bootstrap_samples, bootstrap_seed)
    save_json(report, out_dir / f"{split}_metrics.json")
    tables = [metrics_table(at_half).assign(thresholds="0.5"), metrics_table(at_tuned).assign(thresholds="tuned")]
    pd.concat(tables, ignore_index=True).to_csv(out_dir / f"{split}_metrics.csv", index=False)
    predictions_frame(pred, table).to_csv(out_dir / f"{split}_predictions.csv", index=False)

    plots = out_dir / "plots"
    series = {title: (pred.targets, pred.probs)}
    plot_roc_curves(series, plots / f"{split}_roc.png", f"{title}: ROC curves ({split})")
    plot_pr_curves(series, plots / f"{split}_pr.png", f"{title}: precision-recall curves ({split})")
    plot_confusion_matrices(at_tuned, plots / f"{split}_confusion.png",
                            f"{title}: confusion matrices at validation-tuned thresholds ({split})")
    return report


def format_report(report: dict) -> str:
    """Compact per-finding table for the console/log."""
    tuned = report["at_tuned_thresholds"]
    ci = report.get("bootstrap_ci", {})
    lines = [f"{'finding':13s} {'AUROC':>7s} {'AP':>7s} {'thr':>6s} {'prec':>6s} {'recall':>6s} {'spec':>6s} {'F1':>6s}"]
    for name in LABELS:
        m = tuned["per_label"][name]
        lines.append(f"{name:13s} {m['auroc']:7.4f} {m['ap']:7.4f} {m['threshold']:6.3f} {m['precision']:6.3f} "
                     f"{m['recall']:6.3f} {m['specificity']:6.3f} {m['f1']:6.3f}")
    mac = tuned["macro"]
    lines.append(f"{'macro':13s} {mac['auroc']:7.4f} {mac['ap']:7.4f} {'':6s} {mac['precision']:6.3f} "
                 f"{mac['recall']:6.3f} {mac['specificity']:6.3f} {mac['f1']:6.3f}")
    if "macro/auroc" in ci:
        a, p = ci["macro/auroc"], ci["macro/ap"]
        lines.append(f"95% CI (patient bootstrap): macro AUROC [{a['low']:.4f}, {a['high']:.4f}], "
                     f"macro AP [{p['low']:.4f}, {p['high']:.4f}]")
    return "\n".join(lines)


def evaluate_run(run_dir: str | Path, split: str = "test", data_root: str | None = None,
                 device_pref: str | None = None) -> dict:
    run_dir = Path(run_dir).resolve()
    setup_logging(run_dir / f"evaluate_{split}.log")
    overrides = [f"data.root={data_root}"] if data_root else []
    cfg = load_config(run_dir / "config.yaml", overrides)

    frozen_path, best_path = run_dir / "thresholds.json", run_dir / "best.pt"
    if not frozen_path.is_file() or not best_path.is_file():
        raise FileNotFoundError(f"{run_dir} has no best.pt/thresholds.json. Finish training first, or run "
                                f"`python train.py --resume {run_dir} --finalize-only`.")
    frozen = load_json(frozen_path)
    if frozen["labels"] != LABELS:
        raise ValueError(f"label order in thresholds.json {frozen['labels']} differs from {LABELS}")
    checkpoint_hash = file_sha256(best_path)
    if checkpoint_hash != frozen["checkpoint_sha256"]:
        raise RuntimeError("best.pt changed after thresholds.json was frozen; re-run finalisation on validation")
    thresholds = [frozen["thresholds"][name] for name in LABELS]

    device = resolve_device(device_pref or cfg["train"]["device"])
    use_amp, amp_dtype = amp_settings(device, bool(cfg["train"]["amp"]), cfg["train"]["amp_dtype"])
    log.info("evaluating %s on %s | device %s", run_dir.name, split, describe_device(device))

    table = read_split_table(cfg["data"]["root"], split, cfg["data"]["image_col"], cfg["data"].get("patient_col"))
    # The run's own saved config decides the preprocessing, so test images get exactly the transform the
    # model was trained and validated with (baseline, or CLAHE with the same settings).
    cfg_pre = cfg.get("preprocessing")
    dataset = build_dataset(table, cfg["data"], train=False, cfg_preprocessing=cfg_pre)
    log.info("preprocessing: %s", preprocessing_summary(cfg_pre))
    loader = build_dataloader(dataset, cfg["data"], train=False, seed=int(cfg["experiment"]["seed"]),
                              device_type=device.type)
    model = build_model({**cfg["model"], "pretrained": False}, image_size=int(cfg["data"]["image_size"])).to(device)
    load_checkpoint(best_path, model, map_location=device)

    pred = predict(model, loader, device, use_amp, amp_dtype, progress=bool(cfg["train"]["progress_bar"]))
    eval_cfg = cfg["evaluation"]
    report = write_split_report(run_dir, split, pred, table, thresholds, title=cfg["model"]["name"].upper(),
                                bootstrap_samples=int(eval_cfg["bootstrap_samples"]) if split == "test" else 0,
                                bootstrap_seed=int(eval_cfg["bootstrap_seed"]))
    if split == "test":
        log_path = run_dir / "test_access_log.csv"
        new = not log_path.exists()
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["timestamp", "checkpoint_sha256", "n_images", "macro_auroc", "macro_ap"])
            macro = report["at_tuned_thresholds"]["macro"]
            writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), checkpoint_hash, report["n_images"],
                             f"{macro['auroc']:.6f}", f"{macro['ap']:.6f}"])
    log.info("%s results (%d images, thresholds tuned on validation):\n%s", split, report["n_images"],
             format_report(report))
    log.info("wrote %s_metrics.json/.csv, %s_predictions.csv and plots/ to %s", split, split, run_dir)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained run with its frozen checkpoint and thresholds.")
    parser.add_argument("--run-dir", required=True, help="training run folder (contains best.pt, thresholds.json)")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--data-root", help="override data.root if the dataset has moved")
    parser.add_argument("--device", help="auto | cuda | cpu")
    args = parser.parse_args(argv)
    evaluate_run(args.run_dir, args.split, args.data_root, args.device)
    return 0
