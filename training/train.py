"""Shared training pipeline for the CNN, ViT and hybrid models.

Per epoch: train (AdamW, linear-warmup + cosine LR stepped per update, AMP with
GradScaler on CUDA, gradient clipping) -> validate (loss, per-finding and macro
AUROC/AP) -> append to history.csv -> save last.pt -> save best.pt when the
validation macro AUROC improves by more than ``min_delta``; stop early after
``early_stopping_patience`` epochs without improvement.

Finalisation re-scores best.pt on the validation split, tunes one decision
threshold per finding there and freezes them in thresholds.json together with the
checkpoint's SHA-256. The test split is never loaded by this module.
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from data.dataset import LABELS, build_dataloader, build_dataset, limit_table, read_split_table, read_split_tables
from data.transforms import clahe_settings, preprocessing_summary
from data.validation import validate_tables
from evaluation.evaluate import Predictions, format_report, predict, write_split_report
from evaluation.metrics import compute_metrics, tune_thresholds
from evaluation.plots import plot_training_curves
from models import build_model, count_parameters, llrd_stages, new_layer_parameters
from training.checkpoint import file_sha256, load_checkpoint, save_checkpoint
from training.losses import build_loss
from utils.config import save_config
from utils.device import amp_settings, describe_device, resolve_device
from utils.io_utils import save_json, setup_logging
from utils.seed import seed_everything

log = logging.getLogger("cxr")


OPTIM_KEYS = ("lr", "weight_decay", "betas", "new_layers_lr", "layer_decay")


def validate_optim_config(cfg_optim) -> float | None:
    """Checks the ``optim`` config section and returns ``layer_decay`` (None when it is absent or null).

    Unknown keys are rejected instead of being ignored, so a misspelt or unsupported setting can never fall back
    to the baseline optimizer silently.
    """
    if not isinstance(cfg_optim, dict):
        raise ValueError(f"the optim config section must be a mapping, got {type(cfg_optim).__name__}")
    unknown = sorted(set(cfg_optim) - set(OPTIM_KEYS))
    if unknown:
        raise ValueError(f"unknown optim config key(s) {unknown}; allowed keys are {list(OPTIM_KEYS)}")
    missing = [key for key in ("lr", "weight_decay") if key not in cfg_optim]
    if missing:
        raise ValueError(f"optim config is missing required key(s) {missing}")
    decay = cfg_optim.get("layer_decay")
    if decay is None:
        return None
    if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not math.isfinite(decay) or not 0 < decay <= 1:
        raise ValueError(f"optim.layer_decay must be a number with 0 < layer_decay <= 1, got {decay!r}")
    if cfg_optim.get("new_layers_lr") is not None:
        raise ValueError("optim.layer_decay and optim.new_layers_lr cannot be combined: with layer-wise decay the "
                         "classifier belongs to stage 0 and already uses optim.lr")
    return float(decay)


def _check_parameter_accounting(model: nn.Module, groups: list[dict]) -> None:
    """Every trainable parameter in exactly one group, and no frozen parameter in any (raises otherwise)."""
    grouped = [id(p) for g in groups for p in g["params"]]
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if len(grouped) != len(set(grouped)):
        raise RuntimeError("optimizer parameter accounting failed: a parameter appears in more than one group")
    if set(grouped) != trainable:
        raise RuntimeError(f"optimizer parameter accounting failed: {len(trainable - set(grouped))} trainable "
                           f"parameter(s) missing, {len(set(grouped) - trainable)} frozen parameter(s) included")


def build_optimizer(model: nn.Module, cfg_optim: dict) -> torch.optim.AdamW:
    """AdamW; no weight decay on biases, norm layers, position embeddings or class tokens.

    Without ``new_layers_lr`` (absent or null) every trainable parameter uses ``lr``, in two groups (decay,
    no decay). With it, the newly initialised layers (``models.new_layer_parameters``) get that learning
    rate in two further groups; the pretrained layers keep ``lr``. Frozen parameters are left out.

    With ``layer_decay`` (DenseNet-121 only; ``models.llrd_stages``) the parameters are split into four stages
    from the top (stage 0: denseblock4, norm5, classifier) to the bottom (stage 3: stem, denseblock1,
    transition1); stage k uses ``lr * layer_decay**k``, in a decay and a no-decay group each (same no-decay rule),
    named ``llrd_stage{k}`` / ``llrd_stage{k}_no_decay``. Unknown optim keys are rejected
    (``validate_optim_config``).
    """
    layer_decay = validate_optim_config(cfg_optim)
    skip = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    if layer_decay is not None:
        weight_decay = float(cfg_optim["weight_decay"])
        groups = []
        for k, (stage, members) in enumerate(llrd_stages(model)):
            stage_lr = float(cfg_optim["lr"]) * layer_decay ** k
            trainable = [(name, p) for name, p in members if p.requires_grad]
            decay = [p for name, p in trainable if not (p.ndim <= 1 or name in skip)]
            no_decay = [p for name, p in trainable if p.ndim <= 1 or name in skip]
            groups += [{"params": decay, "weight_decay": weight_decay, "lr": stage_lr, "name": f"llrd_{stage}", "llrd_stage": k},
                       {"params": no_decay, "weight_decay": 0.0, "lr": stage_lr, "name": f"llrd_{stage}_no_decay", "llrd_stage": k}]
        groups = [g for g in groups if g["params"]]
        _check_parameter_accounting(model, groups)
        return torch.optim.AdamW(groups, lr=float(cfg_optim["lr"]), betas=tuple(cfg_optim.get("betas", (0.9, 0.999))))
    new_lr = cfg_optim.get("new_layers_lr")
    new_ids = {id(p) for p in new_layer_parameters(model)} if new_lr is not None else set()
    decay, no_decay, new_decay, new_no_decay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_wd = param.ndim <= 1 or name in skip
        if id(param) in new_ids:
            (new_no_decay if no_wd else new_decay).append(param)
        else:
            (no_decay if no_wd else decay).append(param)
    weight_decay = float(cfg_optim["weight_decay"])
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if new_lr is not None:
        if not new_decay and not new_no_decay:
            raise ValueError("optim.new_layers_lr is set, but the model has no trainable new-layer parameters")
        groups[0]["name"], groups[1]["name"] = "pretrained", "pretrained_no_decay"
        groups += [{"params": new_decay, "weight_decay": weight_decay, "lr": float(new_lr), "name": "new"},
                   {"params": new_no_decay, "weight_decay": 0.0, "lr": float(new_lr), "name": "new_no_decay"}]
        groups = [g for g in groups if g["params"]]
    return torch.optim.AdamW(groups, lr=float(cfg_optim["lr"]), betas=tuple(cfg_optim.get("betas", (0.9, 0.999))))


def group_learning_rates(optimizer) -> dict[str, float]:
    """Current LR of group 0 (``lr``) and, when present, of the new layers (``lr_new_layers``) and of every
    layer-wise decay stage (``lr_stage0`` ... ``lr_stage3``), read from the optimizer itself."""
    rates = {"lr": optimizer.param_groups[0]["lr"]}
    new = [g["lr"] for g in optimizer.param_groups if g.get("name", "").startswith("new")]
    if new:
        rates["lr_new_layers"] = new[0]
    stages: dict[int, float] = {}
    for group in optimizer.param_groups:
        if "llrd_stage" in group:
            stages.setdefault(int(group["llrd_stage"]), group["lr"])
    for k in sorted(stages):
        rates[f"lr_stage{k}"] = stages[k]
    return rates


def format_learning_rates(lrs: dict[str, float]) -> str:
    """Learning rates for the per-epoch log line (unchanged text for one-LR and new-layer runs)."""
    text = f"lr {lrs['lr']:.2e}"
    if "lr_new_layers" in lrs:
        text += f" (new layers {lrs['lr_new_layers']:.2e})"
    stages = [lrs[key] for key in sorted(k for k in lrs if k.startswith("lr_stage"))]
    if stages:
        text += " (stages " + " / ".join(f"{v:.2e}" for v in stages) + ")"
    return text


def describe_param_groups(optimizer) -> str:
    lines = []
    for i, group in enumerate(optimizer.param_groups):
        name = group.get("name", "decay" if group["weight_decay"] else "no_decay")
        lines.append(f"group {i} {name}: {len(group['params'])} tensors, "
                     f"{sum(p.numel() for p in group['params']):,} parameters, "
                     f"peak lr {group.get('initial_lr', group['lr']):.2e}, current lr {group['lr']:.2e}, "
                     f"weight decay {group['weight_decay']:g}")
    return "\n    ".join(lines)


def build_scheduler(optimizer, cfg_sched: dict, updates_per_epoch: int, epochs: int) -> LambdaLR:
    """Per-update LR multiplier: linear warmup, then cosine decay to ``min_lr_ratio``."""
    name = cfg_sched.get("name", "cosine")
    if name == "constant":
        return LambdaLR(optimizer, lambda step: 1.0)
    if name != "cosine":
        raise ValueError(f"scheduler.name must be 'cosine' or 'constant', got {name!r}")
    total = max(1, updates_per_epoch * epochs)
    warmup = min(int(float(cfg_sched.get("warmup_epochs", 1)) * updates_per_epoch), total - 1)
    min_ratio = float(cfg_sched.get("min_lr_ratio", 0.01))

    def multiplier(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, multiplier)


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler, device, use_amp, amp_dtype,
                    grad_clip: float | None, accum_steps: int, desc: str, progress: bool) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum, seen, num_batches = 0.0, 0, len(loader)
    bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True, disable=not progress)
    for step, (images, targets, _) in enumerate(bar):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
        loss = loss_fn(logits.float(), targets)  # loss in float32, on raw logits
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss ({loss.item()}) at {desc}, batch {step}")
        scaler.scale(loss / accum_steps).backward()

        if (step + 1) % accum_steps == 0 or step + 1 == num_batches:
            if grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scaler.get_scale() >= scale_before:  # GradScaler skipped no step: advance the LR schedule
                scheduler.step()

        loss_sum += loss.item() * images.shape[0]
        seen += images.shape[0]
        if progress and step % 20 == 0:
            bar.set_postfix(loss=f"{loss_sum / seen:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")
    return loss_sum / seen


def _create_run_dir(cfg: dict) -> Path:
    tag = "_clahe" if clahe_settings(cfg.get("preprocessing")) is not None else ""  # keep experiments apart
    name = cfg["experiment"]["name"] or (
        f"{cfg['model']['name']}_{cfg['loss']['name']}{tag}_{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir = Path(cfg["experiment"]["output_dir"]) / name
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} already exists; continue it with --resume or choose another --run-name")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _history_row(epoch: int, lrs: dict, train_loss: float, val: Predictions, metrics: dict, seconds: float) -> dict:
    row = {"epoch": epoch, **lrs, "train_loss": train_loss, "val_loss": val.loss, "val_bce": val.bce,
           "val_macro_auroc": metrics["macro"]["auroc"], "val_macro_ap": metrics["macro"]["ap"]}
    for name in LABELS:
        row[f"val_auroc_{name}"] = metrics["per_label"][name]["auroc"]
    for name in LABELS:
        row[f"val_ap_{name}"] = metrics["per_label"][name]["ap"]
    row["seconds"] = round(seconds, 1)
    return row


def fit(cfg: dict, run_dir: str | Path | None = None, finalize_only: bool = False) -> Path:
    """Train (or resume, when ``run_dir`` holds a last.pt) and finalise a run. Returns the run folder."""
    run_dir = Path(run_dir) if run_dir is not None else _create_run_dir(cfg)
    resuming = (run_dir / "last.pt").is_file()
    setup_logging(run_dir / "train.log")
    save_config(cfg, run_dir / "config.yaml")
    seed_everything(int(cfg["experiment"]["seed"]), bool(cfg["train"]["deterministic"]))

    device = resolve_device(cfg["train"]["device"])
    use_amp, amp_dtype = amp_settings(device, bool(cfg["train"]["amp"]), cfg["train"]["amp_dtype"])
    log.info("run folder: %s", run_dir)
    log.info("torch %s | device %s | AMP %s", torch.__version__, describe_device(device),
             str(amp_dtype).replace("torch.", "") if use_amp else "off")

    # ---- data (train + validation only; test patient IDs are read for the leakage check) ----
    cfg_data, seed = cfg["data"], int(cfg["experiment"]["seed"])
    tables = read_split_tables(cfg_data, ["train", "validation"])
    if cfg_data.get("validate_on_start", True) and not finalize_only:
        test_patients = read_split_table(cfg_data["root"], "test", cfg_data["image_col"],
                                         cfg_data.get("patient_col"))["patient_id"].dropna()
        report = validate_tables(tables, image_check=cfg_data.get("image_check", "header"),
                                 image_size=int(cfg_data["image_size"]),
                                 expected_counts=cfg_data.get("expected_counts"),
                                 reference_patients={"test": set(test_patients)})
        log.info("dataset validation:\n%s", report.summary())
        save_json(report.to_dict(), run_dir / "data_validation.json")
        report.raise_if_errors()
    train_table = limit_table(tables["train"], cfg_data.get("train_limit"), seed)
    val_table = limit_table(tables["validation"], cfg_data.get("val_limit"), seed)
    if len(train_table) < len(tables["train"]) or len(val_table) < len(tables["validation"]):
        log.warning("using SUBSETS: %d/%d train and %d/%d validation images (quick-run mode)",
                    len(train_table), len(tables["train"]), len(val_table), len(tables["validation"]))
    cfg_pre = cfg.get("preprocessing")  # optional CLAHE experiment; absent or disabled = baseline
    train_ds = build_dataset(train_table, cfg_data, train=True, cfg_preprocessing=cfg_pre)
    val_ds = build_dataset(val_table, cfg_data, train=False, cfg_preprocessing=cfg_pre)
    train_loader = build_dataloader(train_ds, cfg_data, train=True, seed=seed, device_type=device.type)
    val_loader = build_dataloader(val_ds, cfg_data, train=False, seed=seed, device_type=device.type)
    log.info("preprocessing: %s", preprocessing_summary(cfg_pre))
    log.info("train %d images (%d batches of %d), validation %d images",
             len(train_ds), len(train_loader), train_loader.batch_size, len(val_ds))

    # ---- model, loss, optimisation ----
    model = build_model(cfg["model"], num_classes=len(LABELS), image_size=int(cfg_data["image_size"])).to(device)
    total, trainable = count_parameters(model)
    log.info("model %s (%s): %.2fM parameters (%.2fM trainable), pretrained=%s", cfg["model"]["name"],
             type(model).__name__, total / 1e6, trainable / 1e6, cfg["model"]["pretrained"])
    loss_fn = build_loss(cfg["loss"], train_ds.targets).to(device)
    if cfg["loss"]["name"] == "weighted_bce":
        log.info("pos_weight (train split): %s",
                 dict(zip(LABELS, np.round(loss_fn.pos_weight.cpu().numpy(), 3).tolist())))
    log.info("loss %s", cfg["loss"]["name"])

    tcfg = cfg["train"]
    epochs, accum = int(tcfg["epochs"]), max(1, int(tcfg["grad_accum_steps"]))
    updates_per_epoch = math.ceil(len(train_loader) / accum)
    optimizer = build_optimizer(model, cfg["optim"])
    scheduler = build_scheduler(optimizer, cfg["scheduler"], updates_per_epoch, epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp and amp_dtype == torch.float16)

    start_epoch, best_metric, best_epoch, patience = 1, -math.inf, 0, 0
    history_path = run_dir / "history.csv"
    if resuming:
        state = load_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, scaler, map_location=device)
        start_epoch, best_metric = state["epoch"] + 1, state["best_metric"]
        best_epoch, patience = state["best_epoch"], state["patience"]
        if history_path.is_file():  # drop rows from an epoch that finished after the last checkpoint
            history = pd.read_csv(history_path)
            history[history["epoch"] <= state["epoch"]].to_csv(history_path, index=False)
        log.info("resumed from last.pt after epoch %d (best val macro AUROC %.4f at epoch %d)",
                 state["epoch"], best_metric, best_epoch)
    if cfg["optim"].get("layer_decay") is not None:
        lr_mode = f"layer-wise learning-rate decay {cfg['optim']['layer_decay']:g} over 4 stages (stage 0 = top)"
    elif cfg["optim"].get("new_layers_lr") is not None:
        lr_mode = "separate learning rate for new layers"
    else:
        lr_mode = "one learning rate for all layers"
    log.info("optimizer AdamW, %s:\n    %s", lr_mode, describe_param_groups(optimizer))

    # ---- epoch loop ----
    es_patience, min_delta = int(tcfg["early_stopping_patience"]), float(tcfg["min_delta"])
    grad_clip = float(tcfg["grad_clip_norm"]) if tcfg.get("grad_clip_norm") else None
    stop = finalize_only or start_epoch > epochs or patience >= es_patience
    epoch = start_epoch
    while not stop:
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler, scaler, device,
                                     use_amp, amp_dtype, grad_clip, accum, f"epoch {epoch}/{epochs}",
                                     bool(tcfg["progress_bar"]))
        val = predict(model, val_loader, device, use_amp, amp_dtype, loss_fn)
        metrics = compute_metrics(val.targets, val.probs)
        monitor = metrics["macro"]["auroc"]
        improved = np.isfinite(monitor) and monitor > best_metric + min_delta
        if improved:
            best_metric, best_epoch, patience = monitor, epoch, 0
        else:
            patience += 1

        lrs = group_learning_rates(optimizer)
        row = _history_row(epoch, lrs, train_loss, val, metrics, time.time() - t0)
        pd.DataFrame([row]).to_csv(history_path, mode="a", header=not history_path.is_file(), index=False)
        common = dict(model_name=cfg["model"]["name"], labels=LABELS, config=cfg, epoch=epoch,
                      best_metric=best_metric, best_epoch=best_epoch, patience=patience)
        save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, scaler, **common)
        if improved:
            save_checkpoint(run_dir / "best.pt", model, val_macro_auroc=monitor, **common)

        per_label = " ".join(f"{n[:5]} {metrics['per_label'][n]['auroc']:.3f}" for n in LABELS)
        lr_text = format_learning_rates(lrs)
        log.info("epoch %d/%d | train loss %.4f | val loss %.4f | val macro AUROC %.4f%s | macro AP %.4f | "
                 "%s | %.0fs\n    val AUROC: %s", epoch, epochs, train_loss, val.loss, monitor,
                 " (best)" if improved else f" (best {best_metric:.4f} @ {best_epoch})", metrics["macro"]["ap"],
                 lr_text, row["seconds"], per_label)
        if patience >= es_patience:
            log.info("early stopping: no val macro AUROC gain > %.4f for %d epochs", min_delta, es_patience)
        stop = patience >= es_patience or epoch >= epochs
        epoch += 1

    finalize(run_dir, cfg, model, val_loader, val_table, device, use_amp, amp_dtype, loss_fn)
    return run_dir


def finalize(run_dir: Path, cfg: dict, model: nn.Module, val_loader, val_table: pd.DataFrame,
             device: torch.device, use_amp: bool, amp_dtype: torch.dtype, loss_fn: nn.Module) -> None:
    """Re-score best.pt on validation, tune and freeze per-finding thresholds, export reports and plots."""
    best_path = run_dir / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"{best_path} not found: no epoch has finished yet")
    state = load_checkpoint(best_path, model, map_location=device)
    val = predict(model, val_loader, device, use_amp, amp_dtype, loss_fn)
    method = cfg["evaluation"]["threshold_method"]
    thresholds = tune_thresholds(val.targets, val.probs, method)
    save_json({
        "labels": LABELS,
        "method": method,
        "thresholds": dict(zip(LABELS, thresholds.tolist())),
        "tuned_on": "validation",
        "n_validation_images": int(len(val.targets)),
        "checkpoint": "best.pt",
        "checkpoint_sha256": file_sha256(best_path),
        "best_epoch": int(state["epoch"]),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, run_dir / "thresholds.json")

    title = cfg["model"]["name"].upper()
    report = write_split_report(run_dir, "validation", val, val_table, thresholds, title)
    history_path = run_dir / "history.csv"
    if history_path.is_file():
        plot_training_curves(pd.read_csv(history_path), run_dir / "plots" / "training_curves.png",
                             f"{title} training ({cfg['loss']['name']})")
    log.info("best epoch %d | validation results with thresholds tuned on validation (%s):\n%s",
             state["epoch"], method, format_report(report))
    log.info("frozen: best.pt + thresholds.json. Test evaluation: python evaluate.py --run-dir \"%s\"", run_dir)
