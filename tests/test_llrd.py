"""Layer-wise learning-rate decay (``optim.layer_decay``) for DenseNet-121, and optim-config validation.

Covers: unchanged behaviour without layer_decay; the four stages and eight groups; parameter accounting; the
scheduler keeping the stage ratios at every step; checkpoint/resume; configuration validation. CPU only, no real
images (the end-to-end test uses synthetic splits in a temporary folder; the real baseline checkpoint and config
files are only read).

    python -m pytest -q tests/test_llrd.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

import models as models_module
from data.dataset import LABELS
from models import build_model, llrd_stages
from training.checkpoint import load_checkpoint, save_checkpoint
from training.train import (_check_parameter_accounting, build_optimizer, build_scheduler, format_learning_rates,
                            group_learning_rates, validate_optim_config)
from utils.config import load_config
from utils.io_utils import setup_logging

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "configs" / "default.yaml"
BASELINE_RUN = PROJECT / "outputs" / "cnn_bce_20261026-171105"
BASE = {"lr": 1e-4, "weight_decay": 0.05, "betas": [0.9, 0.999]}
LLRD = {**BASE, "layer_decay": 0.8}
SCHED = {"name": "cosine", "warmup_epochs": 2, "min_lr_ratio": 0.01}
STAGE_NAMES = ["stage0", "stage1", "stage2", "stage3"]
# from the real model (outputs/comparison_llrd/analysis): tensors, parameters, decay parameters, no-decay parameters
STAGE_COUNTS = {0: (100, 2_165_253, 2_135_040, 30_213), 1: (147, 3_364_096, 3_325_952, 38_144),
                2: (75, 1_051_776, 1_040_384, 11_392), 3: (42, 371_584, 367_680, 3_904)}
GROUP_NAMES = [n for s in STAGE_NAMES for n in (f"llrd_{s}", f"llrd_{s}_no_decay")]


def reference_build_optimizer(model: nn.Module, cfg_optim: dict) -> torch.optim.AdamW:
    """``build_optimizer`` exactly as it was before layer-wise decay or new-layer LRs existed (2026-10-26)."""
    skip = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 or name in skip else decay).append(param)
    groups = [{"params": decay, "weight_decay": float(cfg_optim["weight_decay"])}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=float(cfg_optim["lr"]), betas=tuple(cfg_optim.get("betas", (0.9, 0.999))))


def expected_multiplier(step: int, updates: int = 501, epochs: int = 30, warmup_epochs: float = 2, min_ratio: float = 0.01) -> float:
    total, warmup = updates * epochs, min(int(warmup_epochs * updates), updates * epochs - 1)
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def cnn(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return build_model({"name": "cnn", "pretrained": False})


@pytest.fixture(scope="module")
def model() -> nn.Module:
    return cnn()


# --------------------------------------------------------------------------- A. baseline compatibility
@pytest.mark.parametrize("name", ["cnn", "vit", "hybrid"])
@pytest.mark.parametrize("extra", [{}, {"layer_decay": None}], ids=["absent", "null"])
def test_without_layer_decay_the_optimizer_is_the_original_one(name, extra):
    torch.manual_seed(0)
    m = build_model({"name": name, "pretrained": False})
    assert build_optimizer(m, {**BASE, **extra}).state_dict() == reference_build_optimizer(m, BASE).state_dict()


def test_saved_baseline_config_still_builds_the_original_two_groups(model):
    cfg = load_config(BASELINE_RUN / "config.yaml")
    assert validate_optim_config(cfg["optim"]) is None
    opt = build_optimizer(model, cfg["optim"])
    assert [len(g["params"]) for g in opt.param_groups] == [121, 243]
    assert [sum(p.numel() for p in g["params"]) for g in opt.param_groups] == [6_869_056, 83_653]
    assert [(g["lr"], g["weight_decay"]) for g in opt.param_groups] == [(1e-4, 0.05), (1e-4, 0.0)]
    assert all("name" not in g and "llrd_stage" not in g for g in opt.param_groups)
    assert group_learning_rates(opt) == {"lr": 1e-4}  # history.csv keeps exactly the baseline columns


def test_baseline_schedule_is_unchanged(model):
    opt = build_optimizer(model, BASE)
    sched = build_scheduler(opt, SCHED, 501, 30)
    for step in range(501 * 30 + 1):
        assert all(math.isclose(g["lr"], 1e-4 * expected_multiplier(step), rel_tol=1e-12) for g in opt.param_groups)
        opt.step()
        sched.step()


def test_log_line_text_is_unchanged_for_existing_layouts():
    assert format_learning_rates({"lr": 1e-4}) == "lr 1.00e-04"
    assert format_learning_rates({"lr": 3e-5, "lr_new_layers": 1e-4}) == "lr 3.00e-05 (new layers 1.00e-04)"
    assert format_learning_rates({"lr": 1e-4, "lr_stage0": 1e-4, "lr_stage1": 8e-5, "lr_stage2": 6.4e-5, "lr_stage3": 5.12e-5}) \
        == "lr 1.00e-04 (stages 1.00e-04 / 8.00e-05 / 6.40e-05 / 5.12e-05)"


@pytest.mark.skipif(not (BASELINE_RUN / "best.pt").is_file(),
                    reason="the baseline checkpoint (best.pt) is not distributed with the repository")
def test_baseline_best_checkpoint_still_loads_for_inference():
    cfg = load_config(BASELINE_RUN / "config.yaml")
    m = build_model({**cfg["model"], "pretrained": False}, num_classes=5, image_size=224)
    state = load_checkpoint(BASELINE_RUN / "best.pt", m)
    assert state["epoch"] == 5 and state["optimizer"] is None
    m.eval()
    with torch.no_grad():
        assert m(torch.randn(2, 1, 224, 224)).shape == (2, 5)


# --------------------------------------------------------------------------- B. LLRD correctness
def test_four_stages_follow_the_densenet_modules(model):
    stages = llrd_stages(model)
    assert [s for s, _ in stages] == STAGE_NAMES
    for k, (_, members) in enumerate(stages):
        assert (len(members), sum(p.numel() for _, p in members)) == STAGE_COUNTS[k][:2]
    stage_of = {name: k for k, (_, members) in enumerate(stages) for name, _ in members}
    expected = {"features.conv0.weight": 3, "features.norm0.weight": 3, "features.denseblock1.denselayer1.conv1.weight": 3,
                "features.transition1.conv.weight": 3, "features.denseblock2.denselayer12.norm2.bias": 2,
                "features.transition2.norm.weight": 2, "features.denseblock3.denselayer24.conv2.weight": 1,
                "features.transition3.conv.weight": 1, "features.denseblock4.denselayer1.norm1.weight": 0,
                "features.norm5.weight": 0, "features.norm5.bias": 0, "classifier.weight": 0, "classifier.bias": 0}
    assert {n: stage_of[n] for n in expected} == expected
    assert sorted(stage_of) == sorted(n for n, _ in model.named_parameters())  # every parameter, exactly once
    assert sum(STAGE_COUNTS[k][1] for k in STAGE_COUNTS) == sum(p.numel() for p in model.parameters()) == 6_952_709


def test_eight_groups_with_the_intended_learning_rates_and_defaults(model):
    opt, ref = build_optimizer(model, LLRD), build_optimizer(model, BASE)
    assert [g["name"] for g in opt.param_groups] == GROUP_NAMES
    assert [g["llrd_stage"] for g in opt.param_groups] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert [g["lr"] for g in opt.param_groups] == [1e-4 * 0.8 ** k for k in (0, 0, 1, 1, 2, 2, 3, 3)]
    assert [g["lr"] for g in opt.param_groups[::2]] == pytest.approx([1e-4, 8e-5, 6.4e-5, 5.12e-5], rel=1e-12)
    assert [g["weight_decay"] for g in opt.param_groups] == [0.05, 0.0] * 4
    keep = ("betas", "eps", "amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused")
    assert all({k: g.get(k) for k in keep} == {k: ref.param_groups[0].get(k) for k in keep} for g in opt.param_groups)


def test_every_trainable_parameter_exactly_once_with_the_original_decay_rule(model):
    opt = build_optimizer(model, LLRD)
    names = {id(p): n for n, p in model.named_parameters()}
    grouped = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(grouped) == len(set(grouped)) == 364 and set(grouped) == {id(p) for p in model.parameters()}
    for k in range(4):
        dec, nod = opt.param_groups[2 * k]["params"], opt.param_groups[2 * k + 1]["params"]
        assert (sum(p.numel() for p in dec), sum(p.numel() for p in nod)) == STAGE_COUNTS[k][2:]
        assert all(p.ndim > 1 for p in dec) and all(p.ndim <= 1 for p in nod)
    where = {names[id(p)]: g["name"] for g in opt.param_groups for p in g["params"]}
    bn = [f"{n}.{w}" for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d) for w in ("weight", "bias")]
    assert len(bn) == 121 * 2 and all(where[n].endswith("_no_decay") for n in bn)  # every BatchNorm affine parameter
    assert where["classifier.weight"] == "llrd_stage0" and where["classifier.bias"] == "llrd_stage0_no_decay"
    assert where["features.norm5.weight"] == "llrd_stage0_no_decay" and where["features.conv0.weight"] == "llrd_stage3"
    assert sum(p.numel() for g in opt.param_groups[0::2] for p in g["params"]) == 6_869_056  # = baseline decay group
    assert sum(p.numel() for g in opt.param_groups[1::2] for p in g["params"]) == 83_653  # = baseline no-decay group


def test_frozen_parameters_are_left_out_and_empty_groups_dropped():
    m = cnn()
    frozen = [p for n, p in m.named_parameters() if n.startswith(("features.conv0.", "features.denseblock1.denselayer1."))]
    for p in frozen:
        p.requires_grad_(False)
    opt = build_optimizer(m, LLRD)
    grouped = {id(p) for g in opt.param_groups for p in g["params"]}
    assert not grouped & {id(p) for p in frozen} and grouped == {id(p) for p in m.parameters() if p.requires_grad}
    assert len(opt.param_groups) == 8
    for _, members in llrd_stages(m)[3:]:  # freeze all of stage 3
        for _, p in members:
            p.requires_grad_(False)
    opt = build_optimizer(m, LLRD)
    assert [g["name"] for g in opt.param_groups] == GROUP_NAMES[:6]
    assert list(group_learning_rates(opt)) == ["lr", "lr_stage0", "lr_stage1", "lr_stage2"]


def test_parameter_accounting_failures_raise_immediately(model, monkeypatch):
    missing = tuple((s, tuple(x for x in p if x != "features.norm5.")) for s, p in models_module.LLRD_STAGES_DENSENET)
    monkeypatch.setattr(models_module, "LLRD_STAGES_DENSENET", missing)
    with pytest.raises(ValueError, match="matches 0 stages"):
        build_optimizer(model, LLRD)
    overlap = (("stage0", ("features.", "classifier.")),) + models_module.LLRD_STAGES_DENSENET[1:]
    monkeypatch.setattr(models_module, "LLRD_STAGES_DENSENET", overlap)
    with pytest.raises(ValueError, match="matches 2 stages"):
        build_optimizer(model, LLRD)
    params = list(model.parameters())
    with pytest.raises(RuntimeError, match="more than one group"):
        _check_parameter_accounting(model, [{"params": params}, {"params": params[:1]}])
    with pytest.raises(RuntimeError, match="1 trainable parameter"):
        _check_parameter_accounting(model, [{"params": params[1:]}])


@pytest.mark.parametrize("name", ["vit", "hybrid"])
def test_layer_decay_is_rejected_for_other_models(name):
    torch.manual_seed(0)
    with pytest.raises(TypeError, match="only defined for the DenseNet-121"):
        build_optimizer(build_model({"name": name, "pretrained": False}), LLRD)


# --------------------------------------------------------------------------- C. scheduler
def test_scheduler_keeps_the_stage_ratios_at_every_step(model):
    opt = build_optimizer(model, LLRD)
    sched = build_scheduler(opt, SCHED, 501, 30)
    peaks = [1e-4 * 0.8 ** g["llrd_stage"] for g in opt.param_groups]
    milestones = {0: 1 / 1002, 1001: 1.0, 1002: 1.0, 8016: 0.505, 15030: 0.01}  # warmup start/end, mid-cosine, floor
    seen = {}
    for step in range(501 * 30 + 1):
        mult = expected_multiplier(step)
        assert all(math.isclose(g["lr"], peak * mult, rel_tol=1e-12) for g, peak in zip(opt.param_groups, peaks))
        rates = group_learning_rates(opt)
        assert [rates[f"lr_stage{k}"] / rates["lr_stage0"] for k in range(4)] == pytest.approx([1, 0.8, 0.64, 0.512], rel=1e-12)
        if step in milestones:
            seen[step] = mult
        if step < 501 * 30:
            opt.step()
            sched.step()
    assert seen == pytest.approx(milestones, rel=1e-12)
    assert [g["lr"] for g in opt.param_groups[::2]] == pytest.approx([1e-6, 8e-7, 6.4e-7, 5.12e-7], rel=1e-12)  # floor
    assert [g["initial_lr"] for g in opt.param_groups] == pytest.approx(peaks, rel=1e-15)
    assert sched.base_lrs == pytest.approx(peaks, rel=1e-15)


# --------------------------------------------------------------------------- D. checkpoint and resume
def _train_steps(m, opt, sched, n, seed):
    torch.manual_seed(seed)
    m.train()
    for _ in range(n):
        x, y = torch.randn(2, 1, 64, 64), torch.randint(0, 2, (2, 5)).float()
        loss = nn.BCEWithLogitsLoss()(m(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()


def test_llrd_checkpoint_save_load_and_resume(tmp_path):
    m = cnn(1)
    opt, sched, scaler = build_optimizer(m, LLRD), None, torch.amp.GradScaler("cpu", enabled=False)
    sched = build_scheduler(opt, SCHED, 4, 3)
    _train_steps(m, opt, sched, 3, seed=2)
    save_checkpoint(tmp_path / "last.pt", m, opt, sched, scaler, epoch=1, best_metric=0.5, best_epoch=1, patience=0)

    m2 = cnn(9)
    opt2 = build_optimizer(m2, LLRD)
    sched2 = build_scheduler(opt2, SCHED, 4, 3)
    state = load_checkpoint(tmp_path / "last.pt", m2, opt2, sched2, scaler)
    assert state["epoch"] == 1
    assert opt2.state_dict()["param_groups"] == opt.state_dict()["param_groups"]
    assert [g["name"] for g in opt2.param_groups] == GROUP_NAMES
    assert all(int(s["step"]) == 3 for s in opt2.state_dict()["state"].values())
    assert sched2.last_epoch == sched.last_epoch == 3 and sched2.base_lrs == sched.base_lrs
    assert group_learning_rates(opt2) == group_learning_rates(opt)
    for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)
    _train_steps(m, opt, sched, 5, seed=3)  # continue both: identical learning rates and ratios
    _train_steps(m2, opt2, sched2, 5, seed=3)
    assert [g["lr"] for g in opt2.param_groups] == [g["lr"] for g in opt.param_groups]
    rates = group_learning_rates(opt2)
    assert [rates[f"lr_stage{k}"] / rates["lr_stage0"] for k in range(4)] == pytest.approx([1, 0.8, 0.64, 0.512], rel=1e-12)


def test_mismatched_optimizer_layouts_cannot_be_resumed(tmp_path):
    m = cnn()
    base_opt, llrd_opt = build_optimizer(m, BASE), build_optimizer(m, LLRD)
    with pytest.raises(ValueError, match="different number of parameter groups"):
        build_optimizer(m, LLRD).load_state_dict(base_opt.state_dict())
    with pytest.raises(ValueError, match="different number of parameter groups"):
        build_optimizer(m, BASE).load_state_dict(llrd_opt.state_dict())


def test_llrd_best_checkpoint_loads_in_the_existing_inference_path(tmp_path):
    m = cnn(4)
    save_checkpoint(tmp_path / "best.pt", m, model_name="cnn", epoch=1, val_macro_auroc=0.5)
    cfg = load_config(BASELINE_RUN / "config.yaml")
    plain = build_model({**cfg["model"], "pretrained": False}, num_classes=5, image_size=224)
    load_checkpoint(tmp_path / "best.pt", plain)  # strict load into the unchanged model definition
    m.eval(), plain.eval()
    x = torch.randn(2, 1, 224, 224)
    with torch.no_grad():
        assert torch.equal(m(x), plain(x))


def _write_split(root: Path, split: str, n: int, first_patient: int, seed: int) -> None:
    images = root / split / "images"
    images.mkdir(parents=True)
    rng, rows = np.random.default_rng(seed), []
    for i in range(n):
        name = f"{first_patient + i // 2:08d}_{i:03d}.png"
        Image.fromarray(rng.integers(0, 256, (64, 64), dtype=np.uint8)).save(images / name)
        rows.append([name, first_patient + i // 2, *[(i // (k + 1)) % 2 for k in range(5)]])
    pd.DataFrame(rows, columns=["Image Index", "Patient ID", *LABELS]).to_csv(root / split / "labels.csv", index=False)


def test_end_to_end_llrd_run_logs_stage_lrs_and_resumes(tmp_path, monkeypatch):
    import training.train as train_module

    root = tmp_path / "data"  # synthetic splits only; the real dataset is never touched
    for seed, (split, n, first) in enumerate([("train", 16, 1), ("validation", 8, 100), ("test", 8, 200)]):
        _write_split(root, split, n, first, seed)

    def config(name: str) -> dict:
        cfg = load_config(CONFIG, [f"data.root={root}", f"experiment.output_dir={tmp_path / 'outputs'}",
                                   f"experiment.name={name}", "data.num_workers=0", "data.batch_size=4",
                                   "data.eval_batch_size=8", "data.image_size=64", "data.expected_counts=null",
                                   "model.pretrained=false", "train.device=cpu", "train.progress_bar=false",
                                   "train.epochs=3", "scheduler.warmup_epochs=1"])
        cfg["optim"]["lr"], cfg["optim"]["layer_decay"] = 1e-4, 0.8  # not a default.yaml key: set directly
        return cfg

    try:
        reference = train_module.fit(config("uninterrupted"))
        hist = pd.read_csv(reference / "history.csv")
        assert list(hist.columns[:6]) == ["epoch", "lr", "lr_stage0", "lr_stage1", "lr_stage2", "lr_stage3"]
        for k, f in enumerate([1, 0.8, 0.64, 0.512]):
            assert (hist[f"lr_stage{k}"] / hist["lr_stage0"]).tolist() == pytest.approx([f] * 3, rel=1e-9)
        assert hist["lr"].tolist() == hist["lr_stage0"].tolist()

        original, calls = train_module.train_one_epoch, {"n": 0}

        def crash_in_epoch_2(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt
            return original(*args, **kwargs)

        monkeypatch.setattr(train_module, "train_one_epoch", crash_in_epoch_2)
        with pytest.raises(KeyboardInterrupt):
            train_module.fit(config("interrupted"))
        monkeypatch.setattr(train_module, "train_one_epoch", original)
        run_dir = tmp_path / "outputs" / "interrupted"
        saved = load_config(run_dir / "config.yaml")
        assert saved["optim"]["layer_decay"] == 0.8
        train_module.fit(saved, run_dir=run_dir)  # resume from last.pt with the run's own config

        resumed = pd.read_csv(run_dir / "history.csv")
        assert resumed["epoch"].tolist() == [1, 2, 3]
        for column in ("lr", "lr_stage0", "lr_stage1", "lr_stage2", "lr_stage3"):
            assert resumed[column].tolist() == pytest.approx(hist[column].tolist(), rel=1e-12)
        state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        assert [g["name"] for g in state["optimizer"]["param_groups"]] == GROUP_NAMES
        assert state["scheduler"]["base_lrs"] == pytest.approx([1e-4 * 0.8 ** k for k in (0, 0, 1, 1, 2, 2, 3, 3)], rel=1e-15)
        log = (run_dir / "train.log").read_text(encoding="utf-8")
        assert "layer-wise learning-rate decay 0.8 over 4 stages" in log and "resumed from last.pt after epoch 1" in log
        assert "group 0 llrd_stage0:" in log and "group 7 llrd_stage3_no_decay:" in log and "(stages " in log
        plain = build_model({"name": "cnn", "pretrained": False}, num_classes=5, image_size=64)
        load_checkpoint(run_dir / "best.pt", plain)  # the selected checkpoint loads into the unchanged model
    finally:
        setup_logging(None)


# --------------------------------------------------------------------------- E. configuration validation
@pytest.mark.parametrize("decay", [0.8, 1.0, 1, 0.5, 1e-3])
def test_valid_layer_decay_values(model, decay):
    assert validate_optim_config({**BASE, "layer_decay": decay}) == float(decay)
    assert len(build_optimizer(model, {**BASE, "layer_decay": decay}).param_groups) == 8


@pytest.mark.parametrize("cfg", [BASE, {**BASE, "layer_decay": None}, {**BASE, "layer_decay": None, "new_layers_lr": None}])
def test_missing_or_null_layer_decay_means_the_baseline(cfg):
    assert validate_optim_config(cfg) is None


@pytest.mark.parametrize("decay", [0, 0.0, -0.5, 1.5, 2, float("nan"), float("inf"), "0.8", True, [0.8]])
def test_invalid_layer_decay_values_are_rejected(decay):
    with pytest.raises(ValueError, match="0 < layer_decay <= 1"):
        validate_optim_config({**BASE, "layer_decay": decay})


def test_layer_decay_and_new_layers_lr_cannot_be_combined(model):
    with pytest.raises(ValueError, match="cannot be combined"):
        build_optimizer(model, {**LLRD, "new_layers_lr": 1e-4})
    assert len(build_optimizer(model, {**LLRD, "new_layers_lr": None}).param_groups) == 8


@pytest.mark.parametrize("key", ["layer_decy", "eps", "momentum", "lr_decay"])
def test_unknown_optim_keys_are_rejected(model, key):
    with pytest.raises(ValueError, match="unknown optim config key"):
        build_optimizer(model, {**LLRD, key: 0.8})


@pytest.mark.parametrize("cfg, message", [(None, "must be a mapping"), ([1e-4], "must be a mapping"), ("lr", "must be a mapping"),
                                          ({"weight_decay": 0.05}, r"missing required key\(s\) \['lr'\]"),
                                          ({"lr": 1e-4}, r"missing required key\(s\) \['weight_decay'\]")])
def test_malformed_optim_sections_are_rejected(cfg, message):
    with pytest.raises(ValueError, match=message):
        validate_optim_config(cfg)


def test_every_existing_config_still_validates():
    files = sorted(list((PROJECT / "configs").rglob("*.yaml")) + list((PROJECT / "outputs").glob("*/config.yaml")))
    assert len(files) >= 20  # configs shipped in this repository (the original workspace also held every run folder)
    for f in files:
        cfg = load_config(f)
        decay = validate_optim_config(cfg["optim"])
        assert decay == (0.8 if "llrd" in f.parent.name else None), f
