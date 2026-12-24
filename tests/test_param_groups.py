"""Optional optimizer parameter groups (``optim.new_layers_lr``): pretrained versus newly initialised layers.

    python -m pytest -q tests/test_param_groups.py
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

from data.dataset import LABELS
from models import build_model, new_layer_parameters
from training.checkpoint import load_checkpoint, save_checkpoint
from training.train import build_optimizer, build_scheduler, group_learning_rates
from utils.config import load_config
from utils.io_utils import setup_logging

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "configs" / "default.yaml"
OPTIM = {"lr": 3e-5, "weight_decay": 0.05, "betas": [0.9, 0.999]}
SCHED = {"name": "cosine", "warmup_epochs": 2, "min_lr_ratio": 0.01}
NEW_PREFIXES = {"cnn": ("classifier.",), "vit": ("head.",), "hybrid": ("token_proj.", "encoder.", "norm.", "head.")}
BASELINE_RUNS = ["cnn_bce_20261026-171105", "vit_bce_20261026-173948", "hybrid_bce_20261026-181516"]
TRIALS = {"C1": ("cnn", 3e-5, 1e-4), "C2": ("cnn", 1e-5, 1e-4), "C3": ("cnn", 3e-5, 3e-5),
          "V1": ("vit", 2e-5, 5e-5), "V2": ("vit", 1e-5, 5e-5), "V3": ("vit", 2e-5, 2e-5)}


def reference_build_optimizer(model: nn.Module, cfg_optim: dict) -> torch.optim.AdamW:
    """``build_optimizer`` exactly as it was before ``new_layers_lr`` existed (training/train.py, 2026-10-26)."""
    skip = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 or name in skip else decay).append(param)
    groups = [{"params": decay, "weight_decay": float(cfg_optim["weight_decay"])},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=float(cfg_optim["lr"]), betas=tuple(cfg_optim.get("betas", (0.9, 0.999))))


def expected_multiplier(step: int, updates: int, epochs: int, warmup_epochs: float, min_ratio: float) -> float:
    total = updates * epochs
    warmup = min(int(warmup_epochs * updates), total - 1)
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@pytest.fixture(scope="module")
def models() -> dict[str, nn.Module]:
    torch.manual_seed(0)
    return {name: build_model({"name": name, "pretrained": False}) for name in ("cnn", "vit", "hybrid")}


# --------------------------------------------------------------------------- 1. unchanged default behaviour
@pytest.mark.parametrize("name", ["cnn", "vit", "hybrid"])
@pytest.mark.parametrize("extra", [{}, {"new_layers_lr": None}], ids=["absent", "null"])
def test_absent_or_null_new_layers_lr_gives_the_original_optimizer(models, name, extra):
    model = models[name]
    new, ref = build_optimizer(model, {**OPTIM, **extra}), reference_build_optimizer(model, OPTIM)
    assert len(new.param_groups) == len(ref.param_groups) == 2
    for g_new, g_ref in zip(new.param_groups, ref.param_groups):
        assert [id(p) for p in g_new["params"]] == [id(p) for p in g_ref["params"]]  # same tensors, same order
    assert new.state_dict() == ref.state_dict()  # every hyperparameter of every group identical
    assert group_learning_rates(new) == {"lr": OPTIM["lr"]}


# --------------------------------------------------------------------------- 2. which parameters are new
@pytest.mark.parametrize("name", ["cnn", "vit", "hybrid"])
def test_new_layer_parameters_are_exactly_the_randomly_initialised_layers(models, name):
    model = models[name]
    names = {id(p): n for n, p in model.named_parameters()}
    new = {names[id(p)] for p in new_layer_parameters(model)}
    assert new and new == {n for n in names.values() if n.startswith(NEW_PREFIXES[name])}
    if name == "cnn":
        assert new == {"classifier.weight", "classifier.bias"}
    elif name == "vit":
        assert new == {"head.weight", "head.bias"}
    else:  # the DenseNet trunk and its reused transition-3 BatchNorm are pretrained
        assert not any(n.startswith(("backbone.", "feature_norm.")) for n in new)


def test_unknown_model_types_are_rejected():
    with pytest.raises(TypeError):
        new_layer_parameters(nn.Linear(4, 2))


# --------------------------------------------------------------------------- 3-4. coverage, rates, weight decay
@pytest.mark.parametrize("name", ["cnn", "vit", "hybrid"])
def test_separate_groups_cover_every_trainable_parameter_once_with_the_right_rates(models, name):
    model = models[name]
    opt = build_optimizer(model, {**OPTIM, "new_layers_lr": 1e-4})
    assert [g["name"] for g in opt.param_groups] == ["pretrained", "pretrained_no_decay", "new", "new_no_decay"]

    grouped = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(grouped) == len(set(grouped))  # no parameter twice
    assert set(grouped) == {id(p) for p in model.parameters() if p.requires_grad}  # none missing

    skip = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    new_ids = {id(p) for p in new_layer_parameters(model)}
    names = {id(p): n for n, p in model.named_parameters()}
    for g in opt.param_groups:
        is_new = g["name"].startswith("new")
        assert g["lr"] == (1e-4 if is_new else 3e-5) and g["betas"] == (0.9, 0.999)
        for p in g["params"]:
            assert (id(p) in new_ids) == is_new
            assert g["weight_decay"] == (0.0 if p.ndim <= 1 or names[id(p)] in skip else 0.05)

    # The split into decay / no decay is the one the original optimizer makes.
    ref = reference_build_optimizer(model, OPTIM)
    decayed = {id(p) for g in opt.param_groups if g["weight_decay"] > 0 for p in g["params"]}
    assert decayed == {id(p) for p in ref.param_groups[0]["params"]}
    if name == "vit":
        no_decay = {names[id(p)] for p in opt.param_groups[1]["params"]}
        assert {"pos_embed", "cls_token"} <= no_decay


def test_frozen_parameters_are_left_out():
    model = build_model({"name": "cnn", "pretrained": False})
    model.features.conv0.weight.requires_grad_(False)
    model.classifier.bias.requires_grad_(False)
    for cfg in (OPTIM, {**OPTIM, "new_layers_lr": 1e-4}):
        grouped = [id(p) for g in build_optimizer(model, cfg).param_groups for p in g["params"]]
        assert len(grouped) == len(set(grouped))
        assert set(grouped) == {id(p) for p in model.parameters() if p.requires_grad}
    model.classifier.weight.requires_grad_(False)  # nothing left to give new_layers_lr to
    with pytest.raises(ValueError):
        build_optimizer(model, {**OPTIM, "new_layers_lr": 1e-4})


# --------------------------------------------------------------------------- 5. warmup and cosine decay
@pytest.mark.parametrize("lr, new_lr", [(3e-5, 1e-4), (1e-5, 1e-4), (2e-5, 5e-5)])
def test_warmup_and_cosine_scale_both_groups_and_keep_their_ratio(models, lr, new_lr):
    opt = build_optimizer(models["cnn"], {**OPTIM, "lr": lr, "new_layers_lr": new_lr})
    updates, epochs = 10, 30
    scheduler = build_scheduler(opt, SCHED, updates, epochs)
    assert scheduler.base_lrs == [lr, lr, new_lr, new_lr]
    for step in range(updates * epochs):
        m = expected_multiplier(step, updates, epochs, SCHED["warmup_epochs"], SCHED["min_lr_ratio"])
        for g in opt.param_groups:
            assert g["lr"] == pytest.approx((new_lr if g["name"].startswith("new") else lr) * m, rel=1e-12)
        rates = group_learning_rates(opt)
        assert rates["lr_new_layers"] / rates["lr"] == pytest.approx(new_lr / lr, rel=1e-12)
        opt.step()  # no gradients: a no-op that keeps the optimizer/scheduler call order valid
        scheduler.step()
    assert group_learning_rates(opt)["lr"] == pytest.approx(lr * SCHED["min_lr_ratio"], rel=1e-9)


# --------------------------------------------------------------------------- 6. checkpoint resume
def _training_setup(cfg_optim: dict):
    model = build_model({"name": "cnn", "pretrained": False})
    opt = build_optimizer(model, cfg_optim)
    return model, opt, build_scheduler(opt, SCHED, updates_per_epoch=4, epochs=3)


def _train_step(model, opt, scheduler, x, y):
    opt.zero_grad(set_to_none=True)
    nn.functional.binary_cross_entropy_with_logits(model(x), y).backward()
    opt.step()
    scheduler.step()


def test_checkpoint_resume_restores_optimizer_and_scheduler_state(tmp_path):
    torch.manual_seed(0)
    cfg = {**OPTIM, "new_layers_lr": 1e-4}
    x, y = torch.randn(2, 1, 64, 64), torch.randint(0, 2, (2, 5)).float()
    model, opt, scheduler = _training_setup(cfg)
    for _ in range(10):  # past the 8-update warmup, into the cosine part
        _train_step(model, opt, scheduler, x, y)
    save_checkpoint(tmp_path / "last.pt", model, opt, scheduler, None, epoch=2)

    model2, opt2, scheduler2 = _training_setup(cfg)
    load_checkpoint(tmp_path / "last.pt", model2, opt2, scheduler2)
    assert scheduler2.last_epoch == scheduler.last_epoch == 10 and scheduler2.base_lrs == scheduler.base_lrs
    s1, s2 = opt.state_dict(), opt2.state_dict()
    assert s1["param_groups"] == s2["param_groups"]  # names, lr, initial_lr, weight decay
    assert s1["state"].keys() == s2["state"].keys()
    for k in s1["state"]:
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(s1["state"][k][key], s2["state"][k][key])

    _train_step(model, opt, scheduler, x, y)  # the resumed copy continues exactly like the original
    _train_step(model2, opt2, scheduler2, x, y)
    assert group_learning_rates(opt) == group_learning_rates(opt2)
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2, rtol=1e-6, atol=1e-8)


def test_resuming_with_a_different_group_layout_fails_loudly(tmp_path):
    model, opt, scheduler = _training_setup({**OPTIM, "new_layers_lr": 1e-4})
    save_checkpoint(tmp_path / "last.pt", model, opt, scheduler, None, epoch=1)
    model2, opt2, scheduler2 = _training_setup(OPTIM)  # config without new_layers_lr: two groups
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "last.pt", model2, opt2, scheduler2)


def _write_split(root: Path, split: str, n: int, first_patient: int, seed: int) -> None:
    images = root / split / "images"
    images.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        name = f"{first_patient + i // 2:08d}_{i:03d}.png"
        Image.fromarray(rng.integers(0, 256, (64, 64), dtype=np.uint8)).save(images / name)
        rows.append([name, first_patient + i // 2, *[(i // (k + 1)) % 2 for k in range(5)]])
    pd.DataFrame(rows, columns=["Image Index", "Patient ID", *LABELS]).to_csv(root / split / "labels.csv", index=False)


def test_end_to_end_interrupted_run_resumes_with_both_learning_rates(tmp_path, monkeypatch):
    import training.train as train_module

    root = tmp_path / "data"
    for seed, (split, n, first) in enumerate([("train", 16, 1), ("validation", 8, 100), ("test", 8, 200)]):
        _write_split(root, split, n, first, seed)

    def config(name: str) -> dict:
        cfg = load_config(CONFIG, [f"data.root={root}", f"experiment.output_dir={tmp_path / 'outputs'}",
                                   f"experiment.name={name}", "data.num_workers=0", "data.batch_size=4",
                                   "data.eval_batch_size=8", "data.image_size=64", "data.expected_counts=null",
                                   "model.pretrained=false", "train.device=cpu", "train.progress_bar=false",
                                   "train.epochs=3", "scheduler.warmup_epochs=1"])
        cfg["optim"]["lr"], cfg["optim"]["new_layers_lr"] = 3e-5, 1e-4  # not a default.yaml key: set directly
        return cfg

    try:
        reference = train_module.fit(config("uninterrupted"))

        original, calls = train_module.train_one_epoch, {"n": 0}

        def crash_in_epoch_2(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt  # simulates the process stopping during epoch 2
            return original(*args, **kwargs)

        monkeypatch.setattr(train_module, "train_one_epoch", crash_in_epoch_2)
        with pytest.raises(KeyboardInterrupt):
            train_module.fit(config("interrupted"))
        monkeypatch.setattr(train_module, "train_one_epoch", original)
        run_dir = tmp_path / "outputs" / "interrupted"
        assert pd.read_csv(run_dir / "history.csv")["epoch"].tolist() == [1]

        saved = load_config(run_dir / "config.yaml")
        assert saved["optim"]["lr"] == 3e-5 and saved["optim"]["new_layers_lr"] == 1e-4
        train_module.fit(saved, run_dir=run_dir)  # resume from last.pt with the run's own config

        resumed, uninterrupted = pd.read_csv(run_dir / "history.csv"), pd.read_csv(reference / "history.csv")
        assert resumed["epoch"].tolist() == [1, 2, 3]
        assert list(resumed.columns[:3]) == ["epoch", "lr", "lr_new_layers"]
        for column in ("lr", "lr_new_layers"):  # the schedule continued exactly where it stopped
            assert resumed[column].tolist() == pytest.approx(uninterrupted[column].tolist(), rel=1e-12)
        assert (resumed["lr_new_layers"] / resumed["lr"]).tolist() == pytest.approx([1e-4 / 3e-5] * 3, rel=1e-9)

        state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        assert [g["name"] for g in state["optimizer"]["param_groups"]] == \
            ["pretrained", "pretrained_no_decay", "new", "new_no_decay"]
        assert state["scheduler"]["base_lrs"] == [3e-5, 3e-5, 1e-4, 1e-4]
        log = (run_dir / "train.log").read_text(encoding="utf-8")
        assert "separate learning rate for new layers" in log and "resumed from last.pt after epoch 1" in log
        assert "group 2 new: 1 tensors, 5,120 parameters, peak lr 1.00e-04" in log
        assert "(new layers " in log  # per-epoch log line shows both learning rates
    finally:
        setup_logging(None)  # close log files so the temporary folder can be removed on Windows


# --------------------------------------------------------------------------- 7. existing configs still work
def test_default_config_does_not_set_new_layers_lr():
    assert "new_layers_lr" not in load_config(CONFIG)["optim"]


@pytest.mark.parametrize("run", BASELINE_RUNS)
def test_saved_baseline_runs_build_the_original_optimizer_and_load_their_checkpoints(run):
    run_dir = PROJECT / "outputs" / run
    if not (run_dir / "last.pt").is_file():
        pytest.skip(f"baseline run {run} not available")
    cfg = load_config(run_dir / "config.yaml")
    assert "new_layers_lr" not in cfg["optim"]
    model = build_model({**cfg["model"], "pretrained": False}, image_size=int(cfg["data"]["image_size"]))
    opt = build_optimizer(model, cfg["optim"])
    assert opt.state_dict() == reference_build_optimizer(model, cfg["optim"]).state_dict()
    scheduler = build_scheduler(opt, cfg["scheduler"], 501, int(cfg["train"]["epochs"]))
    state = load_checkpoint(run_dir / "last.pt", model, opt, scheduler)  # read-only
    assert len(opt.param_groups) == 2 and scheduler.last_epoch == state["scheduler"]["last_epoch"]
    assert group_learning_rates(opt) == {"lr": state["optimizer"]["param_groups"][0]["lr"]}


@pytest.mark.parametrize("trial", sorted(TRIALS))
def test_lr_tuning_configs_build_the_intended_groups(trial):
    paths = sorted((PROJECT / "configs" / "lr_tuning").glob(f"lrtune_{trial}_*.yaml"))
    assert len(paths) == 1
    cfg = load_config(paths[0])
    model_name, lr, new_lr = TRIALS[trial]
    assert (cfg["model"]["name"], cfg["optim"]["lr"], cfg["optim"]["new_layers_lr"]) == (model_name, lr, new_lr)
    assert cfg["experiment"]["name"] == paths[0].stem and cfg["data"]["num_workers"] == 0
    assert cfg["preprocessing"]["clahe"]["enabled"] is False
    model = build_model({**cfg["model"], "pretrained": False})
    assert group_learning_rates(build_optimizer(model, cfg["optim"])) == {"lr": lr, "lr_new_layers": new_lr}
