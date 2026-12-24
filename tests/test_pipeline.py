"""Pipeline tests: synthetic-data tests always run; real-data tests run when the dataset is found.

    python -m pytest -q
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from data.dataset import (LABELS, build_dataloader, build_dataset, read_split_table, read_split_tables,
                          resolve_image_path)
from data.transforms import build_transforms
from data.validation import validate_tables
from evaluation.metrics import bootstrap_ci, compute_metrics, tune_thresholds
from models import build_model
from training.checkpoint import load_checkpoint, save_checkpoint
from training.losses import FocalLoss, build_loss, compute_pos_weight
from utils.config import load_config, parse_value
from utils.io_utils import setup_logging

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
REAL_ROOT = Path(load_config(CONFIG)["data"]["root"])
SPLITS = ["train", "validation", "test"]


# --------------------------------------------------------------------------- synthetic data
def _write_split(root: Path, split: str, n: int, first_patient: int, seed: int) -> None:
    images = root / split / "images"
    images.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        patient = first_patient + i // 2  # two images per patient
        name = f"{patient:08d}_{i:03d}.png"
        Image.fromarray(rng.integers(0, 256, (224, 224), dtype=np.uint8)).save(images / name)
        # Every finding gets positives and negatives; row 0 is a "No Finding" image.
        rows.append([name, patient, *[(i // (k + 1)) % 2 for k in range(5)]])
    pd.DataFrame(rows, columns=["Image Index", "Patient ID", *LABELS]).to_csv(root / split / "labels.csv",
                                                                             index=False)


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "CXR_synthetic"
    for seed, (split, n, first_patient) in enumerate([("train", 16, 1), ("validation", 8, 100), ("test", 8, 200)]):
        _write_split(root, split, n, first_patient, seed)
    return root


def synthetic_cfg(root: Path, tmp_path: Path, *extra: str) -> dict:
    return load_config(CONFIG, [
        f"data.root={root}", f"experiment.output_dir={tmp_path / 'outputs'}", "data.num_workers=0",
        "data.batch_size=4", "data.eval_batch_size=8", "data.expected_counts=null", "model.pretrained=false",
        "train.device=cpu", "train.progress_bar=false", "evaluation.bootstrap_samples=20", *extra,
    ])


# --------------------------------------------------------------------------- data
def test_label_order_is_fixed():
    assert LABELS == ["Pneumonia", "Atelectasis", "Cardiomegaly", "Effusion", "Fibrosis"]


def test_resolve_image_path(tmp_path):
    split_dir = tmp_path / "train"
    expected = split_dir / "images" / "a.png"
    assert resolve_image_path(split_dir, "a.png") == expected
    assert resolve_image_path(split_dir, "images/a.png") == expected
    assert resolve_image_path(split_dir, "images\\a.png") == expected
    absolute = (tmp_path / "elsewhere" / "a.png").resolve()
    assert resolve_image_path(split_dir, str(absolute)) == absolute


def test_dataset_alignment_and_batch_shapes(synthetic_root, tmp_path):
    cfg = synthetic_cfg(synthetic_root, tmp_path)
    table = read_split_table(synthetic_root, "train")
    raw = pd.read_csv(synthetic_root / "train" / "labels.csv")
    assert table["image_id"].tolist() == raw["Image Index"].tolist()
    dataset = build_dataset(table, cfg["data"], train=False)
    for i in (0, 5, len(dataset) - 1):
        x, y, index = dataset[i]
        assert index == i
        assert y.tolist() == raw.loc[i, LABELS].astype(float).tolist()
        assert x.shape == (1, 224, 224) and x.dtype == torch.float32
    images, targets, _ = next(iter(build_dataloader(dataset, cfg["data"], train=True, seed=0)))
    assert images.shape == (4, 1, 224, 224) and targets.shape == (4, 5)
    assert torch.isfinite(images).all() and images.min() >= -1 and images.max() <= 1


def test_transforms():
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (224, 224), dtype=np.uint8))
    cfg_data = load_config(CONFIG)["data"]
    eval_tf = build_transforms("validation", cfg_data)
    assert torch.equal(eval_tf(image), eval_tf(image))  # deterministic
    expected = (torch.from_numpy(np.asarray(image, dtype=np.float32)) / 255 - 0.5) / 0.5
    assert torch.allclose(eval_tf(image)[0], expected, atol=1e-6)  # ToTensor + Normalize(0.5, 0.5)

    train_tf = build_transforms("train", cfg_data)
    out = train_tf(image)
    assert out.shape == (1, 224, 224) and out.min() >= -1 and out.max() <= 1
    names = [type(t).__name__ for t in train_tf.transforms]
    assert "RandomVerticalFlip" not in names and "RandomHorizontalFlip" not in names  # flips off by default
    flip_cfg = {**cfg_data, "augment": {**cfg_data["augment"], "horizontal_flip": True}}
    assert "RandomHorizontalFlip" in [type(t).__name__ for t in build_transforms("train", flip_cfg).transforms]


def test_validation_passes_on_clean_data(synthetic_root, tmp_path):
    cfg = synthetic_cfg(synthetic_root, tmp_path)
    report = validate_tables(read_split_tables(cfg["data"], SPLITS), image_check="full")
    assert report.ok, report.errors
    assert report.stats["patient_overlap"] == {"train&validation": 0, "train&test": 0, "validation&test": 0}


def test_validation_detects_problems(synthetic_root, tmp_path):
    images = synthetic_root / "train" / "images"
    csv = pd.read_csv(synthetic_root / "train" / "labels.csv", dtype=str)
    (images / csv.loc[0, "Image Index"]).unlink()                             # missing file
    csv.loc[1, "Pneumonia"] = "2"                                            # invalid label
    csv = pd.concat([csv, csv.iloc[[2]]], ignore_index=True)                 # duplicate entry
    Image.new("L", (100, 100)).save(images / csv.loc[3, "Image Index"])      # wrong size
    Image.new("RGB", (224, 224)).save(images / csv.loc[4, "Image Index"])    # wrong mode
    val_patient = pd.read_csv(synthetic_root / "validation" / "labels.csv", dtype=str).loc[0, "Patient ID"]
    csv.loc[5, "Patient ID"] = val_patient                                   # patient leakage
    csv.to_csv(synthetic_root / "train" / "labels.csv", index=False)
    Image.new("L", (224, 224)).save(images / "orphan.png")                   # unlisted image

    cfg = synthetic_cfg(synthetic_root, tmp_path)
    report = validate_tables(read_split_tables(cfg["data"], ["train", "validation"]), image_check="header")
    errors = "\n".join(report.errors)
    for expected in ("image file(s) missing", "labels outside", "duplicate image entries", "not 224x224",
                     "not mode 'L'", "patient leakage"):
        assert expected in errors, f"{expected!r} not reported:\n{errors}"
    assert any("not listed in labels.csv" in w for w in report.warnings)
    with pytest.raises(ValueError):
        report.raise_if_errors()


@pytest.mark.skipif(not (REAL_ROOT / "train" / "labels.csv").is_file(), reason="real dataset not found")
def test_real_dataset_batch():
    cfg = load_config(CONFIG, ["data.num_workers=0", "data.batch_size=8"])
    tables = read_split_tables(cfg["data"], SPLITS)
    assert {k: len(v) for k, v in tables.items()} == {"train": 16059, "validation": 3802, "test": 8536}
    patients = {k: set(v["patient_id"]) for k, v in tables.items()}
    assert len(set().union(*patients.values())) == 9777
    assert not (patients["train"] & patients["validation"] or patients["train"] & patients["test"]
                or patients["validation"] & patients["test"])
    dataset = build_dataset(tables["train"], cfg["data"], train=True)
    x, y, _ = next(iter(build_dataloader(dataset, cfg["data"], train=True, seed=0)))
    assert x.shape == (8, 1, 224, 224) and y.shape == (8, 5) and torch.isfinite(x).all()


# --------------------------------------------------------------------------- models
@pytest.mark.parametrize("name", ["cnn", "vit", "hybrid"])
def test_model_forward_backward(name):
    model = build_model(load_config(CONFIG, [f"model.name={name}", "model.pretrained=false"])["model"])
    logits = model(torch.randn(2, 1, 224, 224))
    assert logits.shape == (2, 5)
    torch.nn.BCEWithLogitsLoss()(logits, torch.randint(0, 2, (2, 5)).float()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def test_hybrid_is_one_integrated_network():
    from models.cnn_transformer_hybrid import CNNTransformerHybrid

    model = CNNTransformerHybrid(pretrained=False)
    assert model.forward_tokens(torch.randn(2, 1, 224, 224)).shape == (2, 196, 384)
    assert len(model.encoder.layers) == 4
    # The classification loss back-propagates through the Transformer into the CNN stem.
    model(torch.randn(2, 1, 224, 224)).sum().backward()
    assert model.backbone[0].weight.grad.abs().sum() > 0
    assert model.token_proj.weight.grad.abs().sum() > 0


def test_grayscale_conv_equals_rgb_replication():
    from models.cnn_baseline import adapt_conv_to_grayscale

    conv = torch.nn.Conv2d(3, 8, 3, padding=1)
    x = torch.randn(2, 1, 16, 16)
    assert torch.allclose(adapt_conv_to_grayscale(conv)(x), conv(x.repeat(1, 3, 1, 1)), atol=1e-5)


def test_checkpoint_roundtrip(tmp_path):
    cfg = load_config(CONFIG, ["model.name=hybrid", "model.pretrained=false"])
    model = build_model(cfg["model"]).eval()
    save_checkpoint(tmp_path / "m.pt", model, epoch=3, config=cfg)
    other = build_model(cfg["model"]).eval()
    state = load_checkpoint(tmp_path / "m.pt", other)
    x = torch.randn(1, 1, 224, 224)
    with torch.no_grad():
        assert torch.equal(model(x), other(x))
    assert state["epoch"] == 3 and state["config"]["model"]["name"] == "hybrid"


# --------------------------------------------------------------------------- losses, metrics, config
def test_losses():
    targets = np.array([[1, 0, 0, 1, 0], [0, 0, 0, 1, 0], [0, 0, 0, 1, 0], [0, 0, 0, 1, 0]], dtype=float)
    weight = compute_pos_weight(targets)  # negatives / max(positives, 1)
    assert weight.tolist() == pytest.approx([3.0, 4.0, 4.0, 0.0, 4.0])
    assert compute_pos_weight(targets, max_weight=2.0).max() == pytest.approx(2.0)
    logits, y = torch.randn(4, 5), torch.from_numpy(targets).float()
    bce = torch.nn.BCEWithLogitsLoss()(logits, y)
    assert torch.allclose(FocalLoss(gamma=0.0)(logits, y), bce)  # gamma=0 reduces to BCE
    assert FocalLoss(gamma=2.0)(logits, y) < bce
    assert torch.allclose(build_loss({"name": "weighted_bce", "pos_weight_max": None}, targets).pos_weight, weight)


def test_metrics_and_thresholds():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=(200, 5))
    perfect = compute_metrics(y, y.astype(float))
    assert perfect["macro"]["auroc"] == pytest.approx(1.0) and perfect["macro"]["f1"] == pytest.approx(1.0)
    assert compute_metrics(y, np.full((200, 5), 0.3))["macro"]["auroc"] == pytest.approx(0.5)
    scores = y * 0.6 + rng.uniform(0, 0.3, size=y.shape)  # separable: positives above all negatives
    for method in ("f1", "youden"):
        assert compute_metrics(y, scores, tune_thresholds(y, scores, method))["macro"]["f1"] == pytest.approx(1.0)
    m = compute_metrics(y, scores, 0.5)["per_label"]["Effusion"]
    assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == 200


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=(300, 5))
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, size=y.shape), 0, 1)
    ci = bootstrap_ci(y, p, groups=np.repeat(np.arange(100), 3), n_boot=200, seed=0)
    point = compute_metrics(y, p)["macro"]["auroc"]
    assert ci["macro/auroc"]["low"] <= point <= ci["macro/auroc"]["high"]
    assert ci["n_patients"] == 100


def test_config_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("CXR_DATA_ROOT", raising=False)
    cfg = load_config(CONFIG, ["optim.lr=1e-4", "train.amp=false", "data.train_limit=null", "model.name=vit"])
    assert isinstance(cfg["optim"]["lr"], float) and cfg["optim"]["lr"] == pytest.approx(1e-4)
    assert cfg["train"]["amp"] is False and cfg["data"]["train_limit"] is None and cfg["model"]["name"] == "vit"
    assert Path(cfg["data"]["root"]) == (CONFIG.parent / "../../CXR_5_Disease").resolve()  # relative to YAML
    with pytest.raises(KeyError):
        load_config(CONFIG, ["train.epoch=3"])  # typo in key
    assert parse_value("1e-4") == pytest.approx(1e-4) and parse_value("[1, 2]") == [1, 2]
    assert load_config(CONFIG, ["data.root=D:/data #1"])["data"]["root"] == str(Path("D:/data #1").resolve())
    monkeypatch.setenv("CXR_DATA_ROOT", str(tmp_path))
    assert load_config(CONFIG)["data"]["root"] == str(tmp_path.resolve())


# --------------------------------------------------------------------------- end to end
def test_end_to_end_train_resume_evaluate(synthetic_root, tmp_path):
    from evaluation.evaluate import evaluate_run
    from training.train import fit

    cfg = synthetic_cfg(synthetic_root, tmp_path, "train.epochs=2", "experiment.name=e2e")
    run_dir = fit(cfg)
    try:
        for name in ("config.yaml", "train.log", "history.csv", "last.pt", "best.pt", "thresholds.json",
                     "data_validation.json", "validation_metrics.json", "validation_metrics.csv",
                     "validation_predictions.csv", "plots/training_curves.png", "plots/validation_roc.png",
                     "plots/validation_pr.png", "plots/validation_confusion.png"):
            assert (run_dir / name).is_file(), name
        assert pd.read_csv(run_dir / "history.csv")["epoch"].tolist() == [1, 2]

        # Resuming a finished run trains no extra epochs and re-freezes the thresholds.
        fit(load_config(run_dir / "config.yaml"), run_dir=run_dir)
        assert pd.read_csv(run_dir / "history.csv")["epoch"].tolist() == [1, 2]

        report = evaluate_run(run_dir, "test")
        assert report["n_images"] == 8 and np.isfinite(report["at_tuned_thresholds"]["macro"]["auroc"])
        assert "bootstrap_ci" in report and (run_dir / "test_access_log.csv").is_file()
        assert len(pd.read_csv(run_dir / "test_predictions.csv")) == 8
    finally:
        setup_logging(None)  # close log files so the temporary folder can be removed on Windows
