"""Tests for the optional CLAHE preprocessing (``preprocessing.clahe``, disabled by default).

They check mechanics and invariants only (configuration, shapes, dtypes, determinism, ordering,
leakage-safety, compatibility). They do not, and cannot, show that CLAHE helps classification.

    python -m pytest tests/test_clahe.py -q
"""
from __future__ import annotations

import hashlib
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from data.dataset import LABELS, build_dataloader, build_dataset, read_split_table
from data.transforms import ClaheTransform, build_transforms, clahe_settings, preprocessing_summary
from models import build_model
from utils.config import load_config
from utils.io_utils import setup_logging

try:
    import cv2
except ImportError:  # the baseline must keep working without OpenCV; only CLAHE tests need it
    cv2 = None
needs_cv2 = pytest.mark.skipif(cv2 is None, reason="OpenCV (opencv-python-headless) is not installed")

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
BASELINE_EVAL = ["ToTensor", "Normalize"]
BASELINE_TRAIN = ["RandomAffine", "ColorJitter", "ToTensor", "Normalize"]


# --------------------------------------------------------------------------- helpers
def names(compose) -> list[str]:
    return [type(t).__name__ for t in compose.transforms]


def pre(enabled: bool = True, **clahe) -> dict:
    return {"clahe": {"enabled": enabled, "clip_limit": 2.0, "tile_grid_size": [8, 8], **clahe}}


def make_image(seed: int = 0, size: int = 224, low: int = 90, high: int = 150) -> Image.Image:
    """Smooth, low-contrast, radiograph-like 8-bit image (so equalization visibly changes it)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    field = 0.5 + 0.25 * np.sin(3 * xx) * np.cos(2 * yy)
    for _ in range(4):
        cx, cy, amp = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.5)
        field += amp * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 0.05 ** 2)))
    field += 0.02 * rng.standard_normal((size, size))
    field = (field - field.min()) / (field.max() - field.min())
    return Image.fromarray(np.round(low + field * (high - low)).astype(np.uint8))


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.delenv("CXR_DATA_ROOT", raising=False)
    return load_config(CONFIG, ["data.num_workers=0"])


def write_split(root: Path, split: str, n: int, first_patient: int, seed: int) -> None:
    images = root / split / "images"
    images.mkdir(parents=True)
    rows = []
    for i in range(n):
        patient = first_patient + i // 2
        name = f"{patient:08d}_{i:03d}.png"
        make_image(seed * 1000 + i).save(images / name)
        rows.append([name, patient, *[(i // (k + 1)) % 2 for k in range(5)]])
    pd.DataFrame(rows, columns=["Image Index", "Patient ID", *LABELS]).to_csv(root / split / "labels.csv", index=False)


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "CXR_synthetic"
    for seed, (split, n, first) in enumerate([("train", 16, 1), ("validation", 8, 100), ("test", 8, 200)]):
        write_split(root, split, n, first, seed)
    return root


def synthetic_cfg(root: Path, tmp_path: Path, *extra: str) -> dict:
    return load_config(CONFIG, [
        f"data.root={root}", f"experiment.output_dir={tmp_path / 'outputs'}", "data.num_workers=0",
        "data.batch_size=4", "data.eval_batch_size=8", "data.expected_counts=null", "model.pretrained=false",
        "train.device=cpu", "train.progress_bar=false", "evaluation.bootstrap_samples=20", *extra,
    ])


def file_hashes(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.png"))}


# --------------------------------------------------------------------------- disabled = baseline
def test_default_config_has_clahe_disabled(cfg):
    assert cfg["preprocessing"]["clahe"]["enabled"] is False
    assert clahe_settings(cfg["preprocessing"]) is None
    assert preprocessing_summary(cfg["preprocessing"]) == "baseline (no CLAHE)"


@pytest.mark.parametrize("split", ["train", "validation"])
def test_disabled_pipeline_is_exactly_the_baseline(cfg, split):
    expected = BASELINE_TRAIN if split == "train" else BASELINE_EVAL
    image = make_image(1)
    outputs = []
    for pre_cfg in ("absent", None, cfg["preprocessing"], {}, {"clahe": {}}, pre(enabled=False)):
        tf = build_transforms(split, cfg["data"]) if pre_cfg == "absent" else build_transforms(split, cfg["data"], pre_cfg)
        assert names(tf) == expected
        torch.manual_seed(5)
        outputs.append(tf(image))
    assert all(torch.equal(outputs[0], o) for o in outputs[1:])


def test_baseline_never_needs_opencv(cfg, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)  # makes `import cv2` raise ImportError
    for split in ("train", "validation"):
        build_transforms(split, cfg["data"])
        build_transforms(split, cfg["data"], cfg["preprocessing"])
    with pytest.raises(ImportError, match="OpenCV"):
        build_transforms("validation", cfg["data"], pre())


# --------------------------------------------------------------------------- enabled: structure
@needs_cv2
def test_enabled_pipeline_order_and_exactly_one_clahe(cfg):
    data = {**cfg["data"], "augment": {**cfg["data"]["augment"], "horizontal_flip": True}}
    ev, tr = build_transforms("validation", data, pre()), build_transforms("train", data, pre())
    assert names(ev) == ["ClaheTransform", *BASELINE_EVAL]
    assert names(tr) == ["ClaheTransform", "RandomHorizontalFlip", "RandomAffine", "ColorJitter", "ToTensor", "Normalize"]
    for tf in (ev, tr):
        assert names(tf).count("ClaheTransform") == 1
        assert names(tf).index("ClaheTransform") == 0 < names(tf).index("ToTensor") < names(tf).index("Normalize")
    # augmentation off: the training pipeline collapses to the evaluation pipeline, still with one CLAHE
    no_aug = {**cfg["data"], "augment": {**cfg["data"]["augment"], "enabled": False}}
    assert names(build_transforms("train", no_aug, pre())) == names(ev)
    # stochastic augmentation remains training-only
    assert not any(n.startswith("Random") or n == "ColorJitter" for n in names(ev))


@needs_cv2
def test_all_splits_use_the_same_clahe_settings(cfg):
    ev = build_transforms("validation", cfg["data"], pre(clip_limit=3.0, tile_grid_size=[4, 4]))
    tr = build_transforms("train", cfg["data"], pre(clip_limit=3.0, tile_grid_size=[4, 4]))
    assert repr(ev.transforms[0]) == repr(tr.transforms[0]) == "ClaheTransform(clip_limit=3.0, tile_grid_size=(4, 4))"


# --------------------------------------------------------------------------- enabled: values
@needs_cv2
@pytest.mark.parametrize("grid", [(8, 8), (4, 4), (16, 16), (1, 1), (7, 7)])
def test_output_dimensions_and_dtype(grid):
    out = ClaheTransform(2.0, grid)(make_image(2))
    assert isinstance(out, Image.Image) and out.mode == "L" and out.size == (224, 224)
    assert np.asarray(out).dtype == np.uint8


@needs_cv2
def test_non_square_and_non_divisible_sizes_are_preserved():
    for size in [(200, 150), (225, 223), (64, 64)]:
        img = Image.fromarray(np.random.default_rng(3).integers(0, 256, (size[1], size[0]), dtype=np.uint8))
        assert ClaheTransform(2.0, (8, 8))(img).size == size


@needs_cv2
@pytest.mark.parametrize("clip,grid", [(2.0, (8, 8)), (4.0, (4, 4)), (1.0, (16, 8))])
def test_matches_the_opencv_reference_exactly(clip, grid):
    image = make_image(4)
    expected = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(np.array(image))
    assert np.array_equal(np.asarray(ClaheTransform(clip, grid)(image)), expected)


@needs_cv2
def test_pipeline_tensor_is_one_channel_float32_in_minus_one_one(cfg):
    image = make_image(5)
    tensor = build_transforms("validation", cfg["data"], pre())(image)
    assert tensor.shape == (1, 224, 224) and tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all() and tensor.min() >= -1.0 and tensor.max() <= 1.0
    equalized = np.array(ClaheTransform()(image))
    expected = (torch.from_numpy(equalized).float() / 255 - 0.5) / 0.5  # ToTensor then Normalize(0.5, 0.5)
    assert torch.allclose(tensor[0], expected, atol=1e-6)


@needs_cv2
def test_mechanics_contrast_range_and_input_untouched():
    image = make_image(6, low=100, high=140)
    before = np.array(image)
    out = np.asarray(ClaheTransform(2.0, (8, 8))(image))
    assert out.std() > before.std()                         # a narrow gray-level range is spread out
    assert out.min() >= 0 and out.max() <= 255
    assert np.array_equal(np.array(image), before)          # the input image object is not modified
    flat = np.asarray(ClaheTransform()(Image.fromarray(np.full((224, 224), 128, np.uint8))))
    assert len(np.unique(flat)) == 1                        # a flat image stays flat (no structure invented)


@needs_cv2
def test_clahe_changes_the_image_but_baseline_is_not_modified_by_it(cfg):
    image = make_image(7)
    base = build_transforms("validation", cfg["data"])(image)
    with_clahe = build_transforms("validation", cfg["data"], pre())(image)
    assert not torch.equal(base, with_clahe)
    assert torch.equal(base, build_transforms("validation", cfg["data"])(image))  # building CLAHE leaves baseline intact


# --------------------------------------------------------------------------- determinism
@needs_cv2
def test_clahe_is_deterministic_and_draws_no_random_numbers():
    tf, image = ClaheTransform(), make_image(8)
    states = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())
    first, second = np.asarray(tf(image)), np.asarray(tf(image))
    assert np.array_equal(first, second)
    assert np.array_equal(first, np.asarray(ClaheTransform()(image)))  # a fresh instance agrees too
    assert torch.equal(states[0], torch.get_rng_state()) and states[1] == random.getstate()
    assert np.array_equal(states[2], np.random.get_state()[1])


@needs_cv2
def test_result_does_not_depend_on_opencv_thread_count():
    image, previous = make_image(9), cv2.getNumThreads()
    try:
        outputs = []
        for threads in (1, 4):
            cv2.setNumThreads(threads)
            outputs.append(np.asarray(cv2.createCLAHE(2.0, (8, 8)).apply(np.array(image))))
    finally:
        cv2.setNumThreads(previous)
    assert np.array_equal(outputs[0], outputs[1])


@needs_cv2
def test_evaluation_is_deterministic_and_training_randomness_is_only_the_augmentation(cfg):
    image = make_image(10)
    ev_a, ev_b = build_transforms("validation", cfg["data"], pre()), build_transforms("validation", cfg["data"], pre())
    assert torch.equal(ev_a(image), ev_a(image)) and torch.equal(ev_a(image), ev_b(image))

    tr = build_transforms("train", cfg["data"], pre())
    torch.manual_seed(0)
    a = tr(image)
    torch.manual_seed(0)
    b = tr(image)
    torch.manual_seed(1)
    c = tr(image)
    assert torch.equal(a, b) and not torch.equal(a, c)


# --------------------------------------------------------------------------- dataset integration
@needs_cv2
def test_applied_exactly_once_and_original_files_untouched(synthetic_root, tmp_path, monkeypatch):
    cfg = synthetic_cfg(synthetic_root, tmp_path)
    cfg_pre = pre()
    hashes_before = {s: file_hashes(synthetic_root / s / "images") for s in ("train", "validation", "test")}

    calls = []
    original = ClaheTransform.__call__
    monkeypatch.setattr(ClaheTransform, "__call__", lambda self, img: (calls.append(1), original(self, img))[1])

    for split, train in (("train", True), ("validation", False), ("test", False)):
        table = read_split_table(synthetic_root, split)
        dataset = build_dataset(table, cfg["data"], train=train, cfg_preprocessing=cfg_pre)
        calls.clear()
        x, y, _ = dataset[0]
        assert len(calls) == 1, f"{split}: CLAHE ran {len(calls)} times for one sample"
        assert x.shape == (1, 224, 224) and x.dtype == torch.float32 and y.shape == (5,)

    # evaluation item == ToTensor/Normalize of ONE equalization; and a second equalization would differ
    table = read_split_table(synthetic_root, "validation")
    item = build_dataset(table, cfg["data"], train=False, cfg_preprocessing=cfg_pre)[3][0]
    raw = Image.open(table.path.iloc[3])
    once = ClaheTransform()(raw)
    twice = ClaheTransform()(once)
    to_norm = build_transforms("validation", cfg["data"])
    assert torch.equal(item, to_norm(once)) and not torch.equal(item, to_norm(twice))

    assert hashes_before == {s: file_hashes(synthetic_root / s / "images") for s in ("train", "validation", "test")}


@needs_cv2
def test_dataloader_batches_with_workers_match_single_process(synthetic_root, tmp_path):
    cfg = synthetic_cfg(synthetic_root, tmp_path)
    table = read_split_table(synthetic_root, "validation")
    dataset = build_dataset(table, cfg["data"], train=False, cfg_preprocessing=pre())
    single = next(iter(build_dataloader(dataset, {**cfg["data"], "num_workers": 0}, train=False, seed=0)))
    multi = next(iter(build_dataloader(dataset, {**cfg["data"], "num_workers": 2}, train=False, seed=0)))
    assert multi[0].shape == (8, 1, 224, 224) and multi[0].dtype == torch.float32 and multi[1].shape == (8, 5)
    assert torch.equal(single[0], multi[0]) and torch.equal(single[1], multi[1])


@needs_cv2
def test_transform_is_picklable_even_after_use():
    tf = ClaheTransform(3.0, (4, 4))
    image = make_image(11)
    expected = np.asarray(tf(image))               # creates the cached OpenCV object
    clone = pickle.loads(pickle.dumps(tf))
    assert repr(clone) == repr(tf) and np.array_equal(np.asarray(clone(image)), expected)


# --------------------------------------------------------------------------- model compatibility
@needs_cv2
@pytest.mark.parametrize("name", ["cnn", "vit", "hybrid"])
def test_models_accept_clahe_batches(cfg, name):
    tf = build_transforms("validation", cfg["data"], pre())
    batch = torch.stack([tf(make_image(s)) for s in (12, 13)])
    assert batch.shape == (2, 1, 224, 224)
    model = build_model({**cfg["model"], "name": name, "pretrained": False}).eval()
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (2, 5) and torch.isfinite(logits).all()


# --------------------------------------------------------------------------- configuration handling
@needs_cv2
def test_config_overrides_reach_the_transform(cfg):
    over = load_config(CONFIG, ["preprocessing.clahe.enabled=true", "preprocessing.clahe.clip_limit=3.5",
                                "preprocessing.clahe.tile_grid_size=[4,4]"])
    assert over["preprocessing"]["clahe"] == {"enabled": True, "clip_limit": 3.5, "tile_grid_size": [4, 4]}
    assert preprocessing_summary(over["preprocessing"]) == \
        "baseline + CLAHE (clip_limit=3.5, tile_grid_size=[4, 4])"
    assert repr(build_transforms("validation", over["data"], over["preprocessing"]).transforms[0]) == \
        "ClaheTransform(clip_limit=3.5, tile_grid_size=(4, 4))"
    with pytest.raises(KeyError):
        load_config(CONFIG, ["preprocessing.clahe.clip=3"])  # typo in key


@pytest.mark.parametrize("bad", [
    {"clip_limit": 0}, {"clip_limit": -1.0}, {"clip_limit": "2"}, {"clip_limit": True},
    {"tile_grid_size": [8]}, {"tile_grid_size": [0, 8]}, {"tile_grid_size": [8.5, 8]}, {"tile_grid_size": "8,8"},
    {"tile_grid_size": [8, 8, 8]}, {"tile_grid_size": 8},
])
def test_invalid_parameters_are_rejected(cfg, bad):
    pytest.importorskip("cv2")
    with pytest.raises(ValueError):
        build_transforms("validation", cfg["data"], pre(**bad))


def test_invalid_config_structure_is_rejected(cfg):
    with pytest.raises(ValueError, match="unknown"):
        build_transforms("validation", cfg["data"], {"clahe": {"enabled": False, "clip_limt": 2.0}})
    with pytest.raises(ValueError, match="true or false"):
        build_transforms("validation", cfg["data"], {"clahe": {"enabled": "false"}})


@needs_cv2
def test_only_8_bit_grayscale_images_are_accepted():
    tf = ClaheTransform()
    for bad in (Image.new("RGB", (224, 224)), Image.new("I;16", (224, 224)), np.zeros((224, 224), np.uint8)):
        with pytest.raises(ValueError, match="mode 'L'"):
            tf(bad)


# --------------------------------------------------------------------------- command line and end to end
@needs_cv2
def test_train_cli_flag_enables_clahe_and_names_the_run(monkeypatch, tmp_path):
    import train as train_cli
    from training.train import _create_run_dir

    seen = []
    monkeypatch.setattr(train_cli, "fit", lambda cfg, run_dir=None, finalize_only=False: seen.append(cfg))
    assert train_cli.main(["--model", "cnn", "--output-dir", str(tmp_path)]) == 0
    assert train_cli.main(["--model", "cnn", "--clahe", "--output-dir", str(tmp_path),
                           "--set", "preprocessing.clahe.clip_limit=3.0"]) == 0
    baseline, experiment = seen
    assert baseline["preprocessing"]["clahe"]["enabled"] is False
    assert experiment["preprocessing"]["clahe"] == {"enabled": True, "clip_limit": 3.0, "tile_grid_size": [8, 8]}
    assert "clahe" not in _create_run_dir(baseline).name and "_clahe_" in _create_run_dir(experiment).name


@needs_cv2
def test_end_to_end_train_and_test_evaluation_use_the_saved_clahe_settings(synthetic_root, tmp_path):
    from evaluation.evaluate import evaluate_run
    from training.train import fit

    cfg = synthetic_cfg(synthetic_root, tmp_path, "train.epochs=1", "experiment.name=clahe_e2e",
                        "preprocessing.clahe.enabled=true", "preprocessing.clahe.tile_grid_size=[4,4]")
    run_dir = fit(cfg)
    try:
        saved = load_config(run_dir / "config.yaml")
        assert saved["preprocessing"]["clahe"] == {"enabled": True, "clip_limit": 2.0, "tile_grid_size": [4, 4]}
        assert "preprocessing: baseline + CLAHE (clip_limit=2.0, tile_grid_size=[4, 4])" in (run_dir / "train.log").read_text()
        report = evaluate_run(run_dir, "test")
        assert report["n_images"] == 8 and np.isfinite(report["at_tuned_thresholds"]["macro"]["auroc"])
        assert "preprocessing: baseline + CLAHE (clip_limit=2.0, tile_grid_size=[4, 4])" in \
            (run_dir / "evaluate_test.log").read_text()
    finally:
        setup_logging(None)  # close log files so the temporary folder can be removed on Windows
