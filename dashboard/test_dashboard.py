"""Tests for the Pneumora dashboard. Uses TRAINING/VALIDATION material only; the test split is never touched.

    python -m pytest dashboard/test_dashboard.py -p no:cacheprovider -q

An in-process audit hook records every file opened under the dataset's test folder; the last test asserts that the
list is empty. Covers the three checkpoints (loading, integrity, five outputs, label mapping, preprocessing,
thresholds, inference, CPU fallback), image validation, and the Streamlit app (the four pages Home, X-Ray
Classification, Model Comparison and Dataset & Results; classification, model switching, three-model comparison,
reset, branding, the medical disclaimer and the research disclosure).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

DASH = Path(__file__).resolve().parent
sys.path.insert(0, str(DASH))
import inference as inf  # noqa: E402

PROJECT = DASH.parent
DATA_ROOT = Path(os.environ.get("CXR_DATA_ROOT", PROJECT.parent / "CXR_5_Disease")).resolve()
VAL_IMAGES = DATA_ROOT / "validation" / "images"
TEST_DIR = os.path.normcase(str(DATA_ROOT / "test"))
LABELS = ["Pneumonia", "Atelectasis", "Cardiomegaly", "Effusion", "Fibrosis"]
KEYS = ["densenet", "vit", "hybrid"]
EXPECTED = {
    "densenet": dict(sha="4c3f3f782592f389e55f48e8990bba685d56a6c8527de4d065df7c8cf0f68bf1", epoch=5,
                     params=6_952_709, cls="DenseNet121Classifier",
                     thr=[0.158435, 0.296145, 0.454321, 0.281109, 0.237753]),
    "vit": dict(sha="e230db8e2d64caf67bd977af319b6718c6575f05552baa42de60cf7304e3031a", epoch=10,
                params=21_470_981, cls="VisionTransformer", thr=[0.192236, 0.414425, 0.284874, 0.272508, 0.121895]),
    "hybrid": dict(sha="1397de0f10269c377ad6ac09f6ad4c5d6773e8cde6e0bde8f40870ad018be519", epoch=5,
                   params=11_757_317, cls="CNNTransformerHybrid", thr=[0.088662, 0.273089, 0.384161, 0.205296, 0.096706]),
}
TEST_SPLIT_OPENS: list[str] = []

_MISSING = [k for k in KEYS if not (inf.MODELS[k].run_dir / "best.pt").is_file()]
pytestmark = pytest.mark.skipif(
    bool(_MISSING) or not VAL_IMAGES.is_dir(),
    reason="needs the three frozen checkpoints (best.pt, not distributed with the repository) "
           "and the dataset (set CXR_DATA_ROOT)")


def _audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try:
            p = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        except Exception:
            return
        if p == TEST_DIR or p.startswith(TEST_DIR + os.sep):
            TEST_SPLIT_OPENS.append(p)


sys.addaudithook(_audit)


@pytest.fixture(scope="module")
def clfs():
    return {k: inf.load_classifier(k) for k in KEYS}


@pytest.fixture(scope="module")
def saved():
    return {k: pd.read_csv(inf.MODELS[k].run_dir / "validation_predictions.csv").set_index("image_id") for k in KEYS}


def png_bytes(img):
    b = io.BytesIO(); img.save(b, format="PNG"); return b.getvalue()


def jpeg_bytes(img, q=95):
    b = io.BytesIO(); img.save(b, format="JPEG", quality=q); return b.getvalue()


def probs(findings):
    return np.array([f.probability for f in findings])


# ---------------------------------------------------------------- 1-3, 17: checkpoints and integrity
@pytest.mark.parametrize("key", KEYS)
def test_checkpoint_loads(clfs, key):
    c, x = clfs[key], EXPECTED[key]
    assert c.checkpoint_path == PROJECT / "outputs" / inf.MODELS[key].run / "best.pt"
    assert c.checkpoint_sha256 == x["sha"] and c.best_epoch == x["epoch"]
    assert type(c.model).__name__ == x["cls"] and c.parameters == x["params"]
    assert not c.model.training


@pytest.mark.parametrize("key", KEYS)
def test_checkpoint_integrity_enforced(tmp_path, key):
    with pytest.raises(inf.ModelLoadError, match="not found"):
        inf.load_classifier(key, run_dir=tmp_path)
    run = inf.MODELS[key].run_dir
    for name in ("config.yaml", "thresholds.json"):
        shutil.copy(run / name, tmp_path / name)
    (tmp_path / "best.pt").write_bytes(b"tampered checkpoint")
    with pytest.raises(inf.ModelLoadError, match="SHA-256"):
        inf.load_classifier(key, run_dir=tmp_path)


def test_checkpoints_match_freeze_record():
    freeze = json.loads((PROJECT / "outputs/final_project/model_selection/model_selection_freeze.json").read_text())
    for key, arch in zip(KEYS, ["DenseNet-121", "ViT-S/16", "CNN-Transformer hybrid"]):
        assert freeze["frozen_models"][arch]["checkpoint"]["sha256"] == inf.MODELS[key].sha256


# ---------------------------------------------------------------- 4, 5, 7: outputs, mapping, thresholds
@pytest.mark.parametrize("key", KEYS)
def test_five_outputs(clfs, key):
    gray, _ = inf.load_image((VAL_IMAGES / "00010649_001.png").read_bytes())
    findings, forward_s = inf.predict(clfs[key], gray)
    p = probs(findings)
    assert [f.name for f in findings] == LABELS and p.shape == (5,)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all() and forward_s > 0


@pytest.mark.parametrize("key", KEYS)
def test_disease_to_output_mapping(clfs, saved, key):
    """For each finding: the validation image this model rated highest for it (saved predictions) must reproduce the
    saved five probabilities in the same order, and the output named after that finding must carry the model's
    highest saved score for it."""
    s = saved[key]
    for j, name in enumerate(LABELS):
        image_id = s[f"p_{name}"].idxmax()
        findings, _, _ = inf.classify_bytes(clfs[key], (VAL_IMAGES / image_id).read_bytes())
        p = probs(findings)
        ref = s.loc[image_id, [f"p_{n}" for n in LABELS]].to_numpy(dtype=float)
        assert np.abs(p - ref).max() < 3e-3, (key, name, p, ref)
        assert findings[j].name == name and abs(findings[j].probability - s[f"p_{name}"].max()) < 3e-3


def test_model_specific_thresholds(clfs):
    for key in KEYS:
        frozen = json.loads((inf.MODELS[key].run_dir / "thresholds.json").read_text())
        assert [round(t, 6) for t in clfs[key].thresholds] == EXPECTED[key]["thr"]
        assert clfs[key].thresholds == [frozen["thresholds"][n] for n in LABELS]
    assert len({tuple(clfs[k].thresholds) for k in KEYS}) == 3  # never shared between models


@pytest.mark.parametrize("key", KEYS)
def test_threshold_rule(clfs, key):
    for image_id in ["00000044_002.png", "00010649_001.png", "00006864_002.png"]:
        findings, _, _ = inf.classify_bytes(clfs[key], (VAL_IMAGES / image_id).read_bytes())
        for f, t in zip(findings, EXPECTED[key]["thr"]):
            assert abs(f.threshold - t) < 5e-7 and f.positive == (f.probability >= f.threshold)


# ---------------------------------------------------------------- 6: preprocessing per model
@pytest.mark.parametrize("key", KEYS)
def test_model_specific_preprocessing(clfs, key):
    from data.dataset import load_grayscale
    from data.transforms import build_transforms
    from utils.config import load_config
    cfg = load_config(inf.MODELS[key].run_dir / "config.yaml")
    assert cfg["data"]["image_size"] == 224 and not cfg["preprocessing"]["clahe"]["enabled"]
    path = VAL_IMAGES / "00000044_002.png"
    ref = build_transforms("eval", cfg["data"], cfg["preprocessing"])(load_grayscale(str(path), 224))
    gray, info = inf.load_image(path.read_bytes())
    ours = clfs[key].transform(inf.model_input(gray, 224)[0])
    stages = inf.preprocessing_stages(path.read_bytes())
    assert torch.equal(ours, ref) and torch.equal(stages["tensor"], ref)
    assert tuple(ref.shape) == (1, 224, 224) and float(ref.min()) >= -1 and float(ref.max()) <= 1
    assert info.notes == [] and stages["tensor_shape"] == (1, 1, 224, 224)


# ---------------------------------------------------------------- 8-11: inference and comparison
def test_inference_and_three_model_comparison(clfs):
    data = (VAL_IMAGES / "00000044_002.png").read_bytes()  # validation image labelled Cardiomegaly
    results = {}
    for key in KEYS:
        findings, info, timing = inf.classify_bytes(clfs[key], data)
        assert info.original_size == (224, 224) and timing["forward_s"] > 0
        results[key] = findings
        assert next(f for f in findings if f.name == "Cardiomegaly").positive  # all three detect it
    rows = inf.agreement(results)
    assert [r["finding"] for r in rows] == LABELS
    by = {r["finding"]: r for r in rows}
    assert by["Cardiomegaly"]["status"] == "All positive"
    assert by["Effusion"]["status"] == "Models differ" and by["Effusion"]["calls"]["hybrid"]  # only the hybrid flags it
    assert by["Pneumonia"]["status"] == "All negative"


# ---------------------------------------------------------------- 18: CPU fallback
def test_cpu_fallback(clfs, monkeypatch):
    monkeypatch.setenv("CXR_DASHBOARD_DEVICE", "cpu")
    assert inf.pick_device().type == "cpu"
    cpu = inf.load_classifier("densenet", device=torch.device("cpu"))
    data = (VAL_IMAGES / "00006864_002.png").read_bytes()
    p_cpu = probs(inf.classify_bytes(cpu, data)[0])
    p_def = probs(inf.classify_bytes(clfs["densenet"], data)[0])
    assert cpu.device.type == "cpu" and np.abs(p_cpu - p_def).max() < 1e-3


# ---------------------------------------------------------------- 12-14: image validation
def test_png_jpeg_rgb_16bit_and_resized_uploads(clfs):
    base = Image.open(VAL_IMAGES / "00000044_002.png").convert("L")
    c = clfs["densenet"]
    p_png = probs(inf.classify_bytes(c, png_bytes(base))[0])
    p_rgb = probs(inf.classify_bytes(c, png_bytes(base.convert("RGB")))[0])
    assert np.allclose(p_png, p_rgb, atol=1e-6)
    for data in (jpeg_bytes(base.convert("RGB")), jpeg_bytes(base.resize((1024, 1024)).convert("RGB")),
                 png_bytes(base.resize((900, 700))),
                 png_bytes(Image.fromarray((np.asarray(base, dtype=np.uint16) * 257).astype(np.uint16)))):
        findings, info, _ = inf.classify_bytes(c, data)
        assert findings[2].name == "Cardiomegaly" and findings[2].positive


@pytest.mark.parametrize("data", [b"", b"plain text, not an image" * 4, b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "truncated",
                                  "tiny", "gif"], ids=["empty", "text", "corrupt-png", "truncated", "tiny", "gif-format"])
def test_invalid_images_rejected(clfs, data):
    if data == "truncated":
        data = (VAL_IMAGES / "00010649_001.png").read_bytes()[:400]
    elif data == "tiny":
        data = png_bytes(Image.new("L", (8, 8), 100))
    elif data == "gif":
        b = io.BytesIO(); Image.new("L", (64, 64), 100).save(b, format="GIF"); data = b.getvalue()
    with pytest.raises(inf.ImageLoadError):
        inf.classify_bytes(clfs["densenet"], data)


# ---------------------------------------------------------------- 15, 16, 19: the Streamlit application
PAGES = ["views/classify.py", "views/comparison.py", "views/results.py"]   # Home is the default page, loaded first
DISCLAIMER = "not intended for clinical diagnosis"


def texts(at) -> list[str]:
    out = [m.value for m in at.markdown] + [c.value for c in at.caption] + [b.label for b in at.button]
    out += [x.value for x in at.error] + [x.value for x in at.info] + [x.label for x in at.tabs]
    return out


def new_app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(DASH / "app.py"), default_timeout=240).run()


def test_all_pages_render_without_ai_branding():
    at = new_app()
    assert not at.exception
    seen = texts(at)
    assert any("PNEUMO" in t and "Intelligent Multi-Disease Classification Using Chest X-Ray Images" in t for t in seen)
    assert any(DISCLAIMER in t for t in texts(at)), "home"
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception and not at.error, page
        assert any(DISCLAIMER in t for t in texts(at)), page      # the medical disclaimer is visible on every page
        seen += texts(at)
    joined = "\n".join(seen)
    assert not re.search(r"\bAI\b|A\.I\.", joined)
    assert "artificial intelligence" not in joined.lower()
    src = "\n".join(p.read_text(encoding="utf-8") for p in [DASH / "app.py", DASH / "ui.py", *DASH.glob("views/*.py")])
    assert not re.search(r"\bAI\b", src)


def test_performance_page_numbers_and_disclosure():
    a = json.loads((DASH / "assets" / "performance.json").read_text())
    want_val = {"macro_auroc": (0.8231, 0.8187, 0.8119), "macro_ap": (0.5353, 0.5245, 0.5153),
                "macro_precision": (0.510, 0.492, 0.466), "macro_recall": (0.568, 0.572, 0.613),
                "macro_f1": (0.534, 0.525, 0.514), "macro_specificity": (0.852, 0.846, 0.811)}
    want_test = {"macro_auroc": (0.7911, 0.7928, 0.7807), "macro_ap": (0.5059, 0.5041, 0.4883),
                 "macro_precision": (0.479, 0.483, 0.445), "macro_recall": (0.542, 0.555, 0.594),
                 "macro_f1": (0.500, 0.506, 0.491), "macro_specificity": (0.797, 0.796, 0.746)}
    for split, want in (("validation", want_val), ("test", want_test)):
        src = pd.read_csv(PROJECT / "outputs/final_project" / ("validation_comparison" if split == "validation"
                                                               else "test_evaluation") / f"{split}_overall_metrics.csv")
        for col, vals in want.items():
            d = 4 if col in ("macro_auroc", "macro_ap") else 3
            got = [a[split]["overall"][k][col] for k in KEYS]
            assert [round(v, d) for v in got] == list(vals), (split, col)
            assert np.allclose(got, src[col].to_numpy())
    at = new_app()
    at.switch_page("views/comparison.py").run()
    joined = "\n".join(texts(at))
    assert "26 October 2026" in joined and "not a fresh, blind, independent test evaluation" in joined
    assert "0.7911" in joined and "0.7928" in joined


def test_classification_flow_switching_comparison_and_reset():
    at = new_app()
    at.switch_page("views/classify.py").run()
    assert at.button(key="classify").disabled and at.button(key="compare").disabled
    png = (VAL_IMAGES / "00006864_002.png").read_bytes()
    at.file_uploader[0].upload("00006864_002.png", png, "image/png").run()
    assert at.session_state["image"]["digest"] == hashlib.sha256(png).hexdigest()
    at.button(key="classify").click().run()
    assert not at.exception and not at.error
    r = at.session_state["results"]["densenet"]
    assert [f["name"] for f in r["findings"]] == LABELS and r["findings"][3]["positive"]  # Effusion
    assert "\n".join(texts(at)).count('class="pn-find') == 5

    # switch model: ViT has no result yet, DenseNet's is kept; classify with ViT
    at.segmented_control(key="model_choice").set_value("vit").run()
    assert "results already available for DenseNet" in "\n".join(texts(at))
    at.button(key="classify").click().run()
    assert at.session_state["results"]["vit"]["findings"][3]["positive"]
    assert set(at.session_state["results"]) == {"densenet", "vit"}

    # compare all three on the same image
    at.button(key="compare").click().run()
    res = at.session_state["results"]
    assert set(res) == set(KEYS) and len({res[k]["digest"] for k in KEYS}) == 1
    joined = "\n".join(texts(at))
    assert "All three models on the same X-ray" in joined and "Agreement does not establish a diagnosis" in joined
    for k in KEYS:
        assert [round(f["threshold"], 6) for f in res[k]["findings"]] == EXPECTED[k]["thr"]

    # a new image (JPEG) clears all previous results
    jpg = jpeg_bytes(Image.open(VAL_IMAGES / "00000044_002.png").convert("RGB"))
    at.file_uploader[0].upload("cardiomegaly.jpg", jpg, "image/jpeg").run()
    assert at.session_state["results"] == {}
    at.button(key="classify").click().run()
    assert at.session_state["results"]["vit"]["findings"][2]["positive"]  # Cardiomegaly

    # reset
    at.button(key="reset").click().run()
    assert at.session_state["image"] is None and at.session_state["results"] == {}
    assert at.file_uploader[0].value is None and at.button(key="classify").disabled


def test_replacing_a_file_keeps_the_new_upload():
    """Browsers report 'no file' for one run while a file is replaced; the replacement must not be discarded."""
    at = new_app()
    at.switch_page("views/classify.py").run()
    first = (VAL_IMAGES / "00006864_002.png").read_bytes()
    at.file_uploader[0].upload("first.png", first, "image/png").run()
    at.button(key="classify").click().run()
    nonce = at.session_state["uploader_nonce"]
    at.file_uploader[0].clear().run()                       # removal (or the transient empty run of a replace)
    assert at.session_state["image"] is None and at.session_state["results"] == {}
    assert at.session_state["uploader_nonce"] == nonce      # the widget is kept
    second = (VAL_IMAGES / "00000044_002.png").read_bytes()
    at.file_uploader[0].upload("second.png", second, "image/png").run()
    assert at.session_state["image"]["name"] == "second.png" and not at.button(key="classify").disabled


def test_invalid_upload_in_app_and_example_image_in_the_pipeline_viewer():
    at = new_app()
    at.switch_page("views/classify.py").run()
    at.file_uploader[0].upload("broken.png", b"not really a png", "image/png").run()
    assert any("could not be read" in x.value for x in at.error) and at.button(key="classify").disabled
    at.button(key="reset").click().run()
    at.switch_page("views/results.py").run()
    at.button(key="example_pre").click().run()
    assert not at.exception and at.session_state["image"]["source"] == "example"
    assert any("After Normalize" in m.value for m in at.markdown)
    at.switch_page("views/classify.py").run()  # the example image carries over to the classification page
    assert at.session_state["image"] is not None and not at.button(key="classify").disabled


# ---------------------------------------------------------------- the four-page structure and its consolidated pages
PERF = json.loads((DASH / "assets" / "performance.json").read_text(encoding="utf-8"))


def test_navigation_is_exactly_four_pages_and_every_link_resolves():
    app_src = (DASH / "app.py").read_text(encoding="utf-8")
    pages = re.findall(r'st\.Page\("([^"]+)",\s*title="([^"]+)"', app_src)
    assert pages == [("views/home.py", "Home"), ("views/classify.py", "X-Ray Classification"),
                     ("views/comparison.py", "Model Comparison"), ("views/results.py", "Dataset & Results")]
    assert sorted(p.name for p in (DASH / "views").glob("*.py")) == ["classify.py", "comparison.py", "home.py", "results.py"]
    registered = {p for p, _ in pages}
    for f in (DASH / "views").glob("*.py"):    # every in-page link points at a registered page
        for target in re.findall(r'st\.page_link\("([^"]+)"', f.read_text(encoding="utf-8")):
            assert target in registered, (f.name, target)


def test_home_page_introduction_key_statistics_and_limitations():
    at = new_app()
    assert not at.exception and not at.error
    joined = "\n".join(texts(at))
    assert "One radiograph, several possible findings" in joined and "28,397 images" in joined
    for k in KEYS:                                             # key statistics tiles: validation macro AUROC
        assert f'{PERF["validation"]["overall"][k]["macro_auroc"]:.4f}' in joined
    assert "Selected final model" in joined and "DenseNet-121 was selected using predefined validation-based criteria" in joined
    assert "0.7928" in joined and "not statistically significant" in joined
    assert "Not clinical" in joined and "not a diagnostic device" in joined
    assert "Ehsaan Abdul Sami" in joined and "shared experimental pipeline" in joined
    assert "identical conditions" not in joined


def test_model_comparison_page_combines_architectures_and_performance():
    at = new_app()
    at.switch_page("views/comparison.py").run()
    assert not at.exception and not at.error
    joined = "\n".join(texts(at))
    assert [t.label for t in at.tabs] == ["DenseNet-121", "Vision Transformer (ViT-S/16)", "Hybrid CNN + Transformer",
                                          "Validation", "Test (retrospective)", "Training history"]
    assert joined.count('class="pn-flow') == 3                                  # the three architecture diagrams
    for k in KEYS:                                                              # architecture / speed / size table
        m = PERF["models"][k]
        for cell in (f'{m["parameters"] / 1e6:.2f}M', f'{m["checkpoint_mib"]:.1f} MiB', f'{m["training_minutes"]:.1f} min'):
            assert cell in joined, (k, cell)
    for must in ("Four dense blocks", "12 encoder blocks", "DenseNet block 4 is not part of the hybrid",
                 "Stability and selection", "AUROC and AP are not accuracy"):
        assert must in joined, must
    for split in ("validation", "test"):                                        # headline metrics with 95% CIs
        for k in KEYS:
            o = PERF[split]["overall"][k]
            assert f'{o["macro_auroc"]:.4f} <small>[{o["macro_auroc_ci_low"]:.4f}, {o["macro_auroc_ci_high"]:.4f}]' in joined
    for k, seed in zip(("42", "43", "44"), ("seed 42", "seed 43", "seed 44")):
        assert f'{PERF["stability"]["densenet_seed_auroc"][k]:.4f}' in joined and seed in joined


def test_dataset_and_results_page_numbers_preprocessing_and_retrospective_label():
    at = new_app()
    at.switch_page("views/results.py").run()
    assert not at.exception and not at.error
    joined = "\n".join(texts(at))
    for n in ("28,397", "9,777", "16,059", "3,802", "8,536", "6,830", "1,708", "1,239"):
        assert n in joined, n
    sp = PERF["dataset"]["splits"]
    assert [sp[k]["images"] for k in ("train", "validation", "test")] == [16059, 3802, 8536]
    assert sum(PERF["dataset"]["patient_overlap"].values()) == 0 and "Patients shared between splits: train–validation 0" in joined
    for must in ("Grayscale", "Resize to 224 × 224", "Tensor and normalise", "Training-only step", "Why patient-level separation matters"):
        assert must in joined, must
    assert [t.label for t in at.tabs] == ["Per disease", "ROC & PR curves"]
    assert "Retrospective test analysis" not in joined                          # validation is the default split
    for r in PERF["validation"]["per_disease"]:                                 # per-finding table = saved results
        assert f'{r["auroc"]:.4f}' in joined and f'{r["threshold"]:.3f}' in joined
    at.segmented_control(key="perf_split").set_value("test").run()
    assert not at.exception
    joined = "\n".join(texts(at))
    assert "Retrospective test analysis" in joined and "not a fresh, blind, independent test evaluation" in joined
    for r in PERF["test"]["per_disease"]:
        assert f'{r["auroc"]:.4f}' in joined
    at.segmented_control(key="curve_split").set_value("test").run()
    assert not at.exception and not at.error
    for split in ("validation", "test"):
        for fig in ("fig07_roc_by_disease", "fig08_pr_by_disease"):
            assert (DASH / "assets" / "figures" / f"{fig}_{split}.png").is_file()


# ---------------------------------------------------------------- 20: no test-set access (keep last)
def test_zz_no_test_split_access_and_no_training_code():
    assert TEST_SPLIT_OPENS == [], TEST_SPLIT_OPENS
    assert "training.train" not in sys.modules and "evaluation.evaluate" not in sys.modules
