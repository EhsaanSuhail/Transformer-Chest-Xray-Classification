"""Shared paths, labels, styling and guarded file access for the analysis scripts.

Research-integrity guard: ``read_csv``/``read_json`` refuse any file under the dataset's test split and any
``test_predictions.csv`` (those files contain test labels). Test-split information is used only through the
aggregate tables saved by the final project (metrics, confidence intervals, confusion counts), and every
test-derived figure is labelled as a RETROSPECTIVE analysis of predictions generated on 2026-10-26.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
OUTPUTS = PROJECT / "outputs"
FINAL = OUTPUTS / "final_project"
VALCMP = FINAL / "validation_comparison"
TESTEVAL = FINAL / "test_evaluation"
REPORTS = PROJECT / "reports"
FIGURES = REPORTS / "figures"
DATASET_TEST = os.path.normcase(os.path.abspath(os.path.join(
    os.environ.get("CXR_DATA_ROOT", str(PROJECT.parent / "CXR_5_Disease")), "test")))

LABELS = ["Pneumonia", "Atelectasis", "Cardiomegaly", "Effusion", "Fibrosis"]
MODELS = ["densenet", "vit", "hybrid"]
ARCH = {"densenet": "DenseNet-121", "vit": "ViT-S/16", "hybrid": "CNN-Transformer hybrid"}   # names in saved CSVs
NAME = {"densenet": "DenseNet-121", "vit": "ViT-S/16", "hybrid": "Hybrid CNN–Transformer"}    # names on figures
RUN = {"densenet": "cnn_bce_20261026-171105", "vit": "vit_bce_20261026-173948",
       "hybrid": "hybrid_bce_20261026-181516"}
KEY_OF = {v: k for k, v in ARCH.items()}
# Categorical palette validated for colour-vision deficiency (same as the research report); line style and marker
# are a second, colour-independent encoding.
COLOR = {"densenet": "#2a78d6", "vit": "#eb6834", "hybrid": "#1baf7a"}
LINESTYLE = {"densenet": "-", "vit": "--", "hybrid": "-."}
MARKER = {"densenet": "o", "vit": "s", "hybrid": "D"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SPLIT_TITLE = {"validation": "Validation split (3,802 images, 1,708 patients)",
               "test": "Test split — retrospective analysis (8,536 images, 1,239 patients)"}
RETRO_NOTE = ("Test results: retrospective analysis of predictions generated on 26 Oct 2026, before model selection; "
              "not a fresh blind test evaluation.")
DPI = 300
_sources: dict[str, str] = {}


def _guard(path: Path) -> Path:
    p = os.path.normcase(os.path.abspath(path))
    if p == DATASET_TEST or p.startswith(DATASET_TEST + os.sep) or Path(p).name == "test_predictions.csv":
        raise PermissionError(f"refused: {path} contains test labels; use the saved aggregate tables instead")
    return Path(path)


def _record(path: Path) -> None:
    try:
        rel = str(Path(path).resolve().relative_to(PROJECT))
    except ValueError:
        rel = str(path)
    _sources[rel] = hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path: Path, **kw) -> pd.DataFrame:
    path = _guard(path)
    _record(path)
    return pd.read_csv(path, **kw)


def read_json(path: Path) -> dict:
    path = _guard(path)
    _record(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sources() -> dict[str, str]:
    return dict(sorted(_sources.items()))


def model_col(df: pd.DataFrame, col: str = "architecture") -> pd.DataFrame:
    """Add a ``model`` key column (densenet / vit / hybrid) to a saved table."""
    df = df.copy()
    df["model"] = df[col].map(KEY_OF)
    if df["model"].isna().any():
        raise ValueError(f"unknown architecture names: {sorted(df.loc[df['model'].isna(), col].unique())}")
    return df


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": "#bdbcb6", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
    })
    return plt


def save(fig, name: str, footnote: str | None = None) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    if footnote:
        fig.text(0.0, -0.02, footnote, fontsize=8, color=INK2, ha="left", va="top", wrap=True)
    path = FIGURES / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  wrote reports/figures/{name}")
    return path


def write_sources(name: str) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / name).write_text(json.dumps(sources(), indent=2), encoding="utf-8")
