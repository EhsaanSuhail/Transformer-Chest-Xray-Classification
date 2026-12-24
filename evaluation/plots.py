"""Static PNG figures: training curves, ROC and precision-recall curves, confusion matrices.

Style: categorical colours in a fixed, colour-blind-validated order (one colour
per model/series, never per rank), solid hairline grids, text in ink colours, and
a one-hue sequential ramp for confusion matrices. Every plotted value is also
exported to CSV/JSON, which serves as the table view.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from data.dataset import LABELS  # noqa: E402
from evaluation.metrics import safe_ap, safe_auroc  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # categorical slots 1-5, fixed order
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DPI = 150

STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK_2,
    "lines.linewidth": 1.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "text.color": INK, "figure.titlesize": 11,
}

Series = Mapping[str, tuple[np.ndarray, np.ndarray]]  # name -> (y_true [N,5], y_prob [N,5])


def _finding_axes(title: str):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0), constrained_layout=True)
    axes.flat[-1].axis("off")  # five findings in a 2x3 grid
    fig.suptitle(title, color=INK)
    return fig, axes.flat[:5]


def _save(fig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_roc_curves(series: Series, path: str | Path, title: str, labels: Sequence[str] = LABELS) -> None:
    """One panel per finding; one line per entry in ``series`` (e.g. per model)."""
    with plt.rc_context(STYLE):
        fig, axes = _finding_axes(title)
        for j, (ax, name) in enumerate(zip(axes, labels)):
            ax.plot([0, 1], [0, 1], color=AXIS, linewidth=0.6)  # chance level
            values = []
            for (series_name, (y_true, y_prob)), color in zip(series.items(), SERIES):
                y, p = y_true[:, j], y_prob[:, j]
                auc = safe_auroc(y, p)
                values.append(auc)
                if np.isfinite(auc):
                    fpr, tpr, _ = roc_curve(y, p)
                    ax.plot(fpr, tpr, color=color, label=f"{series_name}  {auc:.3f}")
            if len(series) == 1:
                ax.set_title(f"{name}  (AUROC {values[0]:.3f})")
            else:
                ax.set_title(name)
                ax.legend(loc="lower right", title="AUROC", title_fontsize=8)
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="True positive rate")
            ax.set_aspect("equal")
        _save(fig, path)


def plot_pr_curves(series: Series, path: str | Path, title: str, labels: Sequence[str] = LABELS) -> None:
    """Precision-recall per finding; the hairline marks prevalence (a random classifier's AP)."""
    with plt.rc_context(STYLE):
        fig, axes = _finding_axes(title)
        for j, (ax, name) in enumerate(zip(axes, labels)):
            values, prevalence = [], None
            for (series_name, (y_true, y_prob)), color in zip(series.items(), SERIES):
                y, p = y_true[:, j], y_prob[:, j]
                prevalence = float(np.mean(y))
                ap = safe_ap(y, p)
                values.append(ap)
                if np.isfinite(ap):
                    precision, recall, _ = precision_recall_curve(y, p)
                    ax.plot(recall, precision, color=color, drawstyle="steps-post", label=f"{series_name}  {ap:.3f}")
            if prevalence is not None:
                ax.axhline(prevalence, color=AXIS, linewidth=0.6)
                ax.annotate(f"prevalence {prevalence:.3f}", (1.0, prevalence), xytext=(-2, 3),
                            textcoords="offset points", ha="right", va="bottom", fontsize=7, color=MUTED)
            if len(series) == 1:
                ax.set_title(f"{name}  (AP {values[0]:.3f})")
            else:
                ax.set_title(name)
                ax.legend(loc="upper right", title="AP", title_fontsize=8)
            ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
        _save(fig, path)


def _text_color(rgb: tuple[float, float, float]) -> str:
    """White or ink, whichever has more contrast against the cell colour."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "white" if luminance < 0.187 else INK


def plot_confusion_matrices(metrics: dict, path: str | Path, title: str, labels: Sequence[str] = LABELS) -> None:
    """2x2 matrix per finding at its decision threshold; colour = share of the true class."""
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(labels), figsize=(2.6 * len(labels), 3.2), constrained_layout=True)
        for ax, name in zip(axes, labels):
            m = metrics["per_label"][name]
            counts = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
            rates = counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None)
            ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, f"{counts[r, c]:,}\n{rates[r, c]:.1%}", ha="center", va="center", fontsize=8,
                            color=_text_color(to_rgb(cmap(rates[r, c]))))
            ax.set_xticks([0, 1], ["pred neg", "pred pos"])
            ax.set_yticks([0, 1], ["true neg", "true pos"])
            ax.tick_params(length=0)
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f"{name}\nthreshold {m['threshold']:.3f}", fontsize=9)
        fig.suptitle(title, color=INK)
        _save(fig, path)


def plot_training_curves(history: pd.DataFrame, path: str | Path, title: str) -> None:
    """Loss (train vs validation) and validation macro AUROC/AP per epoch, as two separate axes."""
    marker = {"marker": "o", "markersize": 4, "markeredgecolor": SURFACE, "markeredgewidth": 1.0} \
        if len(history) <= 40 else {}
    with plt.rc_context(STYLE):
        fig, (ax_loss, ax_score) = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
        ax_loss.plot(history["epoch"], history["train_loss"], color=SERIES[0], label="train", **marker)
        ax_loss.plot(history["epoch"], history["val_loss"], color=SERIES[1], label="validation", **marker)
        ax_loss.set(xlabel="Epoch", ylabel="Loss (training criterion)", title="Loss")
        ax_loss.legend()

        ax_score.plot(history["epoch"], history["val_macro_auroc"], color=SERIES[0], label="macro AUROC", **marker)
        ax_score.plot(history["epoch"], history["val_macro_ap"], color=SERIES[1], label="macro AP", **marker)
        best = history["val_macro_auroc"].idxmax()
        best_epoch, best_value = history.loc[best, "epoch"], history.loc[best, "val_macro_auroc"]
        ax_score.annotate(f"best {best_value:.3f} (epoch {best_epoch})", (best_epoch, best_value),
                          xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=INK_2)
        ax_score.set(xlabel="Epoch", ylabel="Validation score", title="Validation macro AUROC and AP")
        ax_score.legend(loc="lower right")
        for ax in (ax_loss, ax_score):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.suptitle(title, color=INK)
        _save(fig, path)
