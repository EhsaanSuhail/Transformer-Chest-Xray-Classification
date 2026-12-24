"""Disease-level visualisations: ROC and precision–recall curves, heatmaps, F1 comparison, confusion matrices.

    python analysis/generate_visualizations.py

Figures (reports/figures/):
  fig02_roc_curves_validation.png        ROC curves per disease, three models (validation predictions)
  fig03_pr_curves_validation.png         precision–recall curves per disease (validation predictions)
  fig02b_roc_curves_test_final_project.png / fig03b_pr_curves_test_final_project.png
                                         the test-split curve figures generated in the final project phase (2026-11-08),
                                         copied unchanged: new test curves are NOT computed because that would require
                                         loading the test labels again
  fig04_auroc_heatmap.png / fig05_ap_heatmap.png   disease-wise AUROC / AP (validation | test, saved tables)
  fig06_f1_by_disease.png                disease-wise F1 at each model's frozen threshold, with 95% CIs
  fig07_confusion_matrices_validation.png / fig07b_confusion_matrices_test.png   saved confusion counts
Curves are drawn from the saved validation prediction files; their AUROC/AP are checked against the saved metrics.
"""
from __future__ import annotations

import shutil

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

import common as c
from generate_metrics import load_confusion, load_per_disease

plt = c.setup_matplotlib()
SEQ = LinearSegmentedColormap.from_list("pn_seq", ["#f4f8fd", "#9cc3ee", "#2a78d6", "#0d3b73"])


def validation_predictions() -> dict:
    out = {}
    for m in c.MODELS:
        df = c.read_csv(c.OUTPUTS / c.RUN[m] / "validation_predictions.csv")
        out[m] = (df[[f"y_{n}" for n in c.LABELS]].to_numpy().astype(int),
                  df[[f"p_{n}" for n in c.LABELS]].to_numpy().astype(np.float32).astype(np.float64))
    return out


def fig_curves(preds, per, kind):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.2), constrained_layout=True)
    for ax, n in zip(axes.flat, c.LABELS):
        j = c.LABELS.index(n)
        y = preds["densenet"][0][:, j]
        for m in c.MODELS:
            yy, pp = preds[m]
            assert (yy[:, j] == y).all()
            saved = per[(per.split == "validation") & (per.model == m) & (per.finding == n)].iloc[0]
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y, pp[:, j])
                score = roc_auc_score(y, pp[:, j])
                assert abs(score - saved.auroc) < 1e-9, (m, n, score, saved.auroc)
                ax.plot(fpr, tpr, color=c.COLOR[m], ls=c.LINESTYLE[m], label=f"{c.NAME[m]} (AUROC {score:.3f})")
            else:
                prec, rec, _ = precision_recall_curve(y, pp[:, j])
                score = average_precision_score(y, pp[:, j])
                assert abs(score - saved.ap) < 1e-9, (m, n, score, saved.ap)
                ax.plot(rec, prec, color=c.COLOR[m], ls=c.LINESTYLE[m], label=f"{c.NAME[m]} (AP {score:.3f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=c.INK2, lw=1, ls=":")
            ax.set_xlabel("False-positive rate (1 − specificity)"); ax.set_ylabel("True-positive rate (sensitivity)")
            loc = "lower right"
        else:
            ax.axhline(y.mean(), color=c.INK2, lw=1, ls=":")
            ax.set_xlabel("Recall (sensitivity)"); ax.set_ylabel("Precision")
            loc = "lower left" if y.mean() > 0.3 else "upper right"
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
        ax.set_title(f"{n}  ({int(y.sum())} positive / {len(y)} images)", fontweight="bold")
        ax.legend(loc=loc, frameon=False, fontsize=8.5)
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(0, 0.85, "ROC curves" if kind == "roc" else "Precision–recall curves", fontsize=13, fontweight="bold")
    ax.text(0, 0.72, c.SPLIT_TITLE["validation"], color=c.INK2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=c.COLOR[m], ls=c.LINESTYLE[m], lw=2.5, label=c.NAME[m]) for m in c.MODELS],
              loc="center left", bbox_to_anchor=(0, 0.42), frameon=False, fontsize=10)
    ax.text(0, 0.12, "Dotted line: random classifier\n(" + ("diagonal" if kind == "roc" else "precision = prevalence")
            + ").\nTest-split curves: see fig0" + ("2b" if kind == "roc" else "3b") + " (final project figure).",
            color=c.INK2, fontsize=9)
    name = "fig02_roc_curves_validation.png" if kind == "roc" else "fig03_pr_curves_validation.png"
    c.save(fig, name, "Drawn from the saved validation prediction files of each frozen checkpoint; the AUROC/AP in each "
           "legend equals the saved validation metrics.")


def copy_test_curves():
    for src, dst in (("fig07_roc_by_disease_test.png", "fig02b_roc_curves_test_final_project.png"),
                     ("fig08_pr_by_disease_test.png", "fig03b_pr_curves_test_final_project.png")):
        path = c.FINAL / "figures" / src
        c._record(path)
        shutil.copy2(path, c.FIGURES / dst)
        print(f"  copied outputs/final_project/figures/{src} -> reports/figures/{dst} (unchanged)")


def heatmap(per, metric, title, name, vmin, vmax, note):
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.6), constrained_layout=True)
    for ax, split in zip(axes, ("validation", "test")):
        mat = np.array([[per[(per.split == split) & (per.model == m) & (per.finding == n)].iloc[0][metric]
                         for n in c.LABELS] for m in c.MODELS])
        im = ax.imshow(mat, cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
        for i, m in enumerate(c.MODELS):
            col_best = mat.argmax(axis=0)
            for j, n in enumerate(c.LABELS):
                r = per[(per.split == split) & (per.model == m) & (per.finding == n)].iloc[0]
                txt = f"{mat[i, j]:.3f}\n[{r[metric + '_ci_low']:.3f}, {r[metric + '_ci_high']:.3f}]"
                frac = (mat[i, j] - vmin) / (vmax - vmin)
                ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                        fontweight="bold" if col_best[j] == i else "normal", color="white" if frac > 0.55 else c.INK)
        ax.set_xticks(range(5), c.LABELS)
        ax.set_yticks(range(3), [c.NAME[m] for m in c.MODELS])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(c.SPLIT_TITLE[split], loc="left", fontweight="bold", fontsize=10)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label(title)
    fig.suptitle(f"Disease-wise {title} (bold = best model for that finding; 95% CI in brackets)", x=0.0, ha="left",
                 fontweight="bold")
    c.save(fig, name, note + " " + c.RETRO_NOTE)


def fig_f1(per):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True, constrained_layout=True)
    x = np.arange(5)
    w = 0.26
    for ax, split in zip(axes, ("validation", "test")):
        for i, m in enumerate(c.MODELS):
            rows = [per[(per.split == split) & (per.model == m) & (per.finding == n)].iloc[0] for n in c.LABELS]
            v = np.array([r.f1 for r in rows])
            err = [v - np.array([r.f1_ci_low for r in rows]), np.array([r.f1_ci_high for r in rows]) - v]
            bars = ax.bar(x + (i - 1) * w, v, w, color=c.COLOR[m], label=c.NAME[m], edgecolor="white", linewidth=1.5,
                          yerr=err, error_kw={"elinewidth": 1, "ecolor": c.INK, "capsize": 2})
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=7,
                        color="white", rotation=90)
        ax.set_xticks(x, c.LABELS)
        ax.set_ylim(0, 1)
        ax.set_ylabel("F1 score at the frozen threshold")
        ax.set_title(c.SPLIT_TITLE[split], loc="left", fontweight="bold", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, loc="upper left", ncol=3)
    fig.suptitle("Disease-wise F1 score (95% patient-bootstrap CI)", x=0.0, ha="left", fontweight="bold")
    c.save(fig, "fig06_f1_by_disease.png", "Each model uses its own validation-selected thresholds (F1-maximising on "
           "validation, frozen), so validation F1 is optimistic. " + c.RETRO_NOTE)


def fig_confusion(conf, split):
    fig, axes = plt.subplots(3, 5, figsize=(15, 9.4), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list("cm", ["#f4f8fd", "#2a78d6", "#0d3b73"])
    for i, m in enumerate(c.MODELS):
        for j, n in enumerate(c.LABELS):
            ax = axes[i, j]
            r = conf[(conf.split == split) & (conf.model == m) & (conf.finding == n)].iloc[0]
            mat = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=float)
            frac = mat / mat.sum(axis=1, keepdims=True)
            ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
            for (u, v), cnt in np.ndenumerate(mat):
                tag = [["TN", "FP"], ["FN", "TP"]][u][v]
                ax.text(v, u, f"{tag}\n{int(cnt):,}\n{frac[u, v]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if frac[u, v] > 0.55 else c.INK)
            ax.set_xticks([0, 1], ["pred −", "pred +"]); ax.set_yticks([0, 1], ["true −", "true +"])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(n, fontweight="bold")
            if j == 0:
                ax.set_ylabel(c.NAME[m], fontweight="bold")
            ax.set_xlabel(f"threshold {r.threshold:.3f}", fontsize=8, color=c.INK2)
    fig.suptitle(f"Confusion matrices at the frozen validation-selected thresholds — {c.SPLIT_TITLE[split]}\n"
                 "Shading = share of the true class (row); counts are images.", x=0.0, ha="left", fontweight="bold")
    name = "fig07_confusion_matrices_validation.png" if split == "validation" else "fig07b_confusion_matrices_test.png"
    c.save(fig, name, "Counts from the saved confusion-matrix tables of the final project. "
           + (c.RETRO_NOTE if split == "test" else ""))


def main() -> int:
    per, conf = load_per_disease(), load_confusion()
    preds = validation_predictions()
    fig_curves(preds, per, "roc")
    fig_curves(preds, per, "pr")
    copy_test_curves()
    heatmap(per, "auroc", "AUROC", "fig04_auroc_heatmap.png", 0.5, 1.0,
            "Colour scale from 0.5 (random classifier) to 1.0 (perfect).")
    heatmap(per, "ap", "average precision (AP)", "fig05_ap_heatmap.png", 0.0, 1.0,
            "AP depends strongly on prevalence (chance level = prevalence: Pneumonia 4–7%, Effusion 43–55%).")
    fig_f1(per)
    fig_confusion(conf, "validation")
    fig_confusion(conf, "test")
    c.write_sources("visualization_sources.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
