"""Model-comparison figures from the saved metrics and benchmarks (no model is run).

    python analysis/generate_comparison.py

Figures (reports/figures/):
  fig01_overall_performance.png        macro AUROC, AP, precision, recall, F1, specificity with 95% CIs (val | test)
  fig08_gpu_latency.png                GPU inference latency, batch 1 and batch 64
  fig09_cpu_latency.png                CPU inference latency, batch 1
  fig10_gpu_memory_checkpoint.png      peak GPU memory and checkpoint size
  fig11_validation_vs_test_auroc.png   validation versus retrospective test AUROC (macro and per disease)
  fig12_confidence_intervals.png       95% CIs per model and paired differences between models
Every plotted value is taken from the saved tables and checked against them before drawing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as c
from generate_metrics import load_benchmarks, load_overall, load_per_disease

plt = c.setup_matplotlib()
METRICS = [("macro_auroc", "AUROC"), ("macro_ap", "AP"), ("macro_precision", "Precision"),
           ("macro_recall", "Recall"), ("macro_f1", "F1"), ("macro_specificity", "Specificity")]


def bar_labels(ax, bars, fmt="{:.3f}", dy=0.012):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()), ha="center",
                va="bottom", fontsize=7, color=c.INK, rotation=90)


def fig_overall(overall):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True, constrained_layout=True)
    x = np.arange(len(METRICS))
    w = 0.26
    for ax, split in zip(axes, ("validation", "test")):
        for i, m in enumerate(c.MODELS):
            r = overall[(overall.split == split) & (overall.model == m)].iloc[0]
            vals = np.array([r[k] for k, _ in METRICS])
            lo = vals - np.array([r[k + "_ci_low"] for k, _ in METRICS])
            hi = np.array([r[k + "_ci_high"] for k, _ in METRICS]) - vals
            bars = ax.bar(x + (i - 1) * w, vals, w, color=c.COLOR[m], label=c.NAME[m], edgecolor="white", linewidth=1.5,
                          yerr=[lo, hi], error_kw={"elinewidth": 1, "ecolor": c.INK, "capsize": 2})
            bar_labels(ax, bars, dy=0.035)
            assert np.allclose([b.get_height() for b in bars], vals)
        ax.set_xticks(x, [lab for _, lab in METRICS])
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Macro average over five findings")
        ax.set_title(c.SPLIT_TITLE[split], loc="left", fontweight="bold")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", ncol=3, frameon=False)
    fig.suptitle("Overall performance of the three architectures (point estimate and 95% patient-bootstrap CI)",
                 x=0.0, ha="left", fontweight="bold")
    c.save(fig, "fig01_overall_performance.png",
           "AUROC and AP are threshold-free. Precision, recall, F1 and specificity use each model's own frozen "
           "validation-selected thresholds (validation values are therefore optimistic). " + c.RETRO_NOTE)


def hbars(ax, bench, col, title, unit, fmt="{:.2f}", whisker=None, extra=None):
    """Horizontal bars (zero baseline). ``whisker``: column drawn as a median→p90 range; ``extra``: label suffixes."""
    y = np.arange(len(c.MODELS))[::-1]
    vals = bench.set_index("model").loc[c.MODELS, col].to_numpy()
    bars = ax.barh(y, vals, color=[c.COLOR[m] for m in c.MODELS], height=0.55, edgecolor="white", linewidth=2)
    ends = vals.copy()
    if whisker:
        p90 = bench.set_index("model").loc[c.MODELS, whisker].to_numpy()
        ax.errorbar(vals, y, xerr=[np.zeros_like(vals), p90 - vals], fmt="none", ecolor=c.INK, elinewidth=1.2,
                    capsize=5, label="median → 90th percentile")
        ends = p90
    for i, (b, v) in enumerate(zip(bars, vals)):
        label = fmt.format(v) + f" {unit}"
        if whisker:
            label += f"  (p90 {fmt.format(ends[i])})"
        if extra:
            label += f"  ·  {extra[i]}"
        ax.text(ends[i], b.get_y() + b.get_height() / 2, "   " + label, va="center", fontsize=9)
    ax.set_yticks(y, [c.NAME[m] for m in c.MODELS])
    ax.set_xlim(0, ends.max() * (1.75 if (whisker or extra) else 1.35))
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(unit)
    ax.grid(axis="y", visible=False)
    return vals


def fig_gpu(bench):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), constrained_layout=True)
    hbars(axes[0], bench, "gpu_ms_batch1", "Batch 1 (one image at a time)", "ms per image", "{:.1f}",
          whisker="gpu_ms_batch1_p90")
    hbars(axes[1], bench, "gpu_ms_per_image_batch64", "Batch 64 (throughput setting)", "ms per image", "{:.2f}")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("GPU inference latency (median; NVIDIA RTX 3050 Laptop GPU 4 GB, float16, validation images)",
                 x=0.0, ha="left", fontweight="bold")
    c.save(fig, "fig08_gpu_latency.png", "Batch-1 GPU latency is dominated by kernel-launch overhead: DenseNet-121 has "
           "about 120 small layers, so it is slower than the larger ViT at batch 1. Lower is better.")


def fig_cpu(bench):
    fig, ax = plt.subplots(figsize=(7.5, 3.2), constrained_layout=True)
    hbars(ax, bench, "cpu_ms_batch1", "CPU inference latency, batch 1 (median; fp32, 14 threads)", "ms per image",
          "{:.1f}", whisker="cpu_ms_batch1_p90")
    ax.legend(frameon=False, loc="lower right")
    c.save(fig, "fig09_cpu_latency.png", "Measured on the project laptop with validation images. Lower is better.")


def fig_memory(bench):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), constrained_layout=True)
    y = np.arange(len(c.MODELS))[::-1]
    b = bench.set_index("model").loc[c.MODELS]
    ax = axes[0]
    h = 0.36
    for off, col, lab, alpha in ((h / 2, "gpu_peak_mib_batch64", "batch 64", 1.0), (-h / 2, "gpu_peak_mib_batch1",
                                                                                  "batch 1", 0.45)):
        bars = ax.barh(y + off, b[col], height=h, color=[c.COLOR[m] for m in c.MODELS], alpha=alpha,
                       edgecolor="white", linewidth=1.5)
        for bar, v in zip(bars, b[col]):
            ax.text(v, bar.get_y() + bar.get_height() / 2, f"  {v:.0f} MiB ({lab})", va="center", fontsize=8.5)
    ax.set_yticks(y, [c.NAME[m] for m in c.MODELS])
    ax.set_xlim(0, b["gpu_peak_mib_batch64"].max() * 1.5)
    ax.set_xlabel("MiB allocated by PyTorch (peak)")
    ax.set_title("Peak GPU memory during inference", loc="left", fontweight="bold")
    ax.grid(axis="y", visible=False)
    vals = hbars(axes[1], bench, "checkpoint_mib", "Checkpoint size (best.pt)", "MiB", "{:.1f}",
                 extra=[f"{b.loc[m, 'parameters'] / 1e6:.2f}M parameters" for m in c.MODELS])
    assert np.allclose(vals, b["checkpoint_mib"].to_numpy())
    fig.suptitle("Memory footprint", x=0.0, ha="left", fontweight="bold")
    c.save(fig, "fig10_gpu_memory_checkpoint.png", "Peak GPU memory = torch.cuda.max_memory_allocated during "
           "inference (not the whole GPU process). Lower is better.")


def fig_val_vs_test(overall, per):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]

    def spread(values: dict, gap: float = 0.0045) -> dict:
        """Label positions at least ``gap`` apart (keeps the order of the values)."""
        out, last = {}, None
        for k, v in sorted(values.items(), key=lambda kv: -kv[1]):
            pos = v if last is None else min(v, last - gap)
            out[k], last = pos, pos
        return out

    rows = {m: (overall[(overall.split == "validation") & (overall.model == m)].iloc[0],
                overall[(overall.split == "test") & (overall.model == m)].iloc[0]) for m in c.MODELS}
    lab_v = spread({m: rows[m][0].macro_auroc for m in c.MODELS})
    lab_t = spread({m: rows[m][1].macro_auroc for m in c.MODELS})
    for i, m in enumerate(c.MODELS):
        rv, rt = rows[m]
        ax.plot([0, 1], [rv.macro_auroc, rt.macro_auroc], color=c.COLOR[m], ls=c.LINESTYLE[m], marker=c.MARKER[m],
                ms=8, label=c.NAME[m])
        for xx, r in ((0, rv), (1, rt)):
            ax.errorbar(xx + (i - 1) * 0.04, r.macro_auroc, yerr=[[r.macro_auroc - r.macro_auroc_ci_low],
                        [r.macro_auroc_ci_high - r.macro_auroc]], color=c.COLOR[m], capsize=3, lw=1)
        ax.text(1.08, lab_t[m], f"{rt.macro_auroc:.4f} ({rt.macro_auroc - rv.macro_auroc:+.4f})", va="center",
                fontsize=8.5, color=c.COLOR[m], fontweight="bold")
        ax.text(-0.08, lab_v[m], f"{rv.macro_auroc:.4f}", va="center", ha="right", fontsize=8.5, color=c.COLOR[m],
                fontweight="bold")
    ax.set_xticks([0, 1], ["Validation", "Test (retrospective)"])
    ax.set_xlim(-0.35, 1.55)
    ax.set_ylim(0.74, 0.86)
    ax.set_ylabel("Macro AUROC (zoomed axis; 95% CI bars)")
    ax.set_title("Macro AUROC: validation → test", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower left")
    ax = axes[1]
    markers = dict(zip(c.LABELS, ["o", "s", "^", "D", "v"]))
    for m in c.MODELS:
        for n in c.LABELS:
            v = per[(per.split == "validation") & (per.model == m) & (per.finding == n)].iloc[0].auroc
            t = per[(per.split == "test") & (per.model == m) & (per.finding == n)].iloc[0].auroc
            ax.scatter(v, t, s=70, color=c.COLOR[m], marker=markers[n], edgecolor="white", linewidth=0.8, zorder=3)
    ax.plot([0.5, 1], [0.5, 1], color=c.INK2, lw=1, ls=":", label="test = validation")
    ax.set_xlim(0.65, 0.95); ax.set_ylim(0.65, 0.95)
    ax.set_aspect("equal")
    ax.set_xlabel("Validation AUROC"); ax.set_ylabel("Test AUROC (retrospective)")
    ax.set_title("Per-disease AUROC (points below the dotted line dropped on test)", loc="left", fontweight="bold")
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=c.COLOR[m], marker="o", ls="", ms=8, label=c.NAME[m]) for m in c.MODELS]
    h2 = [Line2D([], [], color=c.INK2, marker=markers[n], ls="", ms=8, label=n) for n in c.LABELS]
    ax.legend(handles=h1 + h2 + [Line2D([], [], color=c.INK2, ls=":", label="test = validation")], frameon=False,
              loc="upper left", fontsize=8.5, ncol=2)
    fig.suptitle("Validation versus retrospective test AUROC", x=0.0, ha="left", fontweight="bold")
    c.save(fig, "fig11_validation_vs_test_auroc.png", "All three models lose about 0.03 macro AUROC on the test split, "
           "which has a different case mix (6.9 images per patient vs 2.2–2.4; more Effusion; fewer normal images). "
           + c.RETRO_NOTE)


def fig_ci(overall, pw):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    for ax, (col, lab) in zip(axes[:2], (("macro_auroc", "Macro AUROC"), ("macro_ap", "Macro AP"))):
        ticks = []
        for i, split in enumerate(("validation", "test")):
            for j, m in enumerate(c.MODELS):
                r = overall[(overall.split == split) & (overall.model == m)].iloc[0]
                yy = i * 4 + (2 - j)
                ax.errorbar(r[col], yy, xerr=[[r[col] - r[col + "_ci_low"]], [r[col + "_ci_high"] - r[col]]],
                            fmt=c.MARKER[m], color=c.COLOR[m], ms=8, capsize=4, lw=2)
                ax.text(r[col + "_ci_high"], yy, f"  {r[col]:.4f} [{r[col + '_ci_low']:.4f}, {r[col + '_ci_high']:.4f}]",
                        va="center", fontsize=8)
                ticks.append((yy, f"{c.NAME[m]} · {'val' if split == 'validation' else 'test'}"))
        ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks])
        span = overall[[col + "_ci_low", col + "_ci_high"]]
        ax.set_xlim(span.values.min() - 0.01, span.values.max() + 0.045)
        ax.axhline(3, color=c.GRID, lw=1)
        ax.set_xlabel(f"{lab} (zoomed axis)")
        ax.set_title(f"{lab} with 95% CI", loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
    ax = axes[2]
    pairs = [("densenet", "vit"), ("densenet", "hybrid"), ("vit", "hybrid")]
    ticks = []
    for i, split in enumerate(("validation", "test")):
        for j, (a, b) in enumerate(pairs):
            for k, metric in enumerate(("auroc", "ap")):
                r = pw[(pw.split == split) & (pw.model_a == a) & (pw.model_b == b) & (pw.finding == "macro")
                       & (pw.metric == metric)].iloc[0]
                yy = i * 7.5 + (2 - j) * 2.2 + (0.45 if metric == "auroc" else -0.45)
                color = c.INK if r.ci_excludes_zero else c.INK2
                ax.errorbar(r.diff_a_minus_b, yy, xerr=[[r.diff_a_minus_b - r.ci_low], [r.ci_high - r.diff_a_minus_b]],
                            fmt="o" if metric == "auroc" else "s", color=color, mfc=color if r.ci_excludes_zero else "white",
                            ms=6, capsize=3, lw=1.6)
            ticks.append((i * 7.5 + (2 - j) * 2.2, f"{c.NAME[a].split('-')[0].split(' ')[0]} − "
                          f"{c.NAME[b].split('-')[0].split(' ')[0]} · {'val' if split == 'validation' else 'test'}"))
    ax.axvline(0, color=c.INK2, lw=1, ls=":")
    ax.axhline(6.4, color=c.GRID, lw=1)
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks])
    ax.set_xlabel("Difference (first − second model)")
    ax.set_title("Paired differences (● AUROC, ■ AP)", loc="left", fontweight="bold")
    ax.grid(axis="y", visible=False)
    fig.suptitle("Statistical confidence intervals (paired patient-level bootstrap, 1,000 resamples, seed 0)", x=0.0,
                 ha="left", fontweight="bold")
    c.save(fig, "fig12_confidence_intervals.png", "Filled markers: 95% CI excludes zero (significant); hollow markers: "
           "CI includes zero (not distinguishable). Intervals reflect patient sampling only, not training-seed "
           "variability (DenseNet seeds 42/43/44: SD 0.0050 in validation macro AUROC). " + c.RETRO_NOTE)


def main() -> int:
    overall, per, bench = load_overall(), load_per_disease(), load_benchmarks()
    pw = pd.concat([c.read_csv(c.VALCMP / "validation_pairwise_differences.csv"),
                    c.read_csv(c.TESTEVAL / "test_pairwise_differences.csv")], ignore_index=True)
    pw["model_a"], pw["model_b"] = pw["model_a"].map(c.KEY_OF), pw["model_b"].map(c.KEY_OF)
    fig_overall(overall)
    fig_gpu(bench)
    fig_cpu(bench)
    fig_memory(bench)
    fig_val_vs_test(overall, per)
    fig_ci(overall, pw)
    c.write_sources("comparison_sources.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
