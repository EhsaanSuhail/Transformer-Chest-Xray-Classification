"""Statistical analysis of the three-architecture comparison, from saved results only.

    python analysis/statistical_analysis.py

1. Paired patient-level bootstrap differences between models (saved by the final project for validation and the
   retrospective test analysis; 1,000 resamples, seed 0, same resamples for all models).
2. Independent reproducibility check: the validation bootstrap is re-run here from the saved VALIDATION prediction
   files with the same procedure, and must reproduce the saved validation CIs. (No test labels are read: the test
   CIs are taken from the saved aggregate tables only.)
3. Training-seed variability of the DenseNet-121 baseline configuration (validation, experiment registry).
Writes: reports/pairwise_differences.csv, reports/bootstrap_reproducibility.csv, reports/statistical_analysis.md,
        reports/statistical_sources.json
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import common as c

sys.path.insert(0, str(c.PROJECT))
from evaluation.metrics import safe_ap, safe_auroc  # noqa: E402  (the project's own metric functions)

N_BOOT, SEED = 1000, 0


def pairwise() -> pd.DataFrame:
    parts = []
    for split, folder in (("validation", c.VALCMP), ("test", c.TESTEVAL)):
        d = c.read_csv(folder / f"{split}_pairwise_differences.csv")
        d["model_a"], d["model_b"] = d["model_a"].map(c.KEY_OF), d["model_b"].map(c.KEY_OF)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def rerun_validation_bootstrap() -> pd.DataFrame:
    """Re-run the paired patient bootstrap on the saved validation predictions (macro AUROC / AP)."""
    preds = {m: c.read_csv(c.OUTPUTS / c.RUN[m] / "validation_predictions.csv") for m in c.MODELS}
    base = preds["densenet"]
    for m in c.MODELS[1:]:
        assert (preds[m]["image_id"].to_numpy() == base["image_id"].to_numpy()).all()
    y = base[[f"y_{n}" for n in c.LABELS]].to_numpy().astype(int)
    p = {m: preds[m][[f"p_{n}" for n in c.LABELS]].to_numpy().astype(np.float32).astype(np.float64) for m in c.MODELS}
    _, group = np.unique(base["patient_id"].astype(str).to_numpy(), return_inverse=True)
    order = np.argsort(group, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(group))[:-1])
    rng = np.random.default_rng(SEED)

    def macro(yy, pp):
        return (float(np.nanmean([safe_auroc(yy[:, j], pp[:, j]) for j in range(5)])),
                float(np.nanmean([safe_ap(yy[:, j], pp[:, j]) for j in range(5)])))

    boot = {m: [] for m in c.MODELS}
    for _ in range(N_BOOT):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        for m in c.MODELS:
            boot[m].append(macro(y[idx], p[m][idx]))
    saved = c.model_col(c.read_csv(c.VALCMP / "validation_overall_metrics.csv")).set_index("model")
    rows = []
    for m in c.MODELS:
        b = np.array(boot[m])
        point = macro(y, p[m])
        for j, metric in enumerate(("auroc", "ap")):
            lo, hi = np.percentile(b[:, j], [2.5, 97.5])
            s = saved.loc[m]
            rows.append({"model": m, "metric": metric, "point_recomputed": point[j], "point_saved": s[f"macro_{metric}"],
                         "ci_low_recomputed": lo, "ci_low_saved": s[f"macro_{metric}_ci_low"],
                         "ci_high_recomputed": hi, "ci_high_saved": s[f"macro_{metric}_ci_high"]})
    for a, bb in (("densenet", "vit"), ("densenet", "hybrid"), ("vit", "hybrid")):
        for j, metric in enumerate(("auroc", "ap")):
            d = np.array(boot[a])[:, j] - np.array(boot[bb])[:, j]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"model": f"{a}-{bb}", "metric": f"diff_{metric}", "ci_low_recomputed": lo, "ci_high_recomputed": hi})
    return pd.DataFrame(rows)


def main() -> int:
    c.REPORTS.mkdir(parents=True, exist_ok=True)
    pw = pairwise()
    keep = pw[pw["metric"].isin(["auroc", "ap", "f1"])]
    keep.to_csv(c.REPORTS / "pairwise_differences.csv", index=False)

    print("  re-running the validation bootstrap from saved validation predictions (1,000 resamples)...")
    rep = rerun_validation_bootstrap()
    # pairwise CIs from the re-run must equal the saved pairwise validation CIs
    for _, r in rep[rep.metric.str.startswith("diff_")].iterrows():
        a, b = r["model"].split("-")
        s = pw[(pw.split == "validation") & (pw.model_a == a) & (pw.model_b == b) & (pw.finding == "macro")
               & (pw.metric == r["metric"][5:])].iloc[0]
        rep.loc[r.name, "ci_low_saved"], rep.loc[r.name, "ci_high_saved"] = s["ci_low"], s["ci_high"]
    def row_diff(r) -> float:
        pairs = [("ci_low_recomputed", "ci_low_saved"), ("ci_high_recomputed", "ci_high_saved"),
                 ("point_recomputed", "point_saved")]
        return max(abs(r[x] - r[y]) for x, y in pairs if pd.notna(r.get(x)) and pd.notna(r.get(y)))

    rep["max_abs_difference"] = rep.apply(row_diff, axis=1)
    rep.to_csv(c.REPORTS / "bootstrap_reproducibility.csv", index=False)
    worst = float(rep["max_abs_difference"].max())
    if worst > 1e-9:
        raise SystemExit(f"validation bootstrap did not reproduce the saved CIs (max difference {worst})")
    print(f"  check: validation bootstrap reproduced the saved CIs exactly (max difference {worst:.1e})")

    reg = c.read_csv(c.OUTPUTS / "experiment_registry.csv")
    seeds = reg[reg["run"].isin(["cnn_bce_20261026-171105", "D1_baseline_s43", "D3_baseline_s44"])][
        ["run", "seed", "best_val_macro_auroc", "best_val_macro_ap"]].sort_values("seed")
    seeds.to_csv(c.REPORTS / "densenet_seed_variability.csv", index=False)
    sd = float(seeds["best_val_macro_auroc"].std(ddof=1))

    lines = ["# PNEUMORA — statistical analysis", "",
             "Generated by `analysis/statistical_analysis.py`. Paired patient-level bootstrap: 1,000 resamples of "
             "patients with replacement (seed 0); the same resamples are used for all three models, so differences are "
             "paired. A difference is called significant only when its 95% CI excludes zero. The intervals capture "
             "patient-sampling uncertainty only, not training randomness or distribution shift.", "", f"> {c.RETRO_NOTE}",
             "", "## Macro differences between models", "",
             "| Split | Comparison | Metric | Difference | 95% CI | Significant |", "|---|---|---|---:|---|---|"]
    for split in ("validation", "test"):
        for a, b in (("densenet", "vit"), ("densenet", "hybrid"), ("vit", "hybrid")):
            for metric in ("auroc", "ap"):
                r = pw[(pw.split == split) & (pw.model_a == a) & (pw.model_b == b) & (pw.finding == "macro")
                       & (pw.metric == metric)].iloc[0]
                lines.append(f"| {split} | {c.NAME[a]} − {c.NAME[b]} | {metric.upper()} | {r.diff_a_minus_b:+.4f} | "
                             f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}] | {'yes' if r.ci_excludes_zero else 'no'} |")
    lines += ["", "## Significant per-disease differences (AUROC or AP)", "", "| Split | Comparison | Finding | Metric | "
              "Difference | 95% CI |", "|---|---|---|---|---:|---|"]
    sig = pw[(pw.finding != "macro") & pw.metric.isin(["auroc", "ap"]) & pw.ci_excludes_zero]
    for _, r in sig.iterrows():
        lines.append(f"| {r.split} | {c.NAME[r.model_a]} − {c.NAME[r.model_b]} | {r.finding} | {r.metric.upper()} | "
                     f"{r.diff_a_minus_b:+.4f} | [{r.ci_low:+.4f}, {r.ci_high:+.4f}] |")
    lines += ["", "## Training-seed variability (DenseNet-121 baseline configuration, validation)", "",
              "| Run | Seed | Validation macro AUROC | Validation macro AP |", "|---|---:|---:|---:|"]
    for _, r in seeds.iterrows():
        lines.append(f"| {r.run} | {int(r.seed)} | {r.best_val_macro_auroc:.4f} | {r.best_val_macro_ap:.4f} |")
    dv = {s: float(pw[(pw.split == s) & (pw.model_a == "densenet") & (pw.model_b == "vit") & (pw.finding == "macro")
                      & (pw.metric == "auroc")].iloc[0].diff_a_minus_b) for s in ("validation", "test")}
    lines += ["", f"Seed-to-seed standard deviation of validation macro AUROC: {sd:.4f} (range "
              f"{seeds['best_val_macro_auroc'].max() - seeds['best_val_macro_auroc'].min():.4f}). The DenseNet − ViT "
              f"macro AUROC difference ({dv['validation']:+.4f} on validation, {dv['test']:+.4f} on test) is "
              f"{'smaller' if max(abs(v) for v in dv.values()) < sd else 'not smaller'} than this seed-to-seed spread.", "",
              "## Reproducibility check", "", f"The validation bootstrap was re-run from the saved validation prediction "
              f"files with the same procedure; all macro point estimates and CIs (per model and paired) reproduced the "
              f"saved values exactly (maximum absolute difference {worst:.1e}). See `bootstrap_reproducibility.csv`.", ""]
    (c.REPORTS / "statistical_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    c.write_sources("statistical_sources.json")
    print("wrote reports/pairwise_differences.csv, bootstrap_reproducibility.csv, densenet_seed_variability.csv, "
          "statistical_analysis.md, statistical_sources.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
