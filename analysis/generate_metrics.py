"""Consolidate the saved research metrics into report tables (no model is run, nothing is recomputed from test data).

    python analysis/generate_metrics.py

Reads (read-only):
  outputs/final_project/validation_comparison/validation_{overall,per_disease}_metrics.csv, validation_confusion_matrices.csv
  outputs/final_project/test_evaluation/test_{overall,per_disease}_metrics.csv, test_confusion_matrices.csv   (aggregate)
  outputs/final_project/validation_comparison/model_cost.csv, outputs/final_project/benchmarks/architecture_benchmarks.json
  outputs/<run>/thresholds.json
Writes: reports/overall_metrics.csv, reports/per_disease_metrics.csv, reports/confusion_matrices.csv,
        reports/computational_benchmarks.csv, reports/metrics_tables.md, reports/metrics_sources.json
Also checks the values quoted in the README against the saved files and stops if any differs.
"""
from __future__ import annotations

import pandas as pd

import common as c

QUOTED = {  # values quoted in the project documentation; must equal the saved results (4 / 3 decimals)
    ("validation", "macro_auroc"): (0.8231, 0.8187, 0.8119), ("validation", "macro_ap"): (0.5353, 0.5245, 0.5153),
    ("test", "macro_auroc"): (0.7911, 0.7928, 0.7807), ("test", "macro_ap"): (0.5059, 0.5041, 0.4883),
    ("validation", "macro_precision"): (0.510, 0.492, 0.466), ("validation", "macro_recall"): (0.568, 0.572, 0.613),
    ("validation", "macro_f1"): (0.534, 0.525, 0.514), ("validation", "macro_specificity"): (0.852, 0.846, 0.811),
    ("test", "macro_precision"): (0.479, 0.483, 0.445), ("test", "macro_recall"): (0.542, 0.555, 0.594),
    ("test", "macro_f1"): (0.500, 0.506, 0.491), ("test", "macro_specificity"): (0.797, 0.796, 0.746),
}
QUOTED_BENCH = {  # benchmark values quoted in the documentation (rounded as quoted)
    "gpu_ms_batch1": (17.1, 6.0, 15.6), "gpu_ms_per_image_batch64": (1.69, 1.08, 2.06), "cpu_ms_batch1": (55.1, 36.1, 61.0),
    "gpu_peak_mib_batch64": (355, 293, 373), "checkpoint_mib": (27.1, 82.0, 45.3), "training_minutes": (27.6, 34.3, 28.6),
}
QUOTED_THRESHOLDS = {"densenet": (0.158435, 0.296145, 0.454321, 0.281109, 0.237753),
                     "vit": (0.192236, 0.414425, 0.284874, 0.272508, 0.121895),
                     "hybrid": (0.088662, 0.273089, 0.384161, 0.205296, 0.096706)}


def load_overall() -> pd.DataFrame:
    parts = [c.model_col(c.read_csv(c.VALCMP / "validation_overall_metrics.csv")),
             c.model_col(c.read_csv(c.TESTEVAL / "test_overall_metrics.csv"))]
    return pd.concat(parts, ignore_index=True)


def load_per_disease() -> pd.DataFrame:
    parts = [c.model_col(c.read_csv(c.VALCMP / "validation_per_disease_metrics.csv")),
             c.model_col(c.read_csv(c.TESTEVAL / "test_per_disease_metrics.csv"))]
    return pd.concat(parts, ignore_index=True)


def load_confusion() -> pd.DataFrame:
    parts = [c.model_col(c.read_csv(c.VALCMP / "validation_confusion_matrices.csv")),
             c.model_col(c.read_csv(c.TESTEVAL / "test_confusion_matrices.csv"))]
    return pd.concat(parts, ignore_index=True)


def load_benchmarks() -> pd.DataFrame:
    cost = c.model_col(c.read_csv(c.VALCMP / "model_cost.csv"))
    audit = c.read_json(c.FINAL / "benchmarks" / "architecture_benchmarks.json")
    rows = []
    for _, r in cost.iterrows():
        a = audit["runs"][r["architecture"]]
        rows.append({"model": r["model"], "architecture": c.NAME[r["model"]], "parameters": int(r["parameters"]),
                     "checkpoint_mib": float(r["best_pt_MiB"]),
                     "gpu_ms_batch1": a["gpu_batch1"]["median_ms_per_image"],
                     "gpu_ms_batch1_p90": a["gpu_batch1"]["p90_ms_per_image"],
                     "gpu_ms_per_image_batch64": a["gpu_batch64"]["median_ms_per_image"],
                     "gpu_images_per_s_batch64": a["gpu_batch64"]["images_per_s"],
                     "cpu_ms_batch1": a["cpu_batch1_fp32"]["median_ms_per_image"],
                     "cpu_ms_batch1_p90": a["cpu_batch1_fp32"]["p90_ms_per_image"],
                     "gpu_peak_mib_batch1": a["gpu_batch1"]["peak_gpu_mem_mib"],
                     "gpu_peak_mib_batch64": a["gpu_batch64"]["peak_gpu_mem_mib"],
                     "training_minutes": float(r["training_minutes"]), "epochs_run": int(r["epochs_run"]),
                     "mean_epoch_s": float(r["mean_epoch_s"])})
    bench = pd.DataFrame(rows).set_index("model").loc[c.MODELS].reset_index()
    bench.attrs["environment"] = audit["environment"]
    return bench


def check_quoted(overall: pd.DataFrame, per: pd.DataFrame, bench: pd.DataFrame) -> list[str]:
    msgs = []
    for (split, col), want in QUOTED.items():
        got = [float(overall[(overall.split == split) & (overall.model == m)][col].iloc[0]) for m in c.MODELS]
        d = 4 if col in ("macro_auroc", "macro_ap") else 3
        if [round(v, d) for v in got] != list(want):
            raise SystemExit(f"MISMATCH {split} {col}: saved {got} vs quoted {want}")
    msgs.append(f"{len(QUOTED)} quoted macro metric rows match the saved results")
    for col, want in QUOTED_BENCH.items():
        got = bench[col].tolist()
        d = 0 if col == "gpu_peak_mib_batch64" else (2 if col == "gpu_ms_per_image_batch64" else 1)
        if [round(v, d) for v in got] != [round(w, d) for w in want]:
            raise SystemExit(f"MISMATCH benchmark {col}: saved {got} vs quoted {want}")
    msgs.append(f"{len(QUOTED_BENCH)} quoted benchmark rows match architecture_benchmarks.json / model_cost.csv")
    for m in c.MODELS:
        thr = c.read_json(c.OUTPUTS / c.RUN[m] / "thresholds.json")["thresholds"]
        if tuple(round(thr[n], 6) for n in c.LABELS) != QUOTED_THRESHOLDS[m]:
            raise SystemExit(f"MISMATCH thresholds {m}")
        for split in ("validation", "test"):
            used = per[(per.split == split) & (per.model == m)].set_index("finding")["threshold"]
            if not all(abs(used[n] - thr[n]) < 1e-12 for n in c.LABELS):
                raise SystemExit(f"{split} metrics for {m} were not computed with its frozen thresholds")
    msgs.append("each model's saved per-disease metrics use its own frozen validation thresholds")
    return msgs


def fmt_ci(r, col, d=4):
    return f"{r[col]:.{d}f} [{r[col + '_ci_low']:.{d}f}, {r[col + '_ci_high']:.{d}f}]"


def markdown_tables(overall, per, bench) -> str:
    out = ["# PNEUMORA — metric tables", "", "Generated by `analysis/generate_metrics.py` from the saved research "
           "outputs. 95% CIs: patient-level bootstrap, 1,000 resamples (seed 0).", "", f"> {c.RETRO_NOTE}", ""]
    for split in ("validation", "test"):
        out += [f"## Overall — {c.SPLIT_TITLE[split]}", "", "| Model | Macro AUROC | Macro AP | Precision | Recall | F1 | "
                "Specificity |", "|---|---|---|---:|---:|---:|---:|"]
        for m in c.MODELS:
            r = overall[(overall.split == split) & (overall.model == m)].iloc[0]
            out.append(f"| {c.NAME[m]} | {fmt_ci(r, 'macro_auroc')} | {fmt_ci(r, 'macro_ap')} | {r.macro_precision:.3f} | "
                       f"{r.macro_recall:.3f} | {r.macro_f1:.3f} | {r.macro_specificity:.3f} |")
        out.append("")
    for split in ("validation", "test"):
        out += [f"## Per disease — {c.SPLIT_TITLE[split]}", "",
                "| Finding | Pos / Neg | Model | AUROC [95% CI] | AP [95% CI] | Threshold | Precision | Recall | F1 | "
                "Specificity |", "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
        for n in c.LABELS:
            for m in c.MODELS:
                r = per[(per.split == split) & (per.model == m) & (per.finding == n)].iloc[0]
                out.append(f"| {n} | {int(r.positives):,} / {int(r.negatives):,} | {c.NAME[m]} | {fmt_ci(r, 'auroc')} | "
                           f"{fmt_ci(r, 'ap')} | {r.threshold:.3f} | {r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} | "
                           f"{r.specificity:.3f} |")
        out.append("")
    env = bench.attrs.get("environment", {})
    out += ["## Computational benchmarks", "", f"Measured {env.get('created', '')} on {env.get('device', '')} "
            f"(torch {env.get('torch', '')}, float16 on GPU; CPU fp32), validation images.", "",
            "| Model | Parameters | Checkpoint (MiB) | GPU ms/img, batch 1 | GPU ms/img, batch 64 | CPU ms/img, batch 1 | "
            "Peak GPU MiB (b64) | Training (min) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in bench.iterrows():
        out.append(f"| {r.architecture} | {r.parameters:,} | {r.checkpoint_mib:.1f} | {r.gpu_ms_batch1:.1f} | "
                   f"{r.gpu_ms_per_image_batch64:.2f} | {r.cpu_ms_batch1:.1f} | {r.gpu_peak_mib_batch64:.0f} | "
                   f"{r.training_minutes:.1f} |")
    return "\n".join(out) + "\n"


def main() -> int:
    c.REPORTS.mkdir(parents=True, exist_ok=True)
    overall, per, conf, bench = load_overall(), load_per_disease(), load_confusion(), load_benchmarks()
    # every per-disease confusion count must agree with the per-disease table it came from
    merged = per.merge(conf, on=["split", "model", "finding"], suffixes=("", "_cm"))
    assert len(merged) == 30 and all((merged[k] == merged[k + "_cm"]).all() for k in ("tp", "fp", "fn", "tn"))
    assert (merged["tp"] + merged["fn"] == merged["positives"]).all()
    for msg in check_quoted(overall, per, bench):
        print("  check:", msg)
    overall.to_csv(c.REPORTS / "overall_metrics.csv", index=False)
    per.to_csv(c.REPORTS / "per_disease_metrics.csv", index=False)
    conf.to_csv(c.REPORTS / "confusion_matrices.csv", index=False)
    bench.to_csv(c.REPORTS / "computational_benchmarks.csv", index=False)
    (c.REPORTS / "metrics_tables.md").write_text(markdown_tables(overall, per, bench), encoding="utf-8")
    c.write_sources("metrics_sources.json")
    print("wrote reports/overall_metrics.csv, per_disease_metrics.csv, confusion_matrices.csv, "
          "computational_benchmarks.csv, metrics_tables.md, metrics_sources.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
