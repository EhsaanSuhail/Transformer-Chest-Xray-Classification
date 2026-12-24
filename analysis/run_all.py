"""Regenerate every report table and figure, then verify the outputs.

    python analysis/run_all.py

Runs generate_metrics.py → statistical_analysis.py → generate_comparison.py → generate_visualizations.py, then checks:
  - every expected figure exists in reports/figures/;
  - every image linked from README.md exists;
  - the three frozen checkpoints still match the SHA-256 recorded in the model-selection freeze.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SCRIPTS = ["generate_metrics.py", "statistical_analysis.py", "generate_comparison.py", "generate_visualizations.py"]
FIGURES = ["fig01_overall_performance.png", "fig02_roc_curves_validation.png", "fig02b_roc_curves_test_final_project.png",
           "fig03_pr_curves_validation.png", "fig03b_pr_curves_test_final_project.png", "fig04_auroc_heatmap.png",
           "fig05_ap_heatmap.png", "fig06_f1_by_disease.png", "fig07_confusion_matrices_validation.png",
           "fig07b_confusion_matrices_test.png", "fig08_gpu_latency.png", "fig09_cpu_latency.png",
           "fig10_gpu_memory_checkpoint.png", "fig11_validation_vs_test_auroc.png", "fig12_confidence_intervals.png"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    import os
    audit = os.environ.get("CXR_AUDIT_REPORT")  # optional file-access audit: one report per script
    for script in SCRIPTS:
        print(f"== {script}")
        env = dict(os.environ)
        if audit:
            env["CXR_AUDIT_REPORT"] = str(Path(audit).with_name(f"audit_{Path(script).stem}.json"))
        subprocess.run([sys.executable, str(HERE / script)], cwd=PROJECT, check=True, env=env)
    problems = []
    fig_dir = PROJECT / "reports" / "figures"
    for name in FIGURES:
        p = fig_dir / name
        if not p.is_file() or p.stat().st_size < 20_000:
            problems.append(f"missing or empty figure: {p}")
    readme = PROJECT / "README.md"
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme.read_text(encoding="utf-8")) if readme.is_file() else []
    for link in links:
        if not (PROJECT / link).is_file():
            problems.append(f"README image link does not resolve: {link}")
    freeze = json.loads((PROJECT / "outputs/final_project/model_selection/model_selection_freeze.json").read_text())
    for arch, rec in freeze["frozen_models"].items():
        ckpt = PROJECT / "outputs" / Path(str(rec["checkpoint"]["path"]).replace("\\", "/")).parent.name / "best.pt"
        if not ckpt.is_file():
            problems.append(f"checkpoint not found (checkpoints are not distributed with the repository): {arch}")
        elif sha256(ckpt) != rec["checkpoint"]["sha256"]:
            problems.append(f"checkpoint changed: {arch}")
    print(f"\nverification: {len(FIGURES)} figures expected, {len(links)} README image links checked, "
          f"{len(freeze['frozen_models'])} frozen checkpoints re-hashed")
    for p in problems:
        print("  PROBLEM:", p)
    print("RESULT", "PASS" if not problems else "FAIL")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
