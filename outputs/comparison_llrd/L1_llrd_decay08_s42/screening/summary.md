# Phase 5 L1: layer-wise LR decay 0.8 vs baseline (validation only, seed 42)

Selected checkpoint = best.pt (min_delta rule), scored on all validation images. Ranking: highest macro
AUROC; within 0.001, lower validation loss first. Differences = run - baseline with 95% paired patient-level
bootstrap CIs (1000 resamples): validation-sampling noise only, not seed-to-seed noise. Ranking on the same validation set that is used for selection is optimistic for the winner.

## cnn

| Rank | Run | Backbone LR | New-layer LR | Best epoch | Macro AUROC | Δ vs baseline [95% CI] | Macro AP | Δ vs baseline [95% CI] | Val loss | Tie-break |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cnn_bce_20261026-171105 (baseline) | 0.0001 | 0.0001 | 5 | 0.8231 | – | 0.5353 | – | 0.3182 | no |
| 2 | L1_llrd_decay08_s42 (trial) | 0.0001 | 0.0001 | 5 | 0.8187 | -0.0044 [-0.0098, +0.0015] | 0.5287 | -0.0066 [-0.0144, +0.0012] | 0.3222 | no |

Per-disease AUROC/AP and their differences: differences_vs_baseline_validation.csv; per-run values: ranking_validation.csv.

## Checks

- L1_llrd_decay08_s42: config differs from cnn_bce_20261026-171105 only in experiment.name, optim.layer_decay
- Selected epochs re-derived with the min_delta rule match thresholds.json; recomputed validation AUROC/AP match validation_metrics.json exactly; same validation images and labels as the baseline.
- Files read (10), none from the test split: outputs\L1_llrd_decay08_s42\config.yaml, outputs\L1_llrd_decay08_s42\history.csv, outputs\L1_llrd_decay08_s42\thresholds.json, outputs\L1_llrd_decay08_s42\validation_metrics.json, outputs\L1_llrd_decay08_s42\validation_predictions.csv, outputs\cnn_bce_20261026-171105\config.yaml, outputs\cnn_bce_20261026-171105\history.csv, outputs\cnn_bce_20261026-171105\thresholds.json, outputs\cnn_bce_20261026-171105\validation_metrics.json, outputs\cnn_bce_20261026-171105\validation_predictions.csv
