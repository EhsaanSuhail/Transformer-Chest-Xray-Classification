# Phase 2: cosine schedule matched to training length vs baseline (validation split only, seed 42)

Selected checkpoint = best.pt (min_delta rule), scored on all validation images. Ranking: highest macro
AUROC; within 0.001, lower validation loss first. Differences = run - baseline with 95% paired patient-level
bootstrap CIs (1000 resamples): validation-sampling noise only, not seed-to-seed noise. Ranking on the same validation set that is used for selection is optimistic for the winner.

## cnn

| Rank | Run | Backbone LR | New-layer LR | Epoch limit | Epochs run | Best epoch | Macro AUROC | Δ vs baseline [95% CI] | Macro AP | Δ vs baseline [95% CI] | Val loss | Tie-break |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | schedule_S1_densenet_cosine12_s42 (trial S1) | 0.0001 | 0.0001 | 12 | 10 | 5 | 0.8274 | +0.0043 [-0.0010, +0.0102] | 0.5383 | +0.0030 [-0.0049, +0.0114] | 0.3158 | no |
| 2 | cnn_bce_20261026-171105 (baseline) | 0.0001 | 0.0001 | 30 | 10 | 5 | 0.8231 | – | 0.5353 | – | 0.3182 | no |

## vit

| Rank | Run | Backbone LR | New-layer LR | Epoch limit | Epochs run | Best epoch | Macro AUROC | Δ vs baseline [95% CI] | Macro AP | Δ vs baseline [95% CI] | Val loss | Tie-break |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | schedule_S2_vit_cosine15_s42 (trial S2) | 5e-05 | 5e-05 | 15 | 14 | 9 | 0.8210 | +0.0023 [-0.0030, +0.0073] | 0.5258 | +0.0013 [-0.0076, +0.0089] | 0.3239 | no |
| 2 | vit_bce_20261026-173948 (baseline) | 5e-05 | 5e-05 | 30 | 15 | 10 | 0.8187 | – | 0.5245 | – | 0.3271 | no |

Per-disease AUROC/AP and their differences: differences_vs_baseline_validation.csv; per-run values: ranking_validation.csv.

## Checks

- schedule_S1_densenet_cosine12_s42: config differs from cnn_bce_20261026-171105 only in experiment.name, train.epochs
- schedule_S2_vit_cosine15_s42: config differs from vit_bce_20261026-173948 only in experiment.name, train.epochs
- Selected epochs re-derived with the min_delta rule match thresholds.json; recomputed validation AUROC/AP match validation_metrics.json exactly; same validation images and labels as the baseline.
- Files read (20), none from the test split: outputs\cnn_bce_20261026-171105\config.yaml, outputs\cnn_bce_20261026-171105\history.csv, outputs\cnn_bce_20261026-171105\thresholds.json, outputs\cnn_bce_20261026-171105\validation_metrics.json, outputs\cnn_bce_20261026-171105\validation_predictions.csv, outputs\schedule_S1_densenet_cosine12_s42\config.yaml, outputs\schedule_S1_densenet_cosine12_s42\history.csv, outputs\schedule_S1_densenet_cosine12_s42\thresholds.json, outputs\schedule_S1_densenet_cosine12_s42\validation_metrics.json, outputs\schedule_S1_densenet_cosine12_s42\validation_predictions.csv, outputs\schedule_S2_vit_cosine15_s42\config.yaml, outputs\schedule_S2_vit_cosine15_s42\history.csv, outputs\schedule_S2_vit_cosine15_s42\thresholds.json, outputs\schedule_S2_vit_cosine15_s42\validation_metrics.json, outputs\schedule_S2_vit_cosine15_s42\validation_predictions.csv, outputs\vit_bce_20261026-173948\config.yaml, outputs\vit_bce_20261026-173948\history.csv, outputs\vit_bce_20261026-173948\thresholds.json, outputs\vit_bce_20261026-173948\validation_metrics.json, outputs\vit_bce_20261026-173948\validation_predictions.csv
