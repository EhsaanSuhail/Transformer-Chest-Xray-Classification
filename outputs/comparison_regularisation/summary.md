# Phase 4 Stage 1: R1 (head dropout) and R2 (augmentation) vs baseline (validation only, seed 42)

Selected checkpoint = best.pt (min_delta rule), scored on all validation images. Ranking: highest macro
AUROC; within 0.001, lower validation loss first. Differences = run - baseline with 95% paired patient-level
bootstrap CIs (1000 resamples): validation-sampling noise only, not seed-to-seed noise. Ranking on the same validation set that is used for selection is optimistic for the winner.

## cnn

| Rank | Run | Backbone LR | New-layer LR | Best epoch | Macro AUROC | Δ vs baseline [95% CI] | Macro AP | Δ vs baseline [95% CI] | Val loss | Tie-break |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | R2_augment_s42 (trial) | 0.0001 | 0.0001 | 5 | 0.8250 | +0.0019 [-0.0037, +0.0084] | 0.5396 | +0.0043 [-0.0046, +0.0132] | 0.3142 | no |
| 2 | cnn_bce_20261026-171105 (baseline) | 0.0001 | 0.0001 | 5 | 0.8231 | – | 0.5353 | – | 0.3182 | no |
| 3 | R1_dropout_s42 (trial) | 0.0001 | 0.0001 | 5 | 0.8220 | -0.0011 [-0.0067, +0.0046] | 0.5366 | +0.0013 [-0.0062, +0.0101] | 0.3153 | no |

Per-disease AUROC/AP and their differences: differences_vs_baseline_validation.csv; per-run values: ranking_validation.csv.

## Checks

- R1_dropout_s42: config differs from cnn_bce_20261026-171105 only in experiment.name, model.drop_rate
- R2_augment_s42: config differs from cnn_bce_20261026-171105 only in data.augment.brightness, data.augment.contrast, data.augment.translate, experiment.name
- Selected epochs re-derived with the min_delta rule match thresholds.json; recomputed validation AUROC/AP match validation_metrics.json exactly; same validation images and labels as the baseline.
- Files read (15), none from the test split: outputs\R1_dropout_s42\config.yaml, outputs\R1_dropout_s42\history.csv, outputs\R1_dropout_s42\thresholds.json, outputs\R1_dropout_s42\validation_metrics.json, outputs\R1_dropout_s42\validation_predictions.csv, outputs\R2_augment_s42\config.yaml, outputs\R2_augment_s42\history.csv, outputs\R2_augment_s42\thresholds.json, outputs\R2_augment_s42\validation_metrics.json, outputs\R2_augment_s42\validation_predictions.csv, outputs\cnn_bce_20261026-171105\config.yaml, outputs\cnn_bce_20261026-171105\history.csv, outputs\cnn_bce_20261026-171105\thresholds.json, outputs\cnn_bce_20261026-171105\validation_metrics.json, outputs\cnn_bce_20261026-171105\validation_predictions.csv
