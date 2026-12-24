# Learning-rate tuning vs baseline (validation split only, seed 42)

Selected checkpoint = best.pt (min_delta rule), scored on all validation images. Ranking: highest macro
AUROC; within 0.001, lower validation loss first. Differences = run - baseline with 95% paired patient-level
bootstrap CIs (1000 resamples): validation-sampling noise only, not seed-to-seed noise. Ranking on the same validation set that is used for selection is optimistic for the winner.

## cnn

| Rank | Run | Backbone LR | New-layer LR | Best epoch | Macro AUROC | Δ vs baseline [95% CI] | Macro AP | Δ vs baseline [95% CI] | Val loss | Tie-break |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cnn_bce_20261026-171105 (baseline) | 0.0001 | 0.0001 | 5 | 0.8231 | – | 0.5353 | – | 0.3182 | no |
| 2 | lrtune_C3_cnn_bce_lr3e-5_head3e-5_s42 (trial C3) | 3e-05 | 3e-05 | 5 | 0.8143 | -0.0087 [-0.0151, -0.0024] | 0.5220 | -0.0133 [-0.0234, -0.0036] | 0.3220 | yes |
| 3 | lrtune_C1_cnn_bce_lr3e-5_head1e-4_s42 (trial C1) | 3e-05 | 0.0001 | 5 | 0.8135 | -0.0096 [-0.0164, -0.0024] | 0.5199 | -0.0154 [-0.0252, -0.0048] | 0.3224 | no |
| 4 | lrtune_C2_cnn_bce_lr1e-5_head1e-4_s42 (trial C2) | 1e-05 | 0.0001 | 8 | 0.8021 | -0.0210 [-0.0292, -0.0118] | 0.5032 | -0.0321 [-0.0442, -0.0199] | 0.3277 | no |

## vit

| Rank | Run | Backbone LR | New-layer LR | Best epoch | Macro AUROC | Δ vs baseline [95% CI] | Macro AP | Δ vs baseline [95% CI] | Val loss | Tie-break |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | lrtune_V1_vit_bce_lr2e-5_head5e-5_s42 (trial V1) | 2e-05 | 5e-05 | 10 | 0.8205 | +0.0018 [-0.0030, +0.0069] | 0.5251 | +0.0007 [-0.0095, +0.0109] | 0.3205 | yes |
| 2 | lrtune_V3_vit_bce_lr2e-5_head2e-5_s42 (trial V3) | 2e-05 | 2e-05 | 10 | 0.8207 | +0.0020 [-0.0026, +0.0066] | 0.5278 | +0.0033 [-0.0062, +0.0124] | 0.3210 | no |
| 3 | lrtune_V2_vit_bce_lr1e-5_head5e-5_s42 (trial V2) | 1e-05 | 5e-05 | 11 | 0.8183 | -0.0005 [-0.0079, +0.0061] | 0.5231 | -0.0013 [-0.0136, +0.0104] | 0.3230 | yes |
| 4 | vit_bce_20261026-173948 (baseline) | 5e-05 | 5e-05 | 10 | 0.8187 | – | 0.5245 | – | 0.3271 | no |

Per-disease AUROC/AP and their differences: differences_vs_baseline_validation.csv; per-run values: ranking_validation.csv.

## Checks

- lrtune_C1_cnn_bce_lr3e-5_head1e-4_s42: config differs from cnn_bce_20261026-171105 only in experiment.name, optim.lr, optim.new_layers_lr
- lrtune_C2_cnn_bce_lr1e-5_head1e-4_s42: config differs from cnn_bce_20261026-171105 only in experiment.name, optim.lr, optim.new_layers_lr
- lrtune_C3_cnn_bce_lr3e-5_head3e-5_s42: config differs from cnn_bce_20261026-171105 only in experiment.name, optim.lr, optim.new_layers_lr
- lrtune_V1_vit_bce_lr2e-5_head5e-5_s42: config differs from vit_bce_20261026-173948 only in experiment.name, optim.lr, optim.new_layers_lr
- lrtune_V2_vit_bce_lr1e-5_head5e-5_s42: config differs from vit_bce_20261026-173948 only in experiment.name, optim.lr, optim.new_layers_lr
- lrtune_V3_vit_bce_lr2e-5_head2e-5_s42: config differs from vit_bce_20261026-173948 only in experiment.name, optim.lr, optim.new_layers_lr
- Selected epochs re-derived with the min_delta rule match thresholds.json; recomputed validation AUROC/AP match validation_metrics.json exactly; same validation images and labels as the baseline.
- Files read (40), none from the test split: outputs\cnn_bce_20261026-171105\config.yaml, outputs\cnn_bce_20261026-171105\history.csv, outputs\cnn_bce_20261026-171105\thresholds.json, outputs\cnn_bce_20261026-171105\validation_metrics.json, outputs\cnn_bce_20261026-171105\validation_predictions.csv, outputs\lrtune_C1_cnn_bce_lr3e-5_head1e-4_s42\config.yaml, outputs\lrtune_C1_cnn_bce_lr3e-5_head1e-4_s42\history.csv, outputs\lrtune_C1_cnn_bce_lr3e-5_head1e-4_s42\thresholds.json, outputs\lrtune_C1_cnn_bce_lr3e-5_head1e-4_s42\validation_metrics.json, outputs\lrtune_C1_cnn_bce_lr3e-5_head1e-4_s42\validation_predictions.csv, outputs\lrtune_C2_cnn_bce_lr1e-5_head1e-4_s42\config.yaml, outputs\lrtune_C2_cnn_bce_lr1e-5_head1e-4_s42\history.csv, outputs\lrtune_C2_cnn_bce_lr1e-5_head1e-4_s42\thresholds.json, outputs\lrtune_C2_cnn_bce_lr1e-5_head1e-4_s42\validation_metrics.json, outputs\lrtune_C2_cnn_bce_lr1e-5_head1e-4_s42\validation_predictions.csv, outputs\lrtune_C3_cnn_bce_lr3e-5_head3e-5_s42\config.yaml, outputs\lrtune_C3_cnn_bce_lr3e-5_head3e-5_s42\history.csv, outputs\lrtune_C3_cnn_bce_lr3e-5_head3e-5_s42\thresholds.json, outputs\lrtune_C3_cnn_bce_lr3e-5_head3e-5_s42\validation_metrics.json, outputs\lrtune_C3_cnn_bce_lr3e-5_head3e-5_s42\validation_predictions.csv, outputs\lrtune_V1_vit_bce_lr2e-5_head5e-5_s42\config.yaml, outputs\lrtune_V1_vit_bce_lr2e-5_head5e-5_s42\history.csv, outputs\lrtune_V1_vit_bce_lr2e-5_head5e-5_s42\thresholds.json, outputs\lrtune_V1_vit_bce_lr2e-5_head5e-5_s42\validation_metrics.json, outputs\lrtune_V1_vit_bce_lr2e-5_head5e-5_s42\validation_predictions.csv, outputs\lrtune_V2_vit_bce_lr1e-5_head5e-5_s42\config.yaml, outputs\lrtune_V2_vit_bce_lr1e-5_head5e-5_s42\history.csv, outputs\lrtune_V2_vit_bce_lr1e-5_head5e-5_s42\thresholds.json, outputs\lrtune_V2_vit_bce_lr1e-5_head5e-5_s42\validation_metrics.json, outputs\lrtune_V2_vit_bce_lr1e-5_head5e-5_s42\validation_predictions.csv, outputs\lrtune_V3_vit_bce_lr2e-5_head2e-5_s42\config.yaml, outputs\lrtune_V3_vit_bce_lr2e-5_head2e-5_s42\history.csv, outputs\lrtune_V3_vit_bce_lr2e-5_head2e-5_s42\thresholds.json, outputs\lrtune_V3_vit_bce_lr2e-5_head2e-5_s42\validation_metrics.json, outputs\lrtune_V3_vit_bce_lr2e-5_head2e-5_s42\validation_predictions.csv, outputs\vit_bce_20261026-173948\config.yaml, outputs\vit_bce_20261026-173948\history.csv, outputs\vit_bce_20261026-173948\thresholds.json, outputs\vit_bce_20261026-173948\validation_metrics.json, outputs\vit_bce_20261026-173948\validation_predictions.csv
