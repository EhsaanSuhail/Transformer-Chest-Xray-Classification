# Phase 3: S1 schedule (12-epoch cosine) vs original DenseNet baseline, paired by seed (validation only)

3802 validation images, 1708 patients; paired patient-level bootstrap, 1000 resamples (default_rng(0)), identical resamples for every seed and run.

## Per seed (patient-sampling uncertainty)

| Seed | Baseline run | S1-schedule run | Macro AUROC base / S1 | Δ AUROC [95% patient CI] | Macro AP base / S1 | Δ AP [95% patient CI] |
|---|---|---|---|---|---|---|
| 42 | cnn_bce_20261026-171105 | schedule_S1_densenet_cosine12_s42 | 0.8231 / 0.8274 | +0.0043 [-0.0010, +0.0102] | 0.5353 / 0.5383 | +0.0030 [-0.0049, +0.0114] |
| 43 | D1_baseline_s43 | D2_schedule_s43 | 0.8140 / 0.8166 | +0.0025 [-0.0069, +0.0118] | 0.5189 / 0.5193 | +0.0004 [-0.0133, +0.0150] |
| 44 | D3_baseline_s44 | D4_schedule_s44 | 0.8151 / 0.8169 | +0.0018 [-0.0050, +0.0084] | 0.5269 / 0.5271 | +0.0002 [-0.0095, +0.0105] |

## Mean over seeds

| Metric | Mean Δ | 95% patient-sampling CI of the mean | Seed SD of Δ | Range | Seeds positive | Seed-level t-interval (df 2, descriptive) |
|---|---|---|---|---|---|---|
| macro AUROC | +0.0029 | [-0.0011, +0.0066] | 0.0013 | +0.0018 to +0.0043 | 3 of 3 | [-0.0004, +0.0061] |
| macro AP | +0.0012 | [-0.0046, +0.0076] | 0.0015 | +0.0002 to +0.0030 | 3 of 3 | [-0.0026, +0.0051] |

## Decision rule (defined before the runs)

- MET      mean Delta macro AUROC +0.0029 > 0.001
- MET      Delta macro AUROC > 0 in 3 of 3 seeds (need >= 2)
- NOT MET  95% patient-bootstrap CI of the mean [-0.0011, +0.0066] excludes zero
- MET      mean Delta macro AP +0.0012 not significantly negative (CI upper +0.0076 >= 0)

**KEEP the 30-epoch schedule**

## Each arm across seeds (seed-to-seed variability of the models themselves)

| Seed | Arm | Run | Epoch limit | Best epoch / epochs run | Macro AUROC | Macro AP | Val loss |
|---|---|---|---|---|---|---|---|
| 42 | baseline | cnn_bce_20261026-171105 | 30 | 5 / 10 | 0.8231 | 0.5353 | 0.3182 |
| 42 | schedule | schedule_S1_densenet_cosine12_s42 | 12 | 5 / 10 | 0.8274 | 0.5383 | 0.3158 |
| 43 | baseline | D1_baseline_s43 | 30 | 6 / 11 | 0.8140 | 0.5189 | 0.3345 |
| 43 | schedule | D2_schedule_s43 | 12 | 3 / 8 | 0.8166 | 0.5193 | 0.3169 |
| 44 | baseline | D3_baseline_s44 | 30 | 5 / 10 | 0.8151 | 0.5269 | 0.3200 |
| 44 | schedule | D4_schedule_s44 | 12 | 5 / 10 | 0.8169 | 0.5271 | 0.3217 |

baseline: macro AUROC mean 0.8174, SD across seeds 0.0049

schedule: macro AUROC mean 0.8203, SD across seeds 0.0062

Files read (30), none from the test split: outputs\D1_baseline_s43\config.yaml, outputs\D1_baseline_s43\history.csv, outputs\D1_baseline_s43\thresholds.json, outputs\D1_baseline_s43\validation_metrics.json, outputs\D1_baseline_s43\validation_predictions.csv, outputs\D2_schedule_s43\config.yaml, outputs\D2_schedule_s43\history.csv, outputs\D2_schedule_s43\thresholds.json, outputs\D2_schedule_s43\validation_metrics.json, outputs\D2_schedule_s43\validation_predictions.csv, outputs\D3_baseline_s44\config.yaml, outputs\D3_baseline_s44\history.csv, outputs\D3_baseline_s44\thresholds.json, outputs\D3_baseline_s44\validation_metrics.json, outputs\D3_baseline_s44\validation_predictions.csv, outputs\D4_schedule_s44\config.yaml, outputs\D4_schedule_s44\history.csv, outputs\D4_schedule_s44\thresholds.json, outputs\D4_schedule_s44\validation_metrics.json, outputs\D4_schedule_s44\validation_predictions.csv, outputs\cnn_bce_20261026-171105\config.yaml, outputs\cnn_bce_20261026-171105\history.csv, outputs\cnn_bce_20261026-171105\thresholds.json, outputs\cnn_bce_20261026-171105\validation_metrics.json, outputs\cnn_bce_20261026-171105\validation_predictions.csv, outputs\schedule_S1_densenet_cosine12_s42\config.yaml, outputs\schedule_S1_densenet_cosine12_s42\history.csv, outputs\schedule_S1_densenet_cosine12_s42\thresholds.json, outputs\schedule_S1_densenet_cosine12_s42\validation_metrics.json, outputs\schedule_S1_densenet_cosine12_s42\validation_predictions.csv
