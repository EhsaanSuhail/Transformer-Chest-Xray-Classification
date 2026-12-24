# Phase B: standardised validation comparison of the three architectures

**These are validation estimates, not independent test performance.** The thresholds were tuned on this same validation split, so the threshold-based metrics (precision, recall, F1, specificity) are optimistic. AUROC and AP do not depend on thresholds.

## Method (identical for all three models)

- **Data:** the validation split, 3,802 images from 1,708 patients, with the same five labels in the same order.
- **Predictions:** each run's training-time `validation_predictions.csv`, which is the file its thresholds were tuned on. Re-scoring each `best.pt` reproduced these files (see `../audit/`).
- **Metrics:** computed with the project's own code, `evaluation/metrics.py`, and cross-checked: every confusion-matrix count, AUROC and AP equals each run's saved `validation_metrics.json`.
- **Thresholds:**
  - Each finding has its own threshold: the cut-off on the predicted probability that maximises F1 on validation (`tune_thresholds`, method `f1`).
  - They were frozen in each run's `thresholds.json` when the run finished training.
  - A prediction is positive when the probability is at least the threshold.
- **Confidence intervals:**
  - 95% percentile intervals from a patient-level bootstrap: 1,000 resamples of patients with replacement, `numpy.random.default_rng(0)`.
  - The **same patient resamples are used for all three models**, so the differences between models are paired.
  - These intervals capture **patient-sampling uncertainty only**. They do not capture training randomness, such as seeds; for that, see the stability section.
- **AUROC is not accuracy:**
  - AUROC is the probability that a randomly chosen positive image scores higher than a randomly chosen negative one. It is threshold-free.
  - Accuracy at a threshold is dominated by the many negative images: Pneumonia is 4.4% prevalent, so predicting "no Pneumonia" for everyone gives 95.6% accuracy. Accuracy is therefore not used as a headline metric. It appears only as a CSV column, `accuracy_at_threshold`.
- **"Significant"** is used only when the paired 95% CI excludes zero; such differences are marked *.

## Overall (macro average over the five findings)

| Architecture | Macro AUROC [95% CI] | Macro AP [95% CI] | Precision | Recall | F1 | Specificity |
|---|---|---|---|---|---|---|
| DenseNet-121 | **0.8231** [0.8101, 0.8335] | **0.5353** [0.5135, 0.5586] | 0.510 [0.489, 0.530] | 0.568 [0.545, 0.592] | 0.534 [0.514, 0.553] | 0.852 [0.844, 0.860] |
| ViT-S/16 | 0.8187 [0.8060, 0.8307] | 0.5245 [0.5035, 0.5492] | 0.492 [0.470, 0.512] | 0.572 [0.549, 0.594] | 0.525 [0.504, 0.544] | 0.846 [0.839, 0.854] |
| CNN–Transformer hybrid | 0.8119 [0.7999, 0.8243] | 0.5153 [0.4962, 0.5384] | 0.466 [0.448, 0.483] | 0.613 [0.588, 0.639] | 0.514 [0.497, 0.530] | 0.811 [0.802, 0.820] |

| Architecture | Validation loss (BCE) at best epoch | Best epoch / epochs run | Parameters | best.pt | GPU ms/image (batch 64) | Peak GPU memory (batch 64) | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseNet-121 | 0.3182 | 5 / 10 | 6.95M | 27.1 MiB | 1.69 | 355 MiB | 27.6 min |
| ViT-S/16 | 0.3271 | 10 / 15 | 21.47M | 82.0 MiB | 1.08 | 293 MiB | 34.3 min |
| CNN–Transformer hybrid | 0.3246 | 5 / 10 | 11.76M | 45.3 MiB | 2.06 | 373 MiB | 28.6 min |

All three use unweighted binary cross-entropy, so the validation losses are comparable.

## Paired differences (row model minus column model)

| Comparison | Finding | Δ AUROC [95% CI] | Δ AP [95% CI] |
|---|---|---|---|
| DenseNet-121 − ViT-S/16 | macro | +0.0044 [-0.0043, +0.0125] | +0.0108 [-0.0039, +0.0235] |
| DenseNet-121 − ViT-S/16 | Pneumonia | -0.0023 [-0.0318, +0.0269] | -0.0027 [-0.0391, +0.0272] |
| DenseNet-121 − ViT-S/16 | Atelectasis | +0.0043 [-0.0065, +0.0151] | +0.0106 [-0.0072, +0.0272] |
| DenseNet-121 − ViT-S/16 | Cardiomegaly | -0.0067 [-0.0210, +0.0066] | -0.0141 [-0.0585, +0.0230] |
| DenseNet-121 − ViT-S/16 | Effusion | +0.0065 [-0.0017, +0.0143] | +0.0028 [-0.0094, +0.0142] |
| DenseNet-121 − ViT-S/16 | Fibrosis | +0.0200 [+0.0025, +0.0366] * | +0.0574 [+0.0186, +0.0926] * |
| DenseNet-121 − hybrid | macro | +0.0112 [+0.0021, +0.0194] * | +0.0200 [+0.0065, +0.0324] * |
| DenseNet-121 − hybrid | Pneumonia | +0.0267 [-0.0041, +0.0591] | +0.0165 [-0.0044, +0.0395] |
| DenseNet-121 − hybrid | Atelectasis | +0.0040 [-0.0056, +0.0140] | -0.0026 [-0.0150, +0.0122] |
| DenseNet-121 − hybrid | Cardiomegaly | +0.0125 [-0.0039, +0.0294] | +0.0098 [-0.0311, +0.0428] |
| DenseNet-121 − hybrid | Effusion | +0.0027 [-0.0038, +0.0097] | -0.0030 [-0.0133, +0.0082] |
| DenseNet-121 − hybrid | Fibrosis | +0.0099 [-0.0073, +0.0261] | +0.0793 [+0.0356, +0.1174] * |
| ViT-S/16 − hybrid | macro | +0.0068 [-0.0022, +0.0165] | +0.0092 [-0.0047, +0.0222] |
| ViT-S/16 − hybrid | Pneumonia | +0.0290 [-0.0083, +0.0697] | +0.0192 [-0.0099, +0.0536] |
| ViT-S/16 − hybrid | Atelectasis | -0.0004 [-0.0116, +0.0119] | -0.0133 [-0.0297, +0.0042] |
| ViT-S/16 − hybrid | Cardiomegaly | +0.0193 [+0.0055, +0.0350] * | +0.0238 [-0.0131, +0.0569] |
| ViT-S/16 − hybrid | Effusion | -0.0038 [-0.0118, +0.0042] | -0.0058 [-0.0175, +0.0060] |
| ViT-S/16 − hybrid | Fibrosis | -0.0101 [-0.0280, +0.0072] | +0.0219 [-0.0165, +0.0563] |

- **Share of resamples in which the first model is better on macro AUROC:**
  - DenseNet vs ViT: 84%;
  - DenseNet vs hybrid: 99%;
  - ViT vs hybrid: 91%.
- **Threshold-based differences:** see `validation_pairwise_differences.csv`.
  - The hybrid's higher recall and lower precision and specificity are significant against both other models.
  - These differences reflect where the validation-tuned thresholds landed more than ranking ability.

## Per-disease metrics (validation; thresholds tuned on validation)

| Finding | Pos / Neg | Architecture | AUROC [95% CI] | AP [95% CI] | Thr | Precision | Recall | F1 | Specificity |
|---|---|---|---|---|---|---|---|---|---|
| Pneumonia | 168 / 3634 | DenseNet-121 | 0.7133 [0.6671, 0.7537] | 0.1189 [0.0852, 0.1604] | 0.158 | 0.174 | 0.268 | 0.211 | 0.941 |
| Pneumonia | 168 / 3634 | ViT-S/16 | 0.7156 [0.6709, 0.7594] | 0.1216 [0.0914, 0.1687] | 0.192 | 0.159 | 0.292 | 0.205 | 0.928 |
| Pneumonia | 168 / 3634 | Hybrid | 0.6866 [0.6391, 0.7267] | 0.1024 [0.0750, 0.1395] | 0.089 | 0.110 | 0.393 | 0.172 | 0.854 |
| Atelectasis | 1578 / 2224 | DenseNet-121 | 0.7773 [0.7601, 0.7937] | 0.7214 [0.6891, 0.7512] | 0.296 | 0.600 | 0.757 | 0.670 | 0.642 |
| Atelectasis | 1578 / 2224 | ViT-S/16 | 0.7730 [0.7541, 0.7904] | 0.7108 [0.6770, 0.7399] | 0.414 | 0.599 | 0.772 | 0.675 | 0.633 |
| Atelectasis | 1578 / 2224 | Hybrid | 0.7734 [0.7547, 0.7907] | 0.7241 [0.6920, 0.7529] | 0.273 | 0.565 | 0.819 | 0.669 | 0.553 |
| Cardiomegaly | 349 / 3453 | DenseNet-121 | 0.9082 [0.8897, 0.9271] | 0.5808 [0.5203, 0.6369] | 0.454 | 0.592 | 0.587 | 0.590 | 0.959 |
| Cardiomegaly | 349 / 3453 | ViT-S/16 | 0.9149 [0.8967, 0.9325] | 0.5949 [0.5350, 0.6532] | 0.285 | 0.611 | 0.593 | 0.602 | 0.962 |
| Cardiomegaly | 349 / 3453 | Hybrid | 0.8956 [0.8750, 0.9153] | 0.5710 [0.5167, 0.6320] | 0.384 | 0.607 | 0.527 | 0.564 | 0.966 |
| Effusion | 1627 / 2175 | DenseNet-121 | 0.8621 [0.8468, 0.8767] | 0.8211 [0.7936, 0.8461] | 0.281 | 0.714 | 0.827 | 0.766 | 0.752 |
| Effusion | 1627 / 2175 | ViT-S/16 | 0.8556 [0.8397, 0.8716] | 0.8183 [0.7918, 0.8438] | 0.273 | 0.715 | 0.811 | 0.760 | 0.758 |
| Effusion | 1627 / 2175 | Hybrid | 0.8594 [0.8434, 0.8747] | 0.8241 [0.7952, 0.8501] | 0.205 | 0.720 | 0.830 | 0.771 | 0.759 |
| Fibrosis | 268 / 3534 | DenseNet-121 | 0.8545 [0.8277, 0.8786] | 0.4343 [0.3501, 0.5127] | 0.238 | 0.468 | 0.403 | 0.433 | 0.965 |
| Fibrosis | 268 / 3534 | ViT-S/16 | 0.8345 [0.8074, 0.8607] | 0.3769 [0.2952, 0.4619] | 0.122 | 0.376 | 0.392 | 0.384 | 0.951 |
| Fibrosis | 268 / 3534 | Hybrid | 0.8446 [0.8177, 0.8710] | 0.3549 [0.2757, 0.4391] | 0.097 | 0.328 | 0.496 | 0.395 | 0.923 |

- **Pneumonia:** the hardest finding for every model. AUROC is about 0.69–0.72 and AP is about 0.10–0.12, against a prevalence of 0.044. Only 168 validation images are positive, so the intervals are wide and no model is distinguishably better.
- **Fibrosis:** DenseNet-121 is the best model, and the only finding where it clearly beats the ViT.
- **Cardiomegaly:** easiest for all three models (AUROC about 0.90–0.91). Here the ViT is numerically best and significantly better than the hybrid.

## Overfitting and stability

| Architecture | Train loss at best | Val loss at best | Gap at best | Gap 5 epochs later | Gap growth per epoch after best | Val AUROC: peak → final (5 epochs later) |
|---|---:|---:|---:|---:|---:|---:|
| DenseNet-121 | 0.2769 | 0.3182 | 0.0413 | 0.2561 | 0.043 | 0.8231 → 0.7874 (−0.0357) |
| ViT-S/16 | 0.2810 | 0.3271 | 0.0460 | 0.1194 | 0.015 | 0.8187 → 0.8066 (−0.0121) |
| CNN–Transformer hybrid | 0.2983 | 0.3246 | 0.0263 | 0.1538 | 0.027 | 0.8119 → 0.7966 (−0.0153) |

The gap is validation loss minus training loss.

- **DenseNet** peaks early (epoch 5) and then memorises fastest. Early stopping on validation AUROC is what protects it.
- **ViT** improves slowly, peaks at epoch 10 and degrades least.
- **Validation AUROC across runs** (`validation_stability_context.csv`, validation only, from the experiment registry):

  | Architecture | Runs | Validation AUROC |
  |---|---|---|
  | DenseNet-121, baseline config | seeds 42 / 43 / 44 | 0.8231 / 0.8140 / 0.8151; mean 0.8174, SD 0.0050 |
  | ViT-S/16 | baseline plus 4 LR or schedule variants, all seed 42 | 0.8183 – 0.8210 |
  | Hybrid | one run (plus a CLAHE ablation, 0.8095) | 0.8119 |

- **What this means for the DenseNet lead:** the seed-42 DenseNet checkpoint is the best of three seeds, so its +0.0044 lead over the ViT is smaller than DenseNet's own seed-to-seed spread. On macro AUROC the two architectures are effectively tied.
- **What remains unknown:** no multi-seed data exists for the ViT or the hybrid.

## Files

- `validation_overall_metrics.csv`
- `validation_per_disease_metrics.csv`, which includes TP/FP/FN/TN and accuracy at the threshold
- `validation_pairwise_differences.csv`, which covers all metrics
- `validation_confusion_matrices.csv`
- `validation_overfitting.csv`
- `validation_stability_context.csv`
- `model_cost.csv`
- `validation_comparison_meta.json`: inputs, their hashes and the script hash
- `audit_validation_comparison.json`: the file-access audit (no dataset files opened)
- scripts in `../scripts/`: `compare_architectures.py` and `validation_context.py`
