# Phase E: final test evaluation

- **Date:** 2026-11-08. All steps ran after the model-selection freeze, which was sealed at 19:52:23 and verified PASS 18/18.
- **Scope:** all three frozen checkpoints, reported for the research comparison. **DenseNet-121 is the selected final model.**
- **Protocol:** set before any test file was opened; see `../model_selection/model_selection_freeze_report.md`.
  - The final evaluation reuses the single 2026-10-26 `evaluate.py` test run of each frozen checkpoint. No checkpoint was run on the test split again.
  - The thresholds are the frozen validation thresholds; no threshold was tuned on test labels.
  - The selected model was not changed after the test results were seen.

## 1. Verification before use (`test_prediction_verification.txt`, PASS 33/33)

- **Hashes:** every file of every frozen model matches the freeze record: checkpoint, config, `thresholds.json`, test predictions and test-access log.
- **Access logs:** each `test_access_log.csv` has exactly **one** row, from 2026-10-26 at 18:45:48 (DenseNet), 18:46:29 (ViT) and 18:47:19 (hybrid). Its `checkpoint_sha256` equals the frozen `best.pt`, with 8,536 images.
- **Logs:** each `evaluate_test.log` names its own run folder and the test split.
- **Predictions vs labels:**
  - each prediction file has 8,536 rows;
  - the image IDs, patient IDs and all five labels are identical to `test/labels.csv` (SHA-256 `7be74072…b726f36ce`, 1,239 patients);
  - the rows of the three models are identical;
  - all probabilities lie in [0, 1].
- **October report:** recomputed from these predictions with the frozen thresholds, every per-finding AUROC and AP is identical (difference 0.0), and so is every confusion-matrix count.

## 2. Overall test results (macro average over five findings)

| Architecture | Macro AUROC [95% CI] | Macro AP [95% CI] | Precision | Recall | F1 | Specificity |
|---|---|---|---|---|---|---|
| **DenseNet-121 (selected)** | **0.7911** [0.7817, 0.8018] | **0.5059** [0.4871, 0.5264] | 0.479 [0.462, 0.497] | 0.542 [0.524, 0.560] | 0.500 [0.484, 0.516] | 0.797 [0.790, 0.804] |
| ViT-S/16 | 0.7928 [0.7835, 0.8032] | 0.5041 [0.4865, 0.5236] | 0.483 [0.468, 0.499] | 0.555 [0.537, 0.573] | 0.506 [0.490, 0.521] | 0.796 [0.789, 0.803] |
| CNN–Transformer hybrid | 0.7807 [0.7698, 0.7924] | 0.4883 [0.4731, 0.5067] | 0.445 [0.432, 0.459] | 0.594 [0.573, 0.613] | 0.491 [0.476, 0.504] | 0.746 [0.739, 0.755] |

- **Method:** 8,536 images from 1,239 patients. The CIs come from 1,000 paired patient-bootstrap resamples (seed 0), with the same resamples for all three models.
- **Threshold-based metrics:** precision, recall, F1 and specificity use the **frozen validation thresholds**.
- **No accuracy:** accuracy is not reported. With prevalences of 5–55%, it would mainly reflect how common each finding is.

## 3. Paired differences on the test split (row minus column; * = 95% CI excludes 0)

| Comparison | Finding | Δ AUROC [95% CI] | Δ AP [95% CI] |
|---|---|---|---|
| DenseNet-121 − ViT-S/16 | macro | -0.0017 [-0.0075, +0.0044] | +0.0018 [-0.0086, +0.0117] |
| DenseNet-121 − ViT-S/16 | Pneumonia | +0.0028 [-0.0183, +0.0241] | +0.0097 [-0.0205, +0.0403] |
| DenseNet-121 − ViT-S/16 | Atelectasis | -0.0156 [-0.0236, -0.0070] * | -0.0284 [-0.0423, -0.0141] * |
| DenseNet-121 − ViT-S/16 | Cardiomegaly | -0.0062 [-0.0190, +0.0047] | -0.0006 [-0.0199, +0.0186] |
| DenseNet-121 − ViT-S/16 | Effusion | +0.0061 [-0.0011, +0.0134] | +0.0056 [-0.0058, +0.0169] |
| DenseNet-121 − ViT-S/16 | Fibrosis | +0.0043 [-0.0112, +0.0205] | +0.0228 [-0.0085, +0.0533] |
| DenseNet-121 − hybrid | macro | +0.0105 [+0.0039, +0.0173] * | +0.0176 [+0.0074, +0.0283] * |
| DenseNet-121 − hybrid | Pneumonia | +0.0133 [-0.0080, +0.0340] | +0.0347 [+0.0086, +0.0660] * |
| DenseNet-121 − hybrid | Atelectasis | +0.0081 [+0.0002, +0.0158] * | -0.0064 [-0.0175, +0.0058] |
| DenseNet-121 − hybrid | Cardiomegaly | +0.0027 [-0.0107, +0.0155] | +0.0149 [-0.0055, +0.0332] |
| DenseNet-121 − hybrid | Effusion | -0.0032 [-0.0090, +0.0029] | -0.0071 [-0.0151, +0.0014] |
| DenseNet-121 − hybrid | Fibrosis | +0.0315 [+0.0085, +0.0572] * | +0.0518 [+0.0151, +0.0872] * |
| ViT-S/16 − hybrid | macro | +0.0122 [+0.0037, +0.0205] * | +0.0158 [+0.0028, +0.0282] * |
| ViT-S/16 − hybrid | Pneumonia | +0.0104 [-0.0130, +0.0342] | +0.0250 [+0.0018, +0.0533] * |
| ViT-S/16 − hybrid | Atelectasis | +0.0237 [+0.0143, +0.0338] * | +0.0220 [+0.0086, +0.0360] * |
| ViT-S/16 − hybrid | Cardiomegaly | +0.0089 [-0.0013, +0.0194] | +0.0154 [-0.0096, +0.0381] |
| ViT-S/16 − hybrid | Effusion | -0.0093 [-0.0165, -0.0019] * | -0.0127 [-0.0245, -0.0010] * |
| ViT-S/16 − hybrid | Fibrosis | +0.0272 [-0.0031, +0.0543] | +0.0290 [-0.0151, +0.0749] |

Share of resamples in which the first model has the higher macro AUROC: DenseNet vs ViT 30%, DenseNet vs hybrid 100%, ViT vs hybrid 99.8%.

## 4. Per-disease test results (frozen validation thresholds)

| Finding | Pos / Neg | Architecture | AUROC [95% CI] | AP [95% CI] | Thr (frozen) | Precision | Recall | F1 | Specificity | TP / FP / FN / TN |
|---|---|---|---|---|---|---|---|---|---|---|
| Pneumonia | 555 / 7981 | DenseNet-121 | 0.7187 [0.6918, 0.7452] | 0.1913 [0.1499, 0.2473] | 0.158 | 0.197 | 0.344 | 0.251 | 0.903 | 191 / 778 / 364 / 7203 |
| Pneumonia | 555 / 7981 | ViT-S/16 | 0.7159 [0.6912, 0.7414] | 0.1816 [0.1499, 0.2251] | 0.192 | 0.200 | 0.389 | 0.265 | 0.892 | 216 / 862 / 339 / 7119 |
| Pneumonia | 555 / 7981 | Hybrid | 0.7054 [0.6781, 0.7314] | 0.1566 [0.1308, 0.1944] | 0.089 | 0.155 | 0.450 | 0.231 | 0.830 | 250 / 1359 / 305 / 6622 |
| Atelectasis | 3279 / 5257 | DenseNet-121 | 0.7190 [0.7021, 0.7354] | 0.6153 [0.5876, 0.6450] | 0.296 | 0.532 | 0.686 | 0.599 | 0.624 | 2249 / 1976 / 1030 / 3281 |
| Atelectasis | 3279 / 5257 | ViT-S/16 | 0.7346 [0.7187, 0.7511] | 0.6437 [0.6194, 0.6699] | 0.414 | 0.548 | 0.698 | 0.614 | 0.641 | 2289 / 1886 / 990 / 3371 |
| Atelectasis | 3279 / 5257 | Hybrid | 0.7109 [0.6946, 0.7263] | 0.6216 [0.5950, 0.6506] | 0.273 | 0.484 | 0.786 | 0.599 | 0.477 | 2576 / 2751 / 703 / 2506 |
| Cardiomegaly | 1069 / 7467 | DenseNet-121 | 0.8734 [0.8479, 0.8931] | 0.6149 [0.5509, 0.6688] | 0.454 | 0.631 | 0.549 | 0.587 | 0.954 | 587 / 343 / 482 / 7124 |
| Cardiomegaly | 1069 / 7467 | ViT-S/16 | 0.8796 [0.8603, 0.8967] | 0.6155 [0.5535, 0.6700] | 0.285 | 0.676 | 0.486 | 0.566 | 0.967 | 520 / 249 / 549 / 7218 |
| Cardiomegaly | 1069 / 7467 | Hybrid | 0.8707 [0.8501, 0.8885] | 0.6000 [0.5377, 0.6558] | 0.384 | 0.657 | 0.488 | 0.560 | 0.964 | 522 / 272 / 547 / 7195 |
| Effusion | 4658 / 3878 | DenseNet-121 | 0.7997 [0.7865, 0.8130] | 0.8086 [0.7890, 0.8281] | 0.281 | 0.694 | 0.886 | 0.778 | 0.530 | 4127 / 1823 / 531 / 2055 |
| Effusion | 4658 / 3878 | ViT-S/16 | 0.7935 [0.7792, 0.8082] | 0.8030 [0.7795, 0.8259] | 0.273 | 0.688 | 0.878 | 0.772 | 0.522 | 4090 / 1854 / 568 / 2024 |
| Effusion | 4658 / 3878 | Hybrid | 0.8029 [0.7899, 0.8161] | 0.8157 [0.7963, 0.8341] | 0.205 | 0.690 | 0.888 | 0.777 | 0.521 | 4136 / 1858 / 522 / 2020 |
| Fibrosis | 435 / 8101 | DenseNet-121 | 0.8449 [0.8226, 0.8671] | 0.2994 [0.2451, 0.3598] | 0.238 | 0.343 | 0.246 | 0.286 | 0.975 | 107 / 205 / 328 / 7896 |
| Fibrosis | 435 / 8101 | ViT-S/16 | 0.8407 [0.8175, 0.8635] | 0.2766 [0.2256, 0.3358] | 0.122 | 0.303 | 0.324 | 0.313 | 0.960 | 141 / 324 / 294 / 7777 |
| Fibrosis | 435 / 8101 | Hybrid | 0.8135 [0.7803, 0.8459] | 0.2476 [0.1999, 0.3044] | 0.097 | 0.241 | 0.356 | 0.287 | 0.940 | 155 / 489 / 280 / 7612 |

Confusion matrices: `test_confusion_matrices.csv` and `../figures/fig09_confusion_matrices_test.png`.

## 5. Interpretation

1. **The selected DenseNet-121 reaches a test macro AUROC of 0.7911** [0.7817, 0.8018] and a macro AP of 0.5059 [0.4871, 0.5264].
2. **DenseNet-121 and ViT-S/16 are statistically tied on the test split.** Macro AUROC differs by −0.0017 [−0.0075, +0.0044] and macro AP by +0.0018 [−0.0086, +0.0117].
   - This confirms the validation conclusion: the near-tie was expected.
   - ViT-S/16 is significantly better on Atelectasis.
   - DenseNet's validation advantage on Fibrosis (+0.0200, CI excluding 0) shrank to +0.0043 on test, a CI including 0. It did not replicate.
   - The selected model is **not** changed. The test results do not change the conclusion that the two architectures perform equivalently, and selection after seeing test results is forbidden.
3. **The CNN–Transformer hybrid is significantly worse than both standalone models** on macro AUROC and AP, on both validation and test.
   - The fusion of DenseNet features with a Transformer encoder did not improve performance.
   - The hybrid's higher recall comes with lower precision and specificity. Its low validation-tuned thresholds (for example 0.089 for Pneumonia) produce this, not better ranking.
4. **Every model loses about 0.026–0.032 macro AUROC from validation to test.** The drop is largest for Atelectasis (DenseNet 0.777 → 0.719) and Effusion (0.862 → 0.800). It is small for Pneumonia and Fibrosis.
   - **The test split has a different case mix** (`split_case_mix.txt`, `../figures/fig12_case_mix_by_split.png`):

     | | Test | Train / validation |
     |---|---|---|
     | Images per patient | 6.89 | 2.35 / 2.23 |
     | Effusion prevalence | 54.6% | 42.8% (validation) |
     | Images with no finding | 6.0% | about 12% |

   - This is consistent with test patients having more follow-up studies, and so more severe or chronic disease and harder negatives. This explanation is plausible but **not proven**.
   - Because all three models drop by a similar amount, the drop concerns the data, not one architecture.
5. **Thresholds transfer imperfectly.**
   - The F1-optimal thresholds were tuned on validation, and on test they give different operating points. DenseNet's Effusion specificity falls from 0.752 to 0.530, and its Fibrosis recall from 0.403 to 0.246.
   - The threshold-based test metrics are therefore honest estimates for a fixed, pre-chosen threshold. They are not the best achievable on test.
   - Re-tuning on test would be test-set tuning and was not done.
6. **Reading the intervals:** the CIs reflect patient-sampling uncertainty for these fixed checkpoints. They do not include training randomness. For DenseNet, seed variation alone moved validation macro AUROC by up to 0.009 (seeds 42 / 43 / 44: 0.8231 / 0.8140 / 0.8151).

## 6. Test-set access audit (final phase)

| Step | Process | Test files opened | Test images opened |
|---|---|---|---|
| Phase A audit | `audit_rescore_validation.py` | `test/labels.csv` (Patient ID leakage check) | 0 |
| Phase B comparison | `compare_architectures.py --split validation` | none (no dataset files at all) | 0 |
| Freeze | `make_freeze.py` (create and verify) | none (October test outputs hashed as bytes) | 0 |
| Phase E verification | `verify_test_predictions.py` | `test/labels.csv` | 0 |
| Phase E metrics | `compare_architectures.py --split test` | none (reads the frozen prediction files) | 0 |
| Phase E case mix | inline script, `split_case_mix.txt` | `test/labels.csv` | 0 |
| Phase F figures | `make_figures.py` | none (reads the frozen prediction files) | 0 |

- **Audit reports** are in each phase folder (`audit_*.json`), all with `complete: true`.
- **Deviation:** the case-mix statistics were first computed at about 19:54, after the freeze, **without** the audit hook. That run read the three `labels.csv` files only. An identical audited re-run documents it (`audit_split_case_mix.json`: `labels.csv` only, 0 images).
- **What did not happen:**
  - no test image was opened in the final phase;
  - no model was run on the test split;
  - no threshold, checkpoint or selection was changed;
  - the test labels and patient split were not modified.

## Files

- `test_overall_metrics.csv`
- `test_per_disease_metrics.csv`
- `test_pairwise_differences.csv`
- `test_confusion_matrices.csv`
- `test_comparison_meta.json`: inputs, hashes and the script hash
- `test_prediction_verification.txt`
- `split_case_mix.txt`
- the audit JSONs and console logs
