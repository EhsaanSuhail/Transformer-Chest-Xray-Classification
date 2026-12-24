# Phase C: architecture comparison and selection

Date: 2026-11-08. Evidence: **validation only** (`../validation_comparison/validation_comparison_report.md`) plus the training logs. This decision was written and frozen before any test metric was computed in the final phase.

## Selection rule (applied in this order)

1. **Primary:** validation macro AUROC. This has been the project's checkpoint-selection metric since October 2026.
2. **Secondary:** validation macro AP.
3. **Focus findings:** Pneumonia and Fibrosis, the two rarest findings.
4. **Then:** overfitting behaviour, stability across runs, model size and inference cost.

A model is preferred only if it is not worse on criteria 1–2. A difference counts as distinguishable from patient-sampling noise only when its paired 95% patient-bootstrap CI excludes zero.

## Evidence by criterion

| Criterion | DenseNet-121 | ViT-S/16 | CNN–Transformer hybrid | Reading |
|---|---|---|---|---|
| 1. Macro AUROC | **0.8231** | 0.8187 | 0.8119 | DenseNet beats the hybrid by +0.0112 [+0.0021, +0.0194]. DenseNet vs ViT is +0.0044 [−0.0043, +0.0125], not distinguishable |
| 2. Macro AP | **0.5353** | 0.5245 | 0.5153 | DenseNet beats the hybrid by +0.0200 [+0.0065, +0.0324]. DenseNet vs ViT is +0.0108 [−0.0039, +0.0235], not distinguishable |
| 3a. Pneumonia AUROC / AP | 0.7133 / 0.1189 | **0.7156 / 0.1216** | 0.6866 / 0.1024 | DenseNet and ViT are tied; the hybrid is lowest. No CI excludes zero |
| 3b. Fibrosis AUROC / AP | **0.8545 / 0.4343** | 0.8345 / 0.3769 | 0.8446 / 0.3549 | DenseNet beats ViT on AUROC (+0.0200 [+0.0025, +0.0366]) and AP (+0.0574 [+0.0186, +0.0926]), and the hybrid on AP (+0.0793 [+0.0356, +0.1174]) |
| Other findings | best on Atelectasis and Effusion AUROC | best on Cardiomegaly | best on Effusion and Atelectasis AP (small margins) | Mostly within noise |
| 4a. Overfitting | fastest: gap +0.043/epoch, AUROC −0.036 five epochs after the peak | **slowest**: +0.015/epoch, −0.012 | intermediate: +0.027/epoch, −0.015 | Early stopping contains DenseNet's overfitting |
| 4b. Stability | 3 seeds: 0.8231 / 0.8140 / 0.8151 (SD 0.0050) | 5 configs at seed 42: 0.8183 – 0.8210 | one run | The DenseNet–ViT gap is smaller than DenseNet's seed spread |
| 4c. Size | **6.95M params, 27 MiB** | 21.47M, 82 MiB | 11.76M, 45 MiB | |
| 4d. Inference (GPU, batch 64; CPU, batch 1) | 1.69 ms; 55 ms | **1.08 ms; 36 ms** | 2.06 ms; 61 ms | All are fast enough for offline use |
| Reproducibility | verified; re-scored | verified; re-scored | verified; re-scored | All three are valid |

## Decision

**Selected final model: DenseNet-121, `outputs/cnn_bce_20261026-171105/best.pt`.**

**Why:**
- It is first on both the primary and the secondary criterion.
- It is significantly better than the hybrid on both.
- It is clearly better than the ViT on Fibrosis, one of the two focus findings, and tied with the ViT on Pneumonia.
- It is the smallest model.
- It is the most thoroughly tested: five controlled tuning phases (learning rate, schedule length, augmentation, dropout, layer-wise LR decay) failed to beat it, so it is a well-characterised baseline.

**Trade-offs, stated plainly:**
- **DenseNet vs ViT is a near tie.** The macro AUROC and AP differences are within patient-sampling noise and smaller than DenseNet's own seed-to-seed spread.
- **The ViT has advantages:** it overfits much more slowly, is about 1.6× faster on the GPU at batch 64, and is best on Cardiomegaly. A different seed could reverse the macro ranking.
- **Basis of the choice:** DenseNet is selected on the pre-stated rule and the frozen-checkpoint evidence. It is not chosen because the evidence shows it is a fundamentally better architecture.

**The hybrid:**
- Combining CNN features with a Transformer encoder **did not improve** performance in this project. The hybrid is the lowest of the three on macro AUROC and AP, and significantly below DenseNet-121.
- The project therefore does **not** claim that the CNN–Transformer fusion improves multi-disease classification.

**Disease-specific observation (not an ensemble):** DenseNet is strongest on Fibrosis and the ViT on Cardiomegaly. No ensemble was built or evaluated; that would be a new, unvalidated method.

**ViT alternatives not used:** the Phase 1 run V1 (backbone LR 2e-5; 0.8205) and the Phase 2 run S2 (15-epoch cosine; 0.8210) were never adopted. Neither differed significantly from the ViT baseline (V1: +0.0018 [−0.0030, +0.0069]). The project brief also fixes the October ViT baseline as the ViT to compare.

## Freeze

- **Scope:** all three checkpoints and their validation-derived thresholds are frozen for the research comparison. DenseNet-121 is the selected final model.
- **Record:** `model_selection_freeze.json`, sealed by `model_selection_freeze.sha256` and verified in `freeze_verification.txt`.
- **Summary:** see `model_selection_freeze_report.md`.
