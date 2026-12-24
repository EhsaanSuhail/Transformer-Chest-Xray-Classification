# Baseline vs CLAHE on the validation split (seed 42)

Test split not used. Point values: best-epoch checkpoints (best.pt) of each run, scored on all 3,802
validation images. Difference = CLAHE - baseline. 95% CI: paired patient-level bootstrap (1000 resamples) of the validation set. It shows validation-sampling noise only, not seed-to-seed training noise, so a CI that excludes 0 is still not evidence of a benefit on its own.

| Model | Finding | AUROC base | AUROC CLAHE | Δ AUROC [95% CI] | AP base | AP CLAHE | Δ AP [95% CI] |
|---|---|---|---|---|---|---|---|
| DenseNet-121 | Pneumonia | 0.7133 | 0.7064 | -0.0069 [-0.0350, +0.0196] | 0.1189 | 0.1240 | +0.0051 [-0.0171, +0.0285] |
| DenseNet-121 | Atelectasis | 0.7773 | 0.7714 | -0.0059 [-0.0184, +0.0054] | 0.7214 | 0.6985 | -0.0229 [-0.0439, -0.0050] |
| DenseNet-121 | Cardiomegaly | 0.9082 | 0.9075 | -0.0007 [-0.0141, +0.0126] | 0.5808 | 0.5810 | +0.0001 [-0.0294, +0.0353] |
| DenseNet-121 | Effusion | 0.8621 | 0.8459 | -0.0162 [-0.0249, -0.0076] | 0.8211 | 0.8076 | -0.0135 [-0.0320, +0.0021] |
| DenseNet-121 | Fibrosis | 0.8545 | 0.8465 | -0.0080 [-0.0233, +0.0097] | 0.4343 | 0.3920 | -0.0423 [-0.0755, -0.0096] |
| DenseNet-121 | macro | 0.8231 | 0.8155 | -0.0075 [-0.0158, +0.0008] | 0.5353 | 0.5206 | -0.0147 [-0.0264, -0.0017] |
| ViT-S/16 | Pneumonia | 0.7156 | 0.7092 | -0.0065 [-0.0335, +0.0200] | 0.1216 | 0.1184 | -0.0031 [-0.0311, +0.0240] |
| ViT-S/16 | Atelectasis | 0.7730 | 0.7757 | +0.0027 [-0.0064, +0.0119] | 0.7108 | 0.7168 | +0.0060 [-0.0077, +0.0186] |
| ViT-S/16 | Cardiomegaly | 0.9149 | 0.9100 | -0.0049 [-0.0167, +0.0067] | 0.5949 | 0.5687 | -0.0262 [-0.0557, +0.0011] |
| ViT-S/16 | Effusion | 0.8556 | 0.8536 | -0.0020 [-0.0095, +0.0056] | 0.8183 | 0.8239 | +0.0056 [-0.0038, +0.0167] |
| ViT-S/16 | Fibrosis | 0.8345 | 0.8466 | +0.0121 [-0.0051, +0.0305] | 0.3769 | 0.3727 | -0.0042 [-0.0396, +0.0307] |
| ViT-S/16 | macro | 0.8187 | 0.8190 | +0.0003 [-0.0073, +0.0080] | 0.5245 | 0.5201 | -0.0044 [-0.0161, +0.0076] |
| CNN-Transformer hybrid | Pneumonia | 0.6866 | 0.6846 | -0.0020 [-0.0268, +0.0245] | 0.1024 | 0.0981 | -0.0042 [-0.0250, +0.0148] |
| CNN-Transformer hybrid | Atelectasis | 0.7734 | 0.7671 | -0.0063 [-0.0150, +0.0032] | 0.7241 | 0.7081 | -0.0160 [-0.0279, -0.0029] |
| CNN-Transformer hybrid | Cardiomegaly | 0.8956 | 0.8939 | -0.0017 [-0.0138, +0.0109] | 0.5710 | 0.5553 | -0.0158 [-0.0449, +0.0097] |
| CNN-Transformer hybrid | Effusion | 0.8594 | 0.8597 | +0.0003 [-0.0058, +0.0075] | 0.8241 | 0.8201 | -0.0040 [-0.0128, +0.0061] |
| CNN-Transformer hybrid | Fibrosis | 0.8446 | 0.8423 | -0.0023 [-0.0199, +0.0149] | 0.3549 | 0.3803 | +0.0254 [-0.0124, +0.0576] |
| CNN-Transformer hybrid | macro | 0.8119 | 0.8095 | -0.0024 [-0.0094, +0.0054] | 0.5153 | 0.5124 | -0.0029 [-0.0151, +0.0080] |

## Checks

- DenseNet-121: configs differ only in preprocessing.clahe.enabled (plus the run name)
- ViT-S/16: configs differ only in preprocessing.clahe.enabled (plus the run name)
- CNN-Transformer hybrid: configs differ only in preprocessing.clahe.enabled (plus the run name)
- Recomputed validation AUROC/AP match each run's validation_metrics.json exactly.
- Same 3,802 validation images and identical labels in every pair.
