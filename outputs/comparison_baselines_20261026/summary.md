# Baseline comparison (seed 42, BCE, no CLAHE)

Validation numbers at tuned thresholds are optimistic (thresholds were tuned on the same split).
Test thresholds are the frozen validation-tuned ones. CIs: 95% patient-level bootstrap, 1,000 resamples.

## Validation split

| Model | Finding | AUROC | AUROC 95% CI | AP | AP 95% CI | Precision | Recall | Specificity | F1 |
|---|---|---|---|---|---|---|---|---|---|
| DenseNet-121 | Pneumonia | 0.7133 | – | 0.1189 | – | 0.174 | 0.268 | 0.941 | 0.211 |
| DenseNet-121 | Atelectasis | 0.7773 | – | 0.7214 | – | 0.600 | 0.757 | 0.642 | 0.670 |
| DenseNet-121 | Cardiomegaly | 0.9082 | – | 0.5808 | – | 0.592 | 0.587 | 0.959 | 0.590 |
| DenseNet-121 | Effusion | 0.8621 | – | 0.8211 | – | 0.714 | 0.827 | 0.752 | 0.766 |
| DenseNet-121 | Fibrosis | 0.8545 | – | 0.4343 | – | 0.468 | 0.403 | 0.965 | 0.433 |
| DenseNet-121 | macro | 0.8231 | – | 0.5353 | – | 0.510 | 0.568 | 0.852 | 0.534 |
| ViT-S/16 | Pneumonia | 0.7156 | – | 0.1216 | – | 0.159 | 0.292 | 0.928 | 0.205 |
| ViT-S/16 | Atelectasis | 0.7730 | – | 0.7108 | – | 0.599 | 0.772 | 0.633 | 0.675 |
| ViT-S/16 | Cardiomegaly | 0.9149 | – | 0.5949 | – | 0.611 | 0.593 | 0.962 | 0.602 |
| ViT-S/16 | Effusion | 0.8556 | – | 0.8183 | – | 0.715 | 0.811 | 0.758 | 0.760 |
| ViT-S/16 | Fibrosis | 0.8345 | – | 0.3769 | – | 0.376 | 0.392 | 0.951 | 0.384 |
| ViT-S/16 | macro | 0.8187 | – | 0.5245 | – | 0.492 | 0.572 | 0.846 | 0.525 |
| CNN-Transformer hybrid | Pneumonia | 0.6866 | – | 0.1024 | – | 0.110 | 0.393 | 0.854 | 0.172 |
| CNN-Transformer hybrid | Atelectasis | 0.7734 | – | 0.7241 | – | 0.565 | 0.819 | 0.553 | 0.669 |
| CNN-Transformer hybrid | Cardiomegaly | 0.8956 | – | 0.5710 | – | 0.607 | 0.527 | 0.966 | 0.564 |
| CNN-Transformer hybrid | Effusion | 0.8594 | – | 0.8241 | – | 0.720 | 0.830 | 0.759 | 0.771 |
| CNN-Transformer hybrid | Fibrosis | 0.8446 | – | 0.3549 | – | 0.328 | 0.496 | 0.923 | 0.395 |
| CNN-Transformer hybrid | macro | 0.8119 | – | 0.5153 | – | 0.466 | 0.613 | 0.811 | 0.514 |

## Test split

| Model | Finding | AUROC | AUROC 95% CI | AP | AP 95% CI | Precision | Recall | Specificity | F1 |
|---|---|---|---|---|---|---|---|---|---|
| DenseNet-121 | Pneumonia | 0.7187 | 0.6918–0.7452 | 0.1913 | 0.1499–0.2473 | 0.197 | 0.344 | 0.903 | 0.251 |
| DenseNet-121 | Atelectasis | 0.7190 | 0.7021–0.7354 | 0.6153 | 0.5876–0.6450 | 0.532 | 0.686 | 0.624 | 0.599 |
| DenseNet-121 | Cardiomegaly | 0.8734 | 0.8479–0.8931 | 0.6149 | 0.5509–0.6688 | 0.631 | 0.549 | 0.954 | 0.587 |
| DenseNet-121 | Effusion | 0.7997 | 0.7865–0.8130 | 0.8086 | 0.7890–0.8281 | 0.694 | 0.886 | 0.530 | 0.778 |
| DenseNet-121 | Fibrosis | 0.8449 | 0.8226–0.8671 | 0.2994 | 0.2451–0.3598 | 0.343 | 0.246 | 0.975 | 0.286 |
| DenseNet-121 | macro | 0.7911 | 0.7817–0.8018 | 0.5059 | 0.4871–0.5264 | 0.479 | 0.542 | 0.797 | 0.500 |
| ViT-S/16 | Pneumonia | 0.7159 | 0.6912–0.7414 | 0.1816 | 0.1499–0.2251 | 0.200 | 0.389 | 0.892 | 0.265 |
| ViT-S/16 | Atelectasis | 0.7346 | 0.7187–0.7511 | 0.6437 | 0.6194–0.6699 | 0.548 | 0.698 | 0.641 | 0.614 |
| ViT-S/16 | Cardiomegaly | 0.8796 | 0.8603–0.8967 | 0.6155 | 0.5535–0.6700 | 0.676 | 0.486 | 0.967 | 0.566 |
| ViT-S/16 | Effusion | 0.7935 | 0.7792–0.8082 | 0.8030 | 0.7795–0.8259 | 0.688 | 0.878 | 0.522 | 0.772 |
| ViT-S/16 | Fibrosis | 0.8407 | 0.8175–0.8635 | 0.2766 | 0.2256–0.3358 | 0.303 | 0.324 | 0.960 | 0.313 |
| ViT-S/16 | macro | 0.7928 | 0.7835–0.8032 | 0.5041 | 0.4865–0.5236 | 0.483 | 0.555 | 0.796 | 0.506 |
| CNN-Transformer hybrid | Pneumonia | 0.7054 | 0.6781–0.7314 | 0.1566 | 0.1308–0.1944 | 0.155 | 0.450 | 0.830 | 0.231 |
| CNN-Transformer hybrid | Atelectasis | 0.7109 | 0.6946–0.7263 | 0.6216 | 0.5950–0.6506 | 0.484 | 0.786 | 0.477 | 0.599 |
| CNN-Transformer hybrid | Cardiomegaly | 0.8707 | 0.8501–0.8885 | 0.6000 | 0.5377–0.6558 | 0.657 | 0.488 | 0.964 | 0.560 |
| CNN-Transformer hybrid | Effusion | 0.8029 | 0.7899–0.8161 | 0.8157 | 0.7963–0.8341 | 0.690 | 0.888 | 0.521 | 0.777 |
| CNN-Transformer hybrid | Fibrosis | 0.8135 | 0.7803–0.8459 | 0.2476 | 0.1999–0.3044 | 0.241 | 0.356 | 0.940 | 0.287 |
| CNN-Transformer hybrid | macro | 0.7807 | 0.7698–0.7924 | 0.4883 | 0.4731–0.5067 | 0.445 | 0.594 | 0.746 | 0.491 |

## Checks

- No undefined threshold metrics; all reported metrics reproduce from the saved predictions.
