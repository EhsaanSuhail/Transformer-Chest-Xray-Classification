# Model and system documentation

**Project:** Transformer Framework for Multi-Disease Classification on Chest X-Ray Images.

Everything below is taken from the code in this repository and the frozen run configurations. Nothing is assumed.

- **Diagrams:**
  - `../figures/fig13_architectures.png`: the three networks with tensor shapes.
  - `../figures/fig14_pipeline.png`: the training, selection and inference pipeline.

## 1. Task formulation

- **Input:** one frontal chest X-ray, as a grayscale 224×224 PNG from an NIH ChestX-ray14 subset.
- **Output:** five independent probabilities, for Pneumonia, Atelectasis, Cardiomegaly, Effusion and Fibrosis, in this fixed order (`data/dataset.py: LABELS`).
- **Multi-label, not multi-class:**
  - an image can carry any subset of the five findings, including none;
  - each finding has its own logit, its own sigmoid and its own binary cross-entropy term;
  - there is no softmax.
- **No Finding** is not a class. It is simply an image whose five labels are all 0. These are 12.7% of training images, 12.1% of validation images and 6.0% of test images.

## 2. Data and preprocessing (shared by all three models)

| Step | Implementation |
|---|---|
| Dataset | `CXR_5_Disease/{train,validation,test}/labels.csv` + `images/` (kept outside the repository): 28,397 images from 9,777 patients |
| Split | fixed patient-level split: train 16,059 / 6,830 patients; validation 3,802 / 1,708; test 8,536 / 1,239 (images / patients); zero patient overlap, checked at every training start (`data/validation.py`) |
| Loading | PIL, 8-bit grayscale (mode L); resized with bilinear interpolation only if not 224×224 (all images already are) |
| Training augmentation | `RandomAffine(degrees=10, translate=(0.05, 0.05), bilinear, fill=0)` then `ColorJitter(brightness=0.1, contrast=0.1)`. No horizontal or vertical flips, because laterality matters (heart position) |
| Evaluation transform | deterministic: no augmentation |
| Tensor | `ToTensor()` ([0, 1]) then `Normalize([0.5], [0.5])` ([−1, 1]); 1 channel |
| CLAHE | implemented and tested as an ablation (October 2026); it did not help, so it is **off** for every frozen model |
| Data loading | batch 32 (training) / 64 (evaluation), `num_workers = 0` (Windows, 15.6 GB RAM) |

## 3. Architectures

### A. DenseNet-121 (CNN baseline). `models/cnn_baseline.py`

- **Backbone:** torchvision DenseNet-121 with ImageNet-1k weights (`IMAGENET1K_V1`).
  - The first convolution is changed to accept 1 channel. Its kernel is the **sum of the three pretrained RGB kernels**, so a grayscale image gives the same response as the RGB network does on that image copied to three channels.
- **Feature extraction:** stem (7×7 conv stride 2, BN, ReLU, max-pool → 64×56×56), then four dense blocks of 6, 12, 24 and 16 layers. Transitions between them halve the resolution, ending at `norm5` with 1024×7×7.
  - Inside a dense block every layer receives the concatenated feature maps of all earlier layers. This encourages feature reuse and keeps the parameter count low.
- **Head:** ReLU, global average pooling (1024), optional dropout (0 in the frozen model), `Linear(1024, 5)` with zero-initialised bias.
- **Size:** 6,952,709 parameters, all trainable.

### B. Vision Transformer ViT-S/16. `models/vision_transformer.py`

- **Backbone:** `timm.create_model("vit_small_patch16_224", pretrained=True, in_chans=1, num_classes=5, drop_path_rate=0.1)`.
  - The default weights are `augreg_in21k_ft_in1k`: pretrained on ImageNet-21k and fine-tuned on ImageNet-1k.
  - timm sums the RGB patch-embedding kernels for 1-channel input.
  - These weights were trained with mean = std = 0.5, the same normalisation the project uses.
- **Feature extraction:**
  - The 224×224 image is cut into 14×14 = 196 patches of 16×16 pixels. Each patch is linearly embedded to 384 dimensions by a 16×16 convolution with stride 16.
  - A learnable [CLS] token is prepended, and a learned position embedding is added, giving 197×384.
  - 12 Transformer encoder blocks follow, each with 6-head self-attention, a 1,536-unit MLP, pre-LayerNorm and stochastic depth (drop-path) 0.1.
  - Self-attention lets every patch attend to every other patch from the first layer onwards. The model therefore has global context but no built-in locality bias.
- **Head:** final LayerNorm; the [CLS] token (384) goes into `Linear(384, 5)`.
- **Size:** 21,470,981 parameters.

### C. CNN–Transformer hybrid. `models/cnn_transformer_hybrid.py`

- **CNN part (pretrained):** the DenseNet-121 stem plus dense blocks 1–3, built from the **same ImageNet weights as A**. For a 224×224 input this produces a 1024×14×14 feature map at stride 16. The pretrained BatchNorm from transition 3 plus ReLU normalises it.
- **Fusion mechanism:** a **serial** design, in which the CNN feeds the Transformer.
  - A 1×1 convolution (`token_proj`, new) projects the 1024 channels to 384.
  - The 14×14 map is flattened into **196 tokens**, one per spatial location, each a 384-dimensional CNN feature vector.
  - A **fixed** (not learned) 2-D sine-cosine position embedding is added, followed by dropout 0.1.
  - The CNN provides local texture and shape features, and self-attention then relates these features across the whole image.
  - There is no parallel branch, no concatenation of separate CNN and ViT features, and no cross-attention.
- **Transformer part (randomly initialised):** 4 pre-norm `nn.TransformerEncoderLayer`s (d_model 384, 6 heads, feed-forward 1,536, GELU, dropout 0.1), then LayerNorm.
- **Head:** the **mean over the 196 tokens** (there is no [CLS] token) goes into `Linear(384, 5)` with zero-initialised bias.
- **Size:** 11,757,317 parameters. Dense block 4 of DenseNet is not used.

### Output and multi-label prediction (all three models)

1. **Probabilities:** the 5 logits pass through 5 independent sigmoids, giving 5 probabilities. The sigmoid is applied only at evaluation; training uses logits.
2. **Decisions:** finding *k* is predicted present when p_k is at least t_k.
   - t_k is that model's frozen threshold for finding *k*, tuned on validation to maximise F1 (`evaluation/metrics.py: tune_thresholds`).
   - Several findings can be positive at once; none at all is also possible.

## 4. Training methodology (frozen runs)

| Setting | DenseNet-121 | ViT-S/16 | Hybrid |
|---|---|---|---|
| Run | `cnn_bce_20261026-171105` | `vit_bce_20261026-173948` | `hybrid_bce_20261026-181516` |
| Loss | `BCEWithLogitsLoss` (unweighted) | same | same |
| Optimizer | AdamW, betas (0.9, 0.999), weight decay 0.05; no decay on biases, norm layers, position embeddings and [CLS] token | same | same |
| Peak learning rate | 1e-4 (all layers) | 5e-5 (all layers) | 1e-4 (all layers) |
| LR schedule | per update: linear warm-up over 2 epochs, then cosine decay over the 30-epoch budget to 1% of peak | same, floor 2% | same as DenseNet |
| Precision / stability | fp16 autocast + GradScaler; gradient-norm clipping 1.0 | same | same |
| Batch / epochs | 32 / at most 30 | same | same |
| Checkpoint selection | after each epoch: validation macro AUROC; save `best.pt` when it improves by more than 0.001; stop after 5 epochs without improvement | same | same |
| Selected epoch / epochs run | 5 / 10 | 10 / 15 | 5 / 10 |
| Training time | 27.6 min | 34.3 min | 28.6 min |
| Seed | 42 | 42 | 42 |

- **Finalisation** (`training/train.py: finalize`):
  - `best.pt` is re-scored on validation;
  - the five thresholds are tuned on those predictions;
  - `thresholds.json` stores them together with the SHA-256 of `best.pt`.
  - `evaluate.py` refuses to run if `best.pt` changes afterwards.

**Controlled experiments after the baselines** (validation only; none adopted):
- **Phase 1:** backbone/head learning rates.
- **Phase 2:** cosine schedule matched to run length.
- **Phase 3:** seed replication of Phase 2.
- **Phase 4:** stronger augmentation; classifier-head dropout.
- **Phase 5:** layer-wise LR decay 0.8.

The research report covers these in its methodology and discussion sections.

## 5. Evaluation metrics

- **AUROC (per finding):**
  - the area under the ROC curve, which is the probability that a random positive image scores above a random negative one;
  - threshold-free; 0.5 = chance, 1.0 = perfect;
  - **not accuracy.**
- **Average precision (AP):**
  - the area under the precision–recall curve, as computed by sklearn's `average_precision_score`;
  - its chance level equals the prevalence, so it is more sensitive to performance on rare findings.
- **Macro averages:** the unweighted mean over the five findings.
- **Threshold metrics** at the frozen thresholds: precision, recall (sensitivity), specificity, F1 and the confusion matrix.
- **Uncertainty:**
  - 95% percentile CIs from a patient-level bootstrap: 1,000 resamples of patients with replacement, seed 0. Patients rather than images are resampled because a patient's images are correlated.
  - Model comparisons are paired: the same resampled patients for every model.

## 6. System requirements

| Item | Used in this project | Minimum for inference |
|---|---|---|
| OS | Windows 11 Pro | any OS with Python 3.10+ |
| GPU | NVIDIA RTX 3050 Laptop, 4 GB, CUDA 12.6 | optional; CPU inference works (36–61 ms per image) |
| RAM | 15.6 GB; training needs at least 4 GB free + 6.5 GB free commit (pre-flight check) | about 2 GB |
| Disk | about 0.1–0.35 GB per run folder | 27–82 MB per checkpoint |
| Software | Python 3.10.0, torch 2.14.1+cu126, torchvision 0.29.1, timm 1.0.30, numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, Pillow 12.3.0, matplotlib 3.10.9, PyYAML, tqdm | same (`requirements.txt`) |

**Inference cost on the RTX 3050**, measured on validation images (`../validation_comparison/model_cost.csv`):

| Model | GPU, ms/image at batch 64 | GPU peak memory at batch 64 | CPU, ms/image at batch 1 |
|---|---:|---:|---:|
| DenseNet-121 | 1.69 | 355 MiB | 55 |
| ViT-S/16 | 1.08 | 293 MiB | 36 |
| Hybrid | 2.06 | 373 MiB | 61 |

## 7. Reproducing inference

```bash
# One or more images with a frozen model; prints 5 probabilities and 0/1 decisions
python scripts/predict_image.py --run-dir outputs/cnn_bce_20261026-171105 path/to/image.png
python scripts/predict_image.py --run-dir outputs/vit_bce_20261026-173948 path/to/image.png
python scripts/predict_image.py --run-dir outputs/hybrid_bce_20261026-181516 path/to/image.png
```

- **Checkpoints are not distributed** with this repository: each run folder needs its `best.pt` next to the shipped `config.yaml` and `thresholds.json`.
- **Integrity check:** the script refuses a checkpoint whose SHA-256 differs from the one frozen in `thresholds.json`.
- **Retraining:** `python train.py --config configs/default.yaml --model <cnn|vit|hybrid>`, then `python evaluate.py --run-dir <run>`. GPU non-determinism (`deterministic: false`) means a retrained model will not reproduce the frozen checkpoint bit for bit (DenseNet-121 runs with the same seed differed by up to about 0.004 validation macro AUROC after two epochs), so its SHA-256 will differ.

## 8. Intended use

This is a **research prototype**.
- It is **not clinically validated**, not a medical device and not suitable for autonomous diagnosis.
- The NIH labels were mined automatically from radiology reports and contain errors.
- Performance on other hospitals, scanners or populations is unknown.
