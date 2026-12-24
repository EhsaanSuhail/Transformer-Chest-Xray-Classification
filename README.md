# Transformer Chest X-ray Classification (PNEUMORA)

A research and engineering project that compares three deep-learning architectures — **DenseNet-121**, **ViT-S/16** and a **hybrid CNN–Transformer** — for multi-label classification of five findings on frontal chest X-rays: **Pneumonia, Atelectasis, Cardiomegaly, Effusion and Fibrosis**. It contains the full training and evaluation pipeline, patient-level bootstrap statistics, the saved results, and a Streamlit application for exploring the models.

**Author:** Ehsaan Abdul Sami

> **Research prototype. Not a medical device; not for diagnosis or treatment decisions.**

> **Test results are retrospective.** Each checkpoint was evaluated once on the test split, on 26 October 2026. Those numbers were visible before the model-selection rule was written (8 November 2026), so every test figure here is a retrospective analysis of previously generated predictions, not a blind evaluation. Macro AUROC was fixed as the primary metric in a design document dated 13 October 2026, before training; the selection rule itself was finalised after the test results were visible. DenseNet-121 was chosen from validation evidence only. Details: [Evaluation protocol](#evaluation-protocol-and-integrity-notes).

## Key results

| | DenseNet-121 | ViT-S/16 | Hybrid CNN–Transformer |
|---|---:|---:|---:|
| Validation macro AUROC | **0.8231** | 0.8187 | 0.8119 |
| Validation macro AP | **0.5353** | 0.5245 | 0.5153 |
| Test macro AUROC (retrospective) | 0.7911 | **0.7928** | 0.7807 |
| Test macro AP (retrospective) | **0.5059** | 0.5041 | 0.4883 |
| Parameters | **6.95 M** | 21.47 M | 11.76 M |

- DenseNet-121 and ViT-S/16 are **statistically indistinguishable**; their gap is smaller than DenseNet-121's own seed-to-seed spread (SD 0.0049 over three seeds).
- The hybrid has the **lowest AUROC and AP** on both splits but the **highest recall** (0.594 on test), because its validation-selected thresholds are lower. That recall costs specificity (0.746) and precision (0.445).
- Parameter count, latency and memory give **different rankings**: the ViT has the most parameters and the fastest inference; DenseNet-121 has the fewest parameters and is slower at batch size 1.
- ViT-S/16 and the hybrid have single seeds, and the architectures differ in pre-training, learning rate and regularisation. The results describe these specific trained models, not the architectures in general.

## Dataset and preprocessing

**Source.** A subset of NIH **ChestX-ray14**: **28,397** frontal images from **9,777** patients, stored as 8-bit grayscale PNG at **224 × 224**. The dataset is not included (see [What is not included](#what-is-not-included)).

**Subset recipe.** All 25,397 images with at least one of the five findings, plus 3,000 randomly sampled "No Finding" images (`sample(n=3000, random_state=42)` from the 60,361 No Finding images, sorted by file name). "No Finding" means all five labels are 0; it is not a sixth class. The recipe was cross-checked against the public NIH metadata and reproduces the subset and the split membership exactly. The preparation notebook is not part of this repository, and the resize filter used for the stored 224 × 224 files (Lanczos, from the author's recollection) cannot be verified from those files.

**Splits.** Patient-level; no patient is in more than one split (checked at the start of every run). Test = the images assigned to the test set by the NIH-provided `test_list.txt`; the remaining patients are split 80/20 into train and validation with `train_test_split(test_size=0.20, random_state=42)`.

| Split | Images | Patients | Images / patient | Pneumonia | Atelectasis | Cardiomegaly | Effusion | Fibrosis | No finding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 16,059 | 6,830 | 2.35 | 4.4% | 41.7% | 8.5% | 43.8% | 6.1% | 12.7% |
| Validation | 3,802 | 1,708 | 2.23 | 4.4% | 41.5% | 9.2% | 42.8% | 7.0% | 12.1% |
| Test | 8,536 | 1,239 | 6.89 | 6.5% | 38.4% | 12.5% | 54.6% | 5.1% | 6.0% |

The test split has a different case mix (three times more images per patient, more Effusion, half as many normal images). All models lose about 0.03 macro AUROC from validation to test, which is consistent with, but not proof of, a distribution shift.

**Preprocessing** (`data/`; the same for all models): grayscale → `ToTensor` → `Normalize(0.5, 0.5)` → 1 × 224 × 224 in [−1, 1]. Training-only augmentation: rotation ±10°, translation ≤ 5%, brightness and contrast ±10%. **Horizontal flips are disabled** because left–right anatomy is diagnostic. Optional CLAHE is implemented and off; it did not help on validation (macro AUROC with / without: DenseNet 0.8155 / 0.8231, ViT 0.8190 / 0.8187, hybrid 0.8095 / 0.8119).

## Model architectures

All networks map a 1 × 224 × 224 image to five logits; one sigmoid per logit gives five independent probabilities.

![Methodology pipeline](outputs/final_project/figures/fig14_pipeline.png)

![Architecture diagrams](outputs/final_project/figures/fig13_architectures.png)

| Model | Structure | Pre-training | Parameters |
|---|---|---|---:|
| **DenseNet-121** (`models/cnn_baseline.py`) | 4 dense blocks (6/12/24/16 layers) → global average pooling → Linear 1024→5 | ImageNet-1k (torchvision `IMAGENET1K_V1`) | 6,952,709 |
| **ViT-S/16** (`models/vision_transformer.py`) | 196 patches → 384-d tokens + [CLS] + learned positions → 12 blocks, 6 heads → Linear 384→5 | ImageNet-21k, fine-tuned on 1k (timm `vit_small_patch16_224.augreg_in21k_ft_in1k`) | 21,470,981 |
| **Hybrid** (`models/cnn_transformer_hybrid.py`) | DenseNet blocks 1–3 → 1 × 1 projection to 384 → 196 tokens + fixed 2-D sine–cosine positions → 4 Transformer layers, 6 heads → mean pooling → Linear 384→5 | DenseNet blocks 1–3 only; the rest is random | 11,757,317 |

- Single-channel input: each pretrained first convolution / patch embedding is adapted by summing its RGB kernels.
- **63.7% of the hybrid's parameters are randomly initialised**, whereas the other two start fully pretrained, so its lower accuracy cannot be attributed to the architecture alone; pre-training is confounded with design.

## Training and evaluation protocol

| Setting | DenseNet-121 | ViT-S/16 | Hybrid |
|---|---|---|---|
| Loss, optimiser | unweighted BCE; AdamW, weight decay 0.05 (not on biases, norms, embeddings) | same | same |
| Peak learning rate | 1 × 10⁻⁴ | **5 × 10⁻⁵** | 1 × 10⁻⁴ |
| Schedule | 2-epoch warm-up, cosine decay to a 1% floor | same, **2% floor** | as DenseNet |
| Model-specific regularisation | none | **drop-path 0.1** | **dropout 0.1** (tokens and Transformer layers) |
| Batch, precision, clipping | 32, fp16 mixed precision, clip 1.0 | same | same |
| Early stopping | validation macro AUROC, patience 5 | same | same |
| Best epoch / epochs run | 5 / 10 | 10 / 15 | 5 / 10 |

The three models share one data, loss, optimiser-family, early-stopping and metric pipeline, but peak learning rate, regularisation and pre-training differ, and tuning effort was unequal (12 follow-up runs for DenseNet-121, 5 for ViT-S/16, 1 for the hybrid). The exact settings of each run are in `outputs/<run>/config.yaml`.

**Thresholds.** For each model and finding, the threshold maximises F1 on the validation split; thresholds are never shared between models and are stored with the checkpoint's SHA-256 in each run's `thresholds.json`.

| Finding | DenseNet-121 | ViT-S/16 | Hybrid |
|---|---:|---:|---:|
| Pneumonia | 0.158 | 0.192 | 0.089 |
| Atelectasis | 0.296 | 0.414 | 0.273 |
| Cardiomegaly | 0.454 | 0.285 | 0.384 |
| Effusion | 0.281 | 0.273 | 0.205 |
| Fibrosis | 0.238 | 0.122 | 0.097 |

**Statistics.** 95% intervals come from a patient-level bootstrap (1,000 resamples, seed 0, shared by all models, so differences are paired). A difference is called significant only when its interval excludes zero. Intervals capture patient-sampling uncertainty, not training-seed variability or distribution shift.

**Environment.** Python 3.10.0, torch 2.14.1 (CUDA 12.6), torchvision 0.29.1, timm 1.0.30, scikit-learn 1.7.2; one NVIDIA RTX 3050 Laptop GPU (4 GB). Training is not bit-wise deterministic: same-seed DenseNet-121 runs differed by up to 0.004 validation macro AUROC.

### Evaluation protocol and integrity notes

- **Test use.** Each frozen checkpoint was evaluated on the test split once, on 26 October 2026, before any follow-up tuning. The later model-selection freeze (8 November 2026) reuses those predictions; no checkpoint was run on the test split again.
- **Primary metric vs. selection rule.** Macro AUROC as the primary metric is recorded in a design document dated 13 October 2026 (not in this repository). The rule that picked the final model was written on 8 November, **after** the test values were visible; it uses validation evidence only and chose DenseNet-121 although ViT-S/16 has a slightly higher, non-significant test macro AUROC.
- **Freeze record.** `outputs/final_project/model_selection/` holds the hash-sealed freeze record. Its statement that no test file was opened in the follow-up phases is imprecise: every run, including the validation-only follow-ups, read the test split's `labels.csv` at start-up for the patient-overlap check. No follow-up run computed test metrics or used test images.
- **Sealed files** keep the original local Windows paths so that their SHA-256 seals stay valid. Some reports mention file-access audit logs (`audit_*.json`), which are internal and not distributed.

## Results

Intervals are 95% patient-level bootstrap intervals; **test rows are retrospective**. Accuracy is not reported: with 4.4% Pneumonia, "always negative" would be 95.6% accurate.

| Model | Validation macro AUROC | Validation macro AP | Test macro AUROC (retro.) | Test macro AP (retro.) |
|---|---|---|---|---|
| DenseNet-121 | 0.8231 [0.8101, 0.8335] | 0.5353 [0.5135, 0.5586] | 0.7911 [0.7817, 0.8018] | 0.5059 [0.4871, 0.5264] |
| ViT-S/16 | 0.8187 [0.8060, 0.8307] | 0.5245 [0.5035, 0.5492] | 0.7928 [0.7835, 0.8032] | 0.5041 [0.4865, 0.5236] |
| Hybrid | 0.8119 [0.7999, 0.8243] | 0.5153 [0.4962, 0.5384] | 0.7807 [0.7698, 0.7924] | 0.4883 [0.4731, 0.5067] |

![Macro AUROC with confidence intervals](outputs/final_project/figures/fig01_macro_auroc.png)

**Paired differences** (bold: interval excludes zero):

| Split | Comparison | Δ macro AUROC [95% CI] | Δ macro AP [95% CI] |
|---|---|---|---|
| Validation | DenseNet − ViT | +0.0044 [−0.0043, +0.0125] | +0.0108 [−0.0039, +0.0235] |
| Validation | DenseNet − Hybrid | **+0.0112 [+0.0021, +0.0194]** | **+0.0200 [+0.0065, +0.0324]** |
| Validation | ViT − Hybrid | +0.0068 [−0.0022, +0.0165] | +0.0092 [−0.0047, +0.0222] |
| Test (retro.) | DenseNet − ViT | −0.0017 [−0.0075, +0.0044] | +0.0018 [−0.0086, +0.0117] |
| Test (retro.) | DenseNet − Hybrid | **+0.0105 [+0.0039, +0.0173]** | **+0.0176 [+0.0074, +0.0283]** |
| Test (retro.) | ViT − Hybrid | **+0.0122 [+0.0037, +0.0205]** | **+0.0158 [+0.0028, +0.0282]** |

**Threshold-based metrics** at each model's frozen thresholds (validation values are optimistic because the thresholds were tuned there):

| Metric | DenseNet val | ViT val | Hybrid val | DenseNet test | ViT test | Hybrid test |
|---|---:|---:|---:|---:|---:|---:|
| Precision | **0.510** | 0.492 | 0.466 | 0.479 | **0.483** | 0.445 |
| Recall | 0.568 | 0.572 | **0.613** | 0.542 | 0.555 | **0.594** |
| F1 | **0.534** | 0.525 | 0.514 | 0.500 | **0.506** | 0.491 |
| Specificity | **0.852** | 0.846 | 0.811 | **0.797** | 0.796 | 0.746 |

The hybrid's higher recall is a thresholding effect: its lower thresholds flag more images as positive, raising recall and lowering specificity and precision, while its threshold-free AUROC and AP are the lowest. Which trade-off is preferable depends on the relative cost of a missed finding and a false alarm, which this study does not assess.

**Per-finding AUROC** (bold: best of three on that split; per-finding AP, F1 and intervals are in [`reports/metrics_tables.md`](reports/metrics_tables.md)):

| Finding | DenseNet val | ViT val | Hybrid val | DenseNet test | ViT test | Hybrid test |
|---|---:|---:|---:|---:|---:|---:|
| Pneumonia | 0.713 | **0.716** | 0.687 | **0.719** | 0.716 | 0.705 |
| Atelectasis | **0.777** | 0.773 | 0.773 | 0.719 | **0.735** | 0.711 |
| Cardiomegaly | 0.908 | **0.915** | 0.896 | 0.873 | **0.880** | 0.871 |
| Effusion | **0.862** | 0.856 | 0.859 | 0.800 | 0.794 | **0.803** |
| Fibrosis | **0.854** | 0.835 | 0.845 | **0.845** | 0.841 | 0.813 |

No architecture is best on every finding; Pneumonia is the hardest for all three.

![Per-finding AUROC](outputs/final_project/figures/fig03_per_disease_auroc.png)

![ROC curves by architecture, test (retrospective)](outputs/final_project/figures/fig05_roc_by_architecture_test.png)

![Training and validation curves](outputs/final_project/figures/fig10_training_curves.png)

More figures (precision–recall curves, per-finding curves, confusion matrices) are in [`outputs/final_project/figures/`](outputs/final_project/figures/) and [`reports/figures/`](reports/figures/).

### Computational cost

Measured on an NVIDIA RTX 3050 Laptop GPU (4 GB, float16) and the CPU (fp32, 14 threads), using validation images.

| Model | Parameters | Checkpoint | GPU, batch 1 | GPU, batch 64 | CPU, batch 1 | Peak GPU memory (batch 64) | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseNet-121 | 6.95 M | 27.1 MiB | 17.1 ms | 1.69 ms/image | 55.1 ms | 355 MiB | 27.6 min |
| ViT-S/16 | 21.47 M | 82.0 MiB | **6.0 ms** | **1.08 ms/image** | **36.1 ms** | **293 MiB** | 34.3 min |
| Hybrid | 11.76 M | 45.3 MiB | 15.6 ms | 2.06 ms/image | 61.0 ms | 373 MiB | 28.6 min |

DenseNet-121 has roughly 120 small layers, so at batch size 1 kernel-launch overhead dominates; the ViT's 12 wide blocks map well onto GPU matrix multiplication. This is a plausible reading of the measurements, not something the benchmarks isolate.

![Computational efficiency](outputs/final_project/figures/fig11_cost_comparison.png)

## Follow-up experiments

After the baseline comparison, 18 follow-up runs were made on **validation data only** (12 DenseNet-121, 5 ViT-S/16, 1 hybrid), each compared with its baseline by the same paired bootstrap. None was adopted. Configurations are in [`configs/`](configs/), summary tables in `outputs/comparison_*/`.

| Phase | Change (DenseNet-121 unless stated) | Validation macro AUROC | Δ vs baseline [95% CI] |
|---|---|---:|---|
| 1 | Lower backbone learning rate | 0.802 – 0.814 | all significantly worse |
| 2 | Cosine schedule matched to run length | 0.8274 | +0.0043 [−0.0010, +0.0102] |
| 3 | Phase 2 replicated at seeds 43, 44 | 3-seed mean | +0.0029 [−0.0011, +0.0066] |
| 4 | Stronger augmentation | 0.8250 | +0.0019 [−0.0037, +0.0084] |
| 4 | Classifier-head dropout 0.2 | 0.8220 | −0.0011 [−0.0067, +0.0046] |
| 5 | Layer-wise learning-rate decay 0.8 | 0.8187 | −0.0044 [−0.0098, +0.0015] |

No change beat the DenseNet-121 baseline beyond seed noise (baseline 0.8231 / 0.8140 / 0.8151 at seeds 42 / 43 / 44). The uneven tuning means the ViT and hybrid are less optimised than DenseNet-121, which, if anything, favours DenseNet-121 in the comparison.

## Dashboard

PNEUMORA is a four-page Streamlit app: **Home**, **X-Ray Classification**, **Model Comparison** and **Dataset & Results**. The classification page runs one or all three frozen models on an uploaded image and shows the five probabilities against each model's own threshold. See [`dashboard/README.md`](dashboard/README.md).

| Home | X-Ray Classification |
|---|---|
| ![Home page](docs/images/dashboard_home.png) | ![Classification page](docs/images/dashboard_classify.png) |

| Model Comparison | Dataset & Results |
|---|---|
| ![Model comparison page](docs/images/dashboard_comparison.png) | ![Dataset and results page](docs/images/dashboard_results.png) |

The classification page needs the three trained checkpoints (not distributed here) and accepts only the frozen ones, whose SHA-256 hashes it verifies. The other three pages run without checkpoints. The example image (`dashboard/assets/example_validation_xray.png`) is NIH ChestX-ray14 image `00000044_002.png`; see [Data and attribution](#data-and-attribution).

## Installation and usage

Python 3.10+; a CUDA GPU is recommended for training and optional for inference.

```bash
git clone https://github.com/EhsaanSuhail/Transformer-Chest-Xray-Classification.git
cd Transformer-Chest-Xray-Classification
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1

# Install PyTorch first, matching your CUDA version: https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

**Data.** Obtain ChestX-ray14 from the NIH Clinical Center (<https://nihcc.app.box.com/v/ChestXray-NIHCC>), build the subset above and arrange it as below (columns `Image Index, Patient ID, Pneumonia, Atelectasis, Cardiomegaly, Effusion, Fibrosis`). The code looks for `CXR_5_Disease/` next to the repository folder; otherwise set `CXR_DATA_ROOT` or pass `--data-root`.

```
CXR_5_Disease/{train,validation,test}/  labels.csv  images/*.png
```

```bash
export CXR_DATA_ROOT=/path/to/CXR_5_Disease        # PowerShell: $env:CXR_DATA_ROOT = "D:\data\CXR_5_Disease"
python -m data.validation --image-check full        # integrity and patient-leakage check (read-only)

# Train (the three baseline settings)
python train.py --config configs/default.yaml --model cnn    --set scheduler.warmup_epochs=2
python train.py --config configs/default.yaml --model hybrid --set scheduler.warmup_epochs=2
python train.py --config configs/default.yaml --model vit    --lr 5e-5 --set scheduler.warmup_epochs=2 scheduler.min_lr_ratio=0.02
python train.py --config configs/regularisation/R1_dropout_s42.yaml    # a follow-up experiment

# Evaluate with the run's frozen thresholds
python evaluate.py --run-dir outputs/<run> --split validation
python evaluate.py --run-dir outputs/<run>          # test split; each access is logged (use sparingly)

# Predict on images with a run folder that contains best.pt, config.yaml, thresholds.json
python scripts/predict_image.py --run-dir outputs/<run> path/to/image.png

# Dashboard
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py

# Tests
python -m pytest -q                                  # unit and pipeline tests
python -m pytest dashboard -q                        # needs checkpoints and the dataset; skipped otherwise
```

The commands above reproduce the three frozen run configurations apart from `num_workers` and the progress bar. Results will differ slightly from the saved ones. `predict_image.py` refuses a checkpoint whose SHA-256 differs from the hash in the run's `thresholds.json`: with the frozen runs that means the original, undistributed checkpoint; a run you trained yourself works because its own `thresholds.json` stores its hash. `tests/test_pipeline.py::test_real_dataset_batch` reads the real dataset, including the test split's `labels.csv`.

The scripts in [`analysis/`](analysis/) rebuild `reports/` from saved results and never train or evaluate a model; `statistical_analysis.py` and `generate_visualizations.py` need the per-image validation predictions, which are not distributed, so the shipped tables and figures are the reference output.

## Repository structure

```
.
├── train.py, evaluate.py        command-line entry points
├── configs/                     default.yaml and the follow-up experiment configurations
├── data/ models/ training/ evaluation/ utils/
├── analysis/                    rebuilds reports/ from saved results
├── scripts/predict_image.py     command-line inference with a frozen run
├── dashboard/                   PNEUMORA Streamlit app, assets and tests
├── tests/                       unit and pipeline tests
├── reports/                     aggregate metric tables, statistics, figures
├── docs/images/                 dashboard screenshots
└── outputs/
    ├── final_project/           figures, model-selection freeze record, test and validation tables, benchmarks, documentation
    ├── cnn_bce_… vit_bce_… hybrid_bce_…   frozen runs: config, thresholds, history, validation metrics
    ├── comparison_*/            summary tables of the follow-up experiments
    └── experiment_registry.csv
```

## Limitations and future work

- **Retrospective test analysis**; there is no blind, independent test evaluation.
- **Single seeds** for ViT-S/16 and the hybrid, and one follow-up run for the hybrid, so its last place is the least certain result.
- **Confounded comparison:** architecture is entangled with pre-training, peak learning rate, drop-path/dropout and tuning effort.
- **Label quality:** ChestX-ray14 labels were mined automatically from reports and contain errors; Pneumonia is partly a clinical diagnosis and is the hardest finding (AUROC about 0.69–0.72).
- **Scope:** one source dataset, no external validation, 224 × 224 images, 5 of 14 labels, and an enriched subset (3,000 of 60,361 No Finding images) whose case mix is not a screening population; the test split's case mix differs from train and validation.
- **Threshold transfer:** validation F1-optimal thresholds transfer imperfectly (DenseNet-121 Effusion specificity: 0.752 validation, 0.530 test).
- **No clinical validation:** no reader study, calibration analysis or subgroup analysis.

Future work: repeat ViT-S/16 and the hybrid over several seeds with equal tuning budgets (test split untouched); a hybrid with pretrained Transformer layers, to separate architecture from pre-training; evaluation on an independent dataset with frozen thresholds; calibration analysis, higher resolution and weighted or focal losses for rare findings; and publishing the checkpoints (for example as release assets) so the dashboard runs out of the box.

## What is not included

| Not in the repository | Why |
|---|---|
| NIH ChestX-ray14 images and the processed `CXR_5_Disease` dataset, including every `labels.csv` | Size, dataset terms, and patient IDs in the label files (one public example image is bundled for the dashboard) |
| Model checkpoints (`best.pt`, 28–330 MB per run) | Size |
| Per-image prediction files | Patient-level image IDs and labels; the aggregate tables derived from them are included |
| The dataset-preparation notebook | It was a hosted notebook outside the project files; the recipe is described above |
| Internal audit logs, working reports and unpublished manuscripts | Internal working material |

## Data and attribution

- **Data.** ChestX-ray14 is provided by the NIH Clinical Center (<https://nihcc.app.box.com/v/ChestXray-NIHCC>), which is the data provider. Please acknowledge the NIH Clinical Center, link the download site, cite the paper below and make no attempt to re-identify any subject.
  - X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, R. M. Summers. *ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases.* CVPR 2017.
- **Example image.** `dashboard/assets/example_validation_xray.png` is image `00000044_002.png` of that dataset, converted to 224 × 224. The NIH data are distributed without usage restrictions beyond the attribution above.
- **Models and libraries.**
  - G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger. *Densely connected convolutional networks.* CVPR 2017 (torchvision `densenet121`).
  - A. Dosovitskiy et al. *An image is worth 16×16 words: Transformers for image recognition at scale.* ICLR 2021 (timm `vit_small_patch16_224`).
  - A. Steiner et al. *How to train your ViT? Data, augmentation, and regularization in vision Transformers.* TMLR 2022 (`augreg_in21k_ft_in1k` weights).
  - PyTorch, torchvision, timm, scikit-learn, pandas, NumPy, Matplotlib, Pillow, OpenCV and Streamlit, each under its own licence.

No licence has been chosen for this repository yet; until one is added, all rights are reserved by the author.

*Research prototype. Not intended for clinical use.*
