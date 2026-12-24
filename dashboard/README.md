# PNEUMORA dashboard

A Streamlit application for the project's three trained models — DenseNet-121, ViT-S/16 and the hybrid CNN–Transformer. It has four pages:

| Page | Purpose |
|---|---|
| **Home** | Project summary, objectives, key statistics and limitations. |
| **X-Ray Classification** | Upload a frontal chest X-ray (PNG or JPEG), choose a model, and see five independent finding probabilities against that model's own validation-selected threshold. "Compare all three models" runs the three models on the same image. |
| **Model Comparison** | Validation and retrospective test metrics, confidence intervals, per-finding results, thresholds and computational cost. |
| **Dataset & Results** | Dataset composition, split statistics, ROC and precision–recall curves and the research limitations. |

> Research demonstration only. The models are not a diagnostic device, and the probabilities are model outputs, not diagnostic certainty. All test-split numbers shown by the dashboard are **retrospective** (see the main [README](../README.md)).

## Run

From the **repository root**:

```bash
pip install -r requirements.txt            # project dependencies (install PyTorch first, see the main README)
pip install -r dashboard/requirements.txt  # adds Streamlit
streamlit run dashboard/app.py
```

The app opens at <http://localhost:8501>. Theme and server settings are in `dashboard/.streamlit/config.toml` (usage statistics off, uploads limited to 25 MB).

## Checkpoints

The **Home**, **Model Comparison** and **Dataset & Results** pages use pre-built data in `dashboard/assets/` and run without any checkpoint. The **X-Ray Classification** page needs the three trained checkpoints, which are **not** distributed with this repository because of their size. Place them as

```
outputs/cnn_bce_20261026-171105/best.pt
outputs/vit_bce_20261026-173948/best.pt
outputs/hybrid_bce_20261026-181516/best.pt
```

next to the `config.yaml` and `thresholds.json` already in those folders. Without them the page shows a "could not be loaded" message for the model chosen.

Each checkpoint is loaded only if its SHA-256 equals both the hash recorded in that run's `thresholds.json` and the frozen hash written in `MODELS` in `dashboard/inference.py` (the same values as in `outputs/final_project/model_selection/model_selection_freeze.json`), and the thresholds must equal the frozen ones. A checkpoint you have retrained yourself will therefore be refused; this is deliberate, so that the dashboard can only present the frozen research models. To use your own models, change the run folder, SHA-256 and thresholds in the `MODELS` entries of `dashboard/inference.py`.

## How an image is processed

1. The uploaded file is decoded and validated, converted to 8-bit grayscale and resized to 224 × 224 if needed.
2. It is normalised with `Normalize(mean=0.5, std=0.5)`, exactly as in training.
3. The chosen model returns five logits; a sigmoid on each gives five independent probabilities (they do not sum to 100%).
4. Each probability is compared with that model's own frozen threshold, giving five independent Positive/Negative decisions.

No uploaded image is stored, and the dashboard makes no network request.

## Files

```
dashboard/
├── app.py                 entry point and page navigation
├── inference.py           frozen-model loading (with SHA-256 check), preprocessing and prediction
├── ui.py                  shared styling and components
├── views/                 home.py, classify.py, comparison.py, results.py
├── assets/                performance.json (pre-built metrics), figures/, example_validation_xray.png
├── .streamlit/config.toml theme and server settings
├── requirements.txt
└── test_dashboard.py      dashboard test suite
```

`assets/example_validation_xray.png` is a single public, de-identified image from the NIH ChestX-ray14 dataset (`00000044_002.png`, validation split). It backs the "Use the example X-ray" button.

## Tests

```bash
python -m pytest dashboard/test_dashboard.py -p no:cacheprovider -q
```

The suite checks checkpoint loading and integrity, the five outputs and label order, preprocessing, thresholds, CPU fallback, image validation and the four pages. It needs the three checkpoints and the dataset (set `CXR_DATA_ROOT` if the dataset is not next to the repository). The tests use training and validation material only, and the last test asserts that no file of the test split was opened.
