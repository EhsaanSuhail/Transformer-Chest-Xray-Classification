# Figure inventory (Phase F)

**How these figures were made:**
- Generator: `../scripts/make_figures.py` makes figures 1–12; `../scripts/make_diagrams.py` makes figures 13–14.
- Inputs: saved prediction files and CSVs only. No model is run.
- Labelling: every result figure names its split (VALIDATION or TEST) in the panel title. Validation and test are always in separate, labelled panels.
- Colours: DenseNet-121 blue (solid line, circle marker), ViT-S/16 orange (dashed line, square marker), hybrid aqua (dash-dot line, diamond marker). The palette was checked for colour-vision-deficiency separation, and line style or marker shape is a second cue.
- Axes: AUROC axes span 0.5 (chance) to 1.0; AP, loss and bar axes start at 0.

| File | Content | Split |
|---|---|---|
| `fig01_macro_auroc.png` | Macro AUROC, point estimate and 95% patient-bootstrap CI, per architecture | validation and test (separate panels) |
| `fig02_macro_ap.png` | Macro AP with 95% CI | validation and test |
| `fig03_per_disease_auroc.png` | Per-finding AUROC with 95% CI | validation and test |
| `fig04_per_disease_ap.png` | Per-finding AP with 95% CI; grey tick = prevalence (chance AP) | validation and test |
| `fig05_roc_by_architecture_{validation,test}.png` | ROC curves, one panel per architecture, five findings each | one file per split |
| `fig06_pr_by_architecture_{validation,test}.png` | Precision–recall curves per architecture | one file per split |
| `fig07_roc_by_disease_{validation,test}.png` | ROC curves per finding, three architectures overlaid | one file per split |
| `fig08_pr_by_disease_{validation,test}.png` | Precision–recall curves per finding, three architectures overlaid | one file per split |
| `fig09_confusion_matrices_{validation,test}.png` | 3 × 5 confusion matrices at the frozen validation thresholds (counts and row shares) | one file per split |
| `fig10_training_curves.png` | Training loss, validation loss and validation macro AUROC per epoch; selected epoch marked | training and validation |
| `fig11_cost_comparison.png` | Parameters, training time, GPU and CPU inference time | measured on validation images |
| `fig12_case_mix_by_split.png` | Finding prevalence by split, with images per patient | train / validation / test labels |
| `fig13_architectures.png` | Architecture diagrams of the three models with tensor shapes, drawn from the code | — |
| `fig14_pipeline.png` | Training, selection and inference pipeline | — |

`audit_figures.json` is the file-access audit of the figure run: no dataset file was opened.
