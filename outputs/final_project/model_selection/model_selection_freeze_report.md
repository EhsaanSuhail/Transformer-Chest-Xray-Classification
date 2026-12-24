# Model-selection freeze report

- **Frozen:** 2026-11-08 19:52, before any test metric was computed in the final phase.
- **Authoritative record:** `model_selection_freeze.json`.
- **Seal:** SHA-256 `fc0e3dd3363a178c7e09f5dc8e9f9b2042ea890d99c3aef91743d8ccdce24a5b`, stored in `model_selection_freeze.sha256`.
- **Verification:** `freeze_verification.txt` re-hashed every frozen file: PASS, 18 of 18.

## Selected final model

**DenseNet-121.** The run is `cnn_bce_20261026-171105`, best epoch 5, with validation macro AUROC 0.8231 and AP 0.5353. The rationale is in `architecture_decision_report.md`.

## Frozen artefacts (all three architectures, for the research comparison)

| Architecture | Checkpoint (SHA-256) | Config (SHA-256) | thresholds.json (SHA-256) |
|---|---|---|---|
| DenseNet-121 | `outputs/cnn_bce_20261026-171105/best.pt` (`4c3f3f782592f389e55f48e8990bba685d56a6c8527de4d065df7c8cf0f68bf1`) | `ad1fde3c06b4f4d74411b7603ddfcfbfb500219ade1521dfa38663831481c033` | `d727ea263bfb38d438f7ae1fde19e7549c56e121c507ef6df90b13699a08a526` |
| ViT-S/16 | `outputs/vit_bce_20261026-173948/best.pt` (`e230db8e2d64caf67bd977af319b6718c6575f05552baa42de60cf7304e3031a`) | `55c61a89289f4dc18073e1a5a6ea7cb33316329d480b09e1b8bb459b45f88ff6` | `cfb53bd2f7d2de4375ceaf422b8460b915133c7a26923494b004c837bd33b18c` |
| CNN–Transformer hybrid | `outputs/hybrid_bce_20261026-181516/best.pt` (`1397de0f10269c377ad6ac09f6ad4c5d6773e8cde6e0bde8f40870ad018be519`) | `08e0b4e20923fc3e8453d38b84c8b8613154414d360c03dbc2e8fc45ceb33745` | `507d9f6fe5b9a2ce71faa1f40a9f743d947bc9d982e1a17b98b1e543102c53a6` |

## Frozen thresholds

Each threshold is the per-finding F1-maximising cut-off on validation.

| Architecture | Pneumonia | Atelectasis | Cardiomegaly | Effusion | Fibrosis |
|---|---:|---:|---:|---:|---:|
| DenseNet-121 | 0.158435 | 0.296145 | 0.454321 | 0.281109 | 0.237753 |
| ViT-S/16 | 0.192236 | 0.414425 | 0.284874 | 0.272508 | 0.121895 |
| CNN–Transformer hybrid | 0.088662 | 0.273089 | 0.384161 | 0.205296 | 0.096706 |

The full-precision values are in the JSON record and in each run's `thresholds.json`.

## Test-evaluation protocol (decided before test access)

- **Reuse the existing evaluation.** Each frozen checkpoint was already evaluated **once** on the test split, on 2026-10-26, by `evaluate.py`, before any tuning. That run is reused as the final test evaluation; **no checkpoint is run on the test split again**, because a second run would be a repeated evaluation of the same checkpoint.
- **Verify before use:**
  - each `test_access_log.csv` has exactly one row, and its `checkpoint_sha256` equals the frozen checkpoint;
  - each prediction file matches the dataset's test `labels.csv` (8,536 rows, 1,239 patients, same image IDs, patient IDs and labels), and the three files have identical rows;
  - each prediction file's SHA-256 equals the value in the freeze record.
- **Metrics:** the same code and paired patient bootstrap as the validation comparison (1,000 resamples, seed 0), using the frozen thresholds above.
- **Forbidden:**
  - tuning thresholds on test labels;
  - changing the selected model after seeing test results;
  - re-evaluating any checkpoint or configuration on the test split.

## Disclosures

1. **October test results already exist.** Test results for these checkpoints have existed since 2026-10-26 and were summarised in `outputs/comparison_baselines_20261026/`.
2. **They were visible before the freeze.** The experiment registry, read as an audit input, shows the October test macro AUROCs: DenseNet-121 0.7911, ViT-S/16 0.7928, hybrid 0.7807.
3. **The selection was not test-driven.** The selection rule uses validation evidence only. It selected DenseNet-121 even though ViT-S/16 has the slightly higher October test macro AUROC.
4. **Phases 1–5 never touched test data.** They ran from 2026-11-06 to 2026-11-08, used validation data only, and opened no test file.
