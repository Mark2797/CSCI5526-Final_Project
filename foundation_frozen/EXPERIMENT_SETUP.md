# Foundation — Frozen Evaluation Setup

**Task:** Evaluate pretrained foundation representations without updating their encoders.

## Notebook and models

Run `foundation_frozen.ipynb` for all six models:

| Task | Models | Evaluation method |
|---|---|---|
| Benign vs. malignant classification | USFM, EchoCare, OpenUS, RadImageNet | Frozen encoder + trained logistic-regression linear probe |
| Tumor-mask segmentation | SAMUS, UltraSam | Frozen prompted model; **no additional segmentation training** |

Classification tunes the probe regularization on the canonical validation set, refits on train + validation, then evaluates on test. Segmentation uses **one oracle positive point from each ground-truth tumor mask**; no lesion bounding box is supplied as a prompt.

## Prerequisites and run policy

- Requires prepared BrEaST data and pretrained checkpoints in `models/`.
- Uses root `stratified_split.json`; this is the **only notebook allowed to create it**, if absent. Commit and reuse the resulting file.
- `RUN_POLICY = "reuse"` (default): skip completed model evaluations; stop for incomplete or incompatible results.
- `RUN_POLICY = "recompute"`: explicitly regenerate model evaluations and replace their results.

Run **Restart Kernel → Run All**.

## Outputs

```text
foundation_frozen/results/
├── classification/{usfm,echocare,openus,radimagenet}/
│   ├── frozen_model.pt
│   ├── validation_grid.csv
│   ├── test_predictions.csv
│   └── test_metrics.json
├── segmentation/{samus,ultrasam}/
│   ├── frozen_model.pt
│   ├── test_masks_metrics.csv
│   └── test_metrics.json
├── test_results_summary.csv
└── test_results_summary.json
```

The oracle-point segmentation scores evaluate **mask delineation given a lesion point**, not automatic lesion localization.
