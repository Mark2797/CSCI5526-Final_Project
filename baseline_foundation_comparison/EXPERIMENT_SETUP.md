# Foundation Comparison — Evaluation Setup

**Task:** Compare the **frozen vs. fine-tuned foundation models** using their saved held-out predictions and mask scores. Despite the directory name, these notebooks do **not** include ResNet / U-Net baselines.

## Notebooks

| Notebook | Models | Key outputs |
|---|---|---|
| `classification_comparison.ipynb` | USFM, EchoCare, OpenUS, RadImageNet × frozen/fine-tuned | AUROC, AUPRC, operating-point metrics, ROC/PR plots, paired differences and bootstrap CIs |
| `segmentation_comparison.ipynb` | SAMUS, UltraSam × frozen/fine-tuned | Dice, IoU, precision/recall, HD95 (pixels / image-diagonal %), paired differences and bootstrap CIs |

## Prerequisites and run

- First complete `foundation_frozen/foundation_frozen.ipynb` and all corresponding notebooks in `foundation_fine_tuned/`.
- Keep `stratified_split.json` and the saved per-case result files in their original experiment folders.
- Segmentation comparison validates the shared **oracle single-positive-point protocol** and matching test cases. Old UltraSam box-prompt outputs must not be mixed in.
- **Restart Kernel → Run All**. These notebooks **do not train, fine-tune, or reload neural-network weights**.

## Outputs

```text
baseline_foundation_comparison/results/
├── classification/
│   ├── classification_comparison.csv
│   ├── classification_paired_deltas.csv
│   └── figures/
└── segmentation/
    ├── segmentation_comparison.csv
    ├── segmentation_paired_deltas.csv
    └── figures/
```

Both notebooks also save per-case comparison tables and metadata. Interpretation should account for the use of oracle prompts and possible BrEaST pretraining overlap in OpenUS / UltraSam.
