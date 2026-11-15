# Foundation — Fine-tuning Setup

**Task:** Adapt the pretrained models to BrEaST using the same canonical train / validation / test cases as the frozen evaluations.

## Notebooks

| Notebook | Models / task | Setup |
|---|---|---|
| `classification_fine_tuned.ipynb` | USFM, EchoCare, OpenUS, RadImageNet — binary classification | Full encoder + head fine-tuning; up to 30 epochs, validation-based selection |
| `samus_fine_tuned.ipynb` | SAMUS — segmentation | Full fine-tuning with **oracle single-positive-point prompts**; up to 35 epochs |
| `ultrasam_fine_tuned.ipynb` | UltraSam — segmentation | Official MMEngine `UltraSAM_point_refine.py` workflow with **point-only train / validation / test prompts**; up to 35 epochs |

UltraSam performs an accelerator smoke test before production training. Its default physical batch size is 1 with gradient accumulation of 4; the best checkpoint is selected using validation `coco/segm_mAP` and saved under a run-specific directory.

## Prerequisites and run policy

- Requires the pretrained weights / model-specific dependencies, root `stratified_split.json`, and BrEaST manifest.
- `RUN_POLICY = "reuse"` (default) skips a completed, compatible model run and protects incomplete checkpoints.
- `RUN_POLICY = "retrain"` deliberately starts a fresh run and archives or separates earlier artifacts; it **does not resume optimizer state**.
- Run the three notebooks with **Restart Kernel → Run All**. For UltraSam, verify that the point-mode preflight succeeds on your CUDA / MPS environment before committing to a full run.

## Outputs

```text
foundation_fine_tuned/results/
├── classification/<model>/
│   ├── best.pt
│   ├── history.csv
│   ├── test_predictions.csv
│   └── test_metrics.json
├── segmentation/samus/
│   ├── best.pt
│   ├── samus_test_masks_metrics.csv
│   └── test_metrics.json
└── segmentation/ultrasam/
    ├── runs/<run-id>/best_*.pth
    ├── ultrasam_test_masks_metrics.csv
    └── test_metrics.json
```

All segmentation evaluations are **oracle point-prompted**, not automatic lesion detection. The test split is never used for model selection.
