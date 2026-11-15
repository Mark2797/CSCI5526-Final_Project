# Baseline — Fine-tuned and Scratch Setup

**Task:** Compare standard ImageNet initialization with training the same architecture from scratch. **Random frozen encoders are not included.**

## Notebooks and configurations

| Notebook | Architecture | Experiments | Trainable |
|---|---|---|---|
| `classification_baseline_fine_tuned.ipynb` | ResNet-50 | `imagenet` full fine-tuning; `random` from scratch | Entire model |
| `segmentation_baseline_fine_tuned.ipynb` | U-Net / ResNet-34 | `imagenet` full fine-tuning; `random` from scratch | Entire model |

The segmentation baseline predicts a mask directly; **no oracle prompt** is used.

## Data and training

- Requires the unchanged root `stratified_split.json` and BrEaST manifest.
- Classification: 224 × 224, batch size 16; segmentation: 256 × 256, batch size 8.
- Both: maximum 100 epochs; early stopping patience 15. The best model and segmentation threshold are selected on validation data, not test data.
- `RESUME_TRAINING = True` resumes a compatible interrupted training run from its last checkpoint. For a clean new run, clear the relevant saved checkpoints/results first.

## Run and outputs

Run both notebooks with **Restart Kernel → Run All**:

```text
baseline_fine_tuned/results/
├── classification/
│   ├── checkpoints/resnet50_imagenet_best.pt
│   ├── checkpoints/resnet50_random_best.pt
│   ├── classification_summary.csv
│   └── figures/
└── segmentation/
    ├── checkpoints/unet_resnet34_imagenet_best.pt
    ├── checkpoints/unet_resnet34_random_best.pt
    ├── segmentation_summary.csv
    └── figures/
```

Per-case classification predictions, segmentation scores and training histories are saved alongside summaries. The `random` runs here are **trained from scratch**, not random frozen probes.
