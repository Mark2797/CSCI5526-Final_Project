# Baseline — Frozen Encoder Setup

**Task:** Evaluate standard ImageNet-pretrained CNN features on BrEaST with fixed encoders. **Random frozen encoders are not included.**

## Notebooks and configurations

| Notebook | Model | Frozen | Trainable |
|---|---|---|---|
| `classification_baseline_frozen.ipynb` | ResNet-50 (ImageNet) | Backbone, including BatchNorm statistics | Binary classification head |
| `segmentation_baseline_frozen.ipynb` | U-Net with ResNet-34 (ImageNet) | Encoder, including BatchNorm statistics | Decoder + mask head |

The U-Net is an **unprompted** segmentation model; it does not receive oracle points or boxes.

## Data and training

- Requires root `stratified_split.json` and `data/BrEaST/manifest.csv`.
- Classification: input 224 × 224, batch size 16; segmentation: 256 × 256, batch size 8.
- Both: up to 80 epochs, early stopping patience 15; validation selects the best checkpoint. Segmentation also selects its mask threshold using validation data.
- `RESUME_TRAINING = True` resumes from a compatible last-epoch checkpoint if present. This is **not** the foundation `RUN_POLICY` mechanism.

## Run and outputs

Run both notebooks with **Restart Kernel → Run All**. Results are saved under:

```text
baseline_frozen/results/
├── classification/
│   ├── checkpoints/resnet50_frozen_imagenet_best.pt
│   ├── classification_summary.csv
│   └── figures/
└── segmentation/
    ├── checkpoints/unet_resnet34_frozen_imagenet_best.pt
    ├── segmentation_summary.csv
    └── figures/
```

Each task also saves per-case predictions or mask scores and training history. Classification reports AUROC/AUPRC and threshold-based classification metrics; segmentation reports Dice, IoU and boundary metrics.
