# CSCI 5526 — BrEaST Project

Quick setup for the BrEaST breast-ultrasound experiments. Detailed experiment configurations are documented in each experiment folder's `EXPERIMENT_SETUP.md`.

## 1. Python environment

Use **Python 3.12** and select the same environment as your Jupyter kernel.

```bash
python3.12 -m venv .venv
source .venv/bin/activate  # macOS / Linux
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For CUDA, install matching `torch` / `torchvision` wheels from the [PyTorch installer](https://pytorch.org/get-started/locally/). Model-specific dependencies may require additional installation and may differ between CUDA, MPS and CPU.

## 2. Prepare and verify

Run from the repository root:

1. `python prepare_breast.py` — download/cache BrEaST and create `data/BrEaST/manifest.csv`.
2. `verify_breast.ipynb` — verify images, masks and clinical metadata.
3. `python prepare_models.py` — download/cache available pretrained weights in `models/`.
4. Add `models/echocare/echocare_encoder.pth` manually from the [official EchoCare repository](https://github.com/CAIR-HKISI/EchoCare).
5. `verify_models.ipynb` — verify architecture and checkpoint loading.

`model_factory.py` and `image_preprocessing.py` are shared Python utilities, not separate setup commands. Use checkpoints only from trusted sources.

## 3. Shared dataset split

All experiments use the root **`stratified_split.json`** (seed `5526`; **150 train / 51 validation / 51 test**). The 252 benign/malignant lesion cases are included; the four normal cases are excluded. `foundation_frozen/foundation_frozen.ipynb` can create this file once if it is missing. **Keep and reuse the same file for every experiment; do not generate independent splits.**

## 4. Experiments

Run each notebook with **Restart Kernel → Run All**. The setup documents specify inputs, training options and output paths.

| Order | Folder | Setup |
|---|---|---|
| 1 | `foundation_frozen/` | [Foundation frozen evaluation](foundation_frozen/EXPERIMENT_SETUP.md) |
| 2 | `baseline_frozen/` | [Frozen ImageNet baselines](baseline_frozen/EXPERIMENT_SETUP.md) |
| 2 | `baseline_fine_tuned/` | [Fine-tuned / scratch baselines](baseline_fine_tuned/EXPERIMENT_SETUP.md) |
| 2 | `foundation_fine_tuned/` | [Foundation fine-tuning](foundation_fine_tuned/EXPERIMENT_SETUP.md) |
| 3 | `baseline_foundation_comparison/` | [Saved-result comparisons](baseline_foundation_comparison/EXPERIMENT_SETUP.md) |
| 4 | `linear_probing/` | [Clinical linear probing](linear_probing/EXPERIMENT_SETUP.md) |
| 4 | `deep_feature_factorization/` | [Deep Feature Factorization](deep_feature_factorization/EXPERIMENT_SETUP.md) |
| 5 | `concept_bottleneck/` | [Concept Bottleneck Model](concept_bottleneck/EXPERIMENT_SETUP.md) (needs `linear_probing/` results) |
| 5 | `tcav/` | [TCAV concept sensitivity](tcav/EXPERIMENT_SETUP.md) (needs `linear_probing/` results) |
| 4 | `grad_cam/` | [Grad-CAM](grad_cam/EXPERIMENT_SETUP.md) (needs the trained classification checkpoints) |
| 6 | `shap_explanations/` | [SHAP concept attributions](shap_explanations/EXPERIMENT_SETUP.md) (needs `concept_bottleneck/` results; uses `tcav/` if present) |

All tasks use the same held-out test cases. SAMUS and UltraSam use a **GT-derived single positive point** for prompted segmentation; U-Net uses no prompt.

## 5. Results and sharing

Each experiment writes into its own `results/` folder. Saved results and figures may be shared in Git; model checkpoints (`*.pt`, `*.pth`) and generated `data/`, `models/` and `third_party/` remain excluded. Shared training artifacts are available through the link in [`model_checkpoints.txt`](model_checkpoints.txt) ([Google Drive](https://drive.google.com/drive/folders/1t7xEeVpYoDp-y46guJYKeV1LooO4lkDi?usp=drive_link)).

If a notebook fails, report the failing cell, traceback, Python/PyTorch versions and the device (CUDA / MPS / CPU).
