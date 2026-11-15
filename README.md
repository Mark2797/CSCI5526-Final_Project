# CSCI 5526 — BrEaST Project Setup

This README is a **setup and environment check** for team members. Run the steps below from the repository root, in order. If dataset validation, model loading, and `foundation_frozen` all run successfully, your environment is ready for the project's existing **frozen foundation-model evaluation** workflow. This does not guarantee that full fine-tuning works on the same hardware.

## 1. Set up Python

Use Python 3.12 and **one** environment manager. For example, with `venv` and pip:

```bash
python3.12 -m venv .venv
source .venv/bin/activate                 # macOS / Linux
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead. Alternatively, create and activate a Conda environment or use `uv`, then install `requirements.txt` into that environment. In VS Code / Jupyter, select the **same Python environment** as your notebook kernel.

For NVIDIA CUDA, install a compatible GPU build of `torch` and `torchvision` using the [official PyTorch installer](https://pytorch.org/get-started/locally/). Check the device PyTorch can access:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available())"
```

The model factory may download upstream source code and install extra model-specific packages when models are first loaded. Some dependencies, especially OpenMMLab / native CUDA extensions, are platform-dependent.

## 2. Run the environment check

| Order | Run | What it verifies |
|---|---|---|
| 1 | `python prepare_breast.py` | Download/cache BrEaST and generate `data/BrEaST/manifest.csv`. |
| 2 | `verify_breast.ipynb` → **Run All** | Confirm images, masks, labels, and clinical metadata can be loaded. |
| 3 | `python prepare_models.py` | Download/cache available pretrained model checkpoints in `models/`. |
| 4 | **Manually add EchoCare checkpoint** (below) | Complete the one model download that is not automatic. |
| 5 | `verify_models.ipynb` → **Run All** | Instantiate architectures and check checkpoint/weight compatibility. |
| 6 | `foundation_frozen/foundation_frozen.ipynb` → **Run All** | Test frozen-model feature extraction, linear probes, and prompted segmentation end to end. |

**EchoCare:** Download `echocare_encoder.pth` from the pretrained-weights link in the [official EchoCare repository](https://github.com/CAIR-HKISI/EchoCare). Place it at:

```text
models/echocare/echocare_encoder.pth
```

The scripts reuse valid cached downloads, so you generally do not need to download the dataset or checkpoints again. Model verification may be slow on the first run because upstream dependencies must be installed. Use only trusted model checkpoints; some upstream loading paths may deserialize Python objects.

`model_factory.py` and `image_preprocessing.py` are shared **imported utilities**, not separate setup commands. The six supported models are `usfm`, `echocare`, `openus`, `radimagenet`, `samus`, and `ultrasam`.

## 3. Shared dataset split (all experiments)

All experiments must use the **one canonical split** in the project root:

```text
stratified_split.json
```

It contains case IDs for `train`, `val`, and `test` (150 / 51 / 51 cases), stratified by benign/malignant diagnosis with seed `5526`. The four normal cases are excluded. `foundation_frozen.ipynb` loads this file; if it does not exist on the first run, the notebook creates it. **Commit and reuse the generated JSON so every team member uses the same cases. Do not regenerate independent splits.**

Other notebooks should read the root file, for example:

```python
import json

# ROOT is the repository root, resolved by the notebook.
splits = json.loads((ROOT / "stratified_split.json").read_text())
train_ids, val_ids, test_ids = (splits[k] for k in ("train", "val", "test"))
```

Use **train** for fitting, **validation** for model / hyperparameter selection, and **test** only for held-out evaluation. Do not fit or tune on test cases.

## 4. Training notebooks (after setup)

After completing the environment check, each team member can run the experiments below to generate their **own local checkpoints, predictions, and metrics**. Run notebooks with the same Python environment and the same root `stratified_split.json`. You do not need to run these notebooks merely to verify the environment.

| Group | Notebook | Models / training mode |
|---|---|---|
| **Baseline · Frozen** | `baseline_frozen/classification_baseline_frozen.ipynb` | ResNet-50 with frozen ImageNet encoder; train a linear classification head. |
| **Baseline · Frozen** | `baseline_frozen/segmentation_baseline_frozen.ipynb` | U-Net / ResNet-34 with frozen ImageNet encoder; train decoder and segmentation head. **Not** a linear probe. |
| **Baseline · Fine-tuned** | `baseline_fine_tuned/classification_baseline_fine_tuned.ipynb` | ResNet-50: full fine-tuning from ImageNet weights, or full training from random initialization. |
| **Baseline · Fine-tuned** | `baseline_fine_tuned/segmentation_baseline_fine_tuned.ipynb` | U-Net / ResNet-34: full fine-tuning with ImageNet encoder, or full training from scratch. |
| **Foundation · Frozen** | `foundation_frozen/foundation_frozen.ipynb` | USFM, EchoCare, OpenUS, RadImageNet: frozen encoders + linear probes; SAMUS and UltraSam: oracle single-positive-point segmentation. Also the final environment check above. |
| **Foundation · Fine-tuned** | `foundation_fine_tuned/classification_fine_tuned.ipynb` | Full fine-tuning: USFM, EchoCare, OpenUS, RadImageNet. |
| **Foundation · Fine-tuned** | `foundation_fine_tuned/samus_fine_tuned.ipynb` | Full fine-tuning: SAMUS segmentation. |
| **Foundation · Fine-tuned** | `foundation_fine_tuned/ultrasam_fine_tuned.ipynb` | Full fine-tuning: UltraSam segmentation using oracle single-positive-point prompts; includes a training preflight check. |

For clinical label probing across the 12 foundation and 6 baseline encoder configurations, run `linear_probing/training.ipynb` followed by `linear_probing/evaluation.ipynb` (target-specific CV, fixed held-out test; saved probes are reused).

For frozen vs. fine-tuned **foundation-model** comparisons, run `baseline_foundation_comparison/classification_comparison.ipynb` or `baseline_foundation_comparison/segmentation_comparison.ipynb` (AUROC/AUPRC and Dice/IoU/HD95, respectively). These use saved results; no retraining is needed.

**Shared training artifacts:** Team artifacts may be exchanged via [Google Drive](https://drive.google.com/drive/folders/1t7xEeVpYoDp-y46guJYKeV1LooO4lkDi?usp=drive_link) (also in [`model_checkpoints.txt`](model_checkpoints.txt)). Verify the saved split fingerprint and oracle-point protocol before reusing segmentation results.

**Consistency checklist:** Keep the canonical `stratified_split.json` unchanged; fit on `train`, select checkpoints and hyperparameters on `val`, and report final performance only on `test`. Use the same evaluation definitions and clearly label frozen vs. fine-tuned methods. For segmentation, **SAMUS and UltraSam both use the same GT-derived single positive point** for segmentation (oracle prompts, not automatic localization); U-Net baselines are automatic mask predictors. Cross-model scores should be interpreted with that distinction. OpenUS and UltraSam also have potential BrEaST pretraining overlap, which must be disclosed when interpreting comparisons.

Each experiment saves checkpoints, predictions, and metrics under its own `results/` directory. Generated `data/`, `models/`, `third_party/` and large checkpoint weights should remain outside Git; evaluation metrics and figures in `results/` may be committed. **Commit the root `stratified_split.json`**, shared source code, and notebook configurations; teammates can share generated results separately.

## 5. Run policy (`RUN_POLICY`)

The **foundation-model notebooks** use `RUN_POLICY="reuse"` by default. This runs missing experiments, skips completed ones, and stops on partial or incompatible results to prevent accidental overwrites.

| Notebook | To run again from scratch |
|---|---|
| `foundation_frozen/foundation_frozen.ipynb` | Set `RUN_POLICY="recompute"` to rerun evaluations and overwrite results. |
| `foundation_fine_tuned/*.ipynb` | Set `RUN_POLICY="retrain"` to train again from pretrained weights (not resume training); previous results are archived or kept in a separate run. |

Set the policy in the notebook configuration cell, then **Restart Kernel → Run All**. For normal first runs and reruns, leave it as `"reuse"`.

## 6. Troubleshooting

If a step fails, share the failing cell/command, full traceback, Python/PyTorch versions, and whether your machine uses CUDA, Apple MPS, or CPU. Passing frozen evaluation does **not** guarantee that full fine-tuning/backward works on the same machine.
