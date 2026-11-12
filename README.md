# CSCI 5526 — BrEaST Dataset and Model Evaluation

Follow the workflow from the project root. Keep the scripts and notebooks together; the downloaders automatically reuse valid cached files.

## Recommended workflow

| Step | File | Purpose | How to run |
|---|---|---|---|
| 1 | `prepare_breast.py` | Download BrEaST images, masks, and clinical metadata; create `data/BrEaST/manifest.csv`. | `python prepare_breast.py` |
| 2 | `verify_breast.ipynb` | Load the manifest, visualize scans/masks, and validate labels and image integrity. | Open in Jupyter / VS Code → **Run All** |
| 3 | `prepare_models.py` | Download/cache available pretrained checkpoints under `models/`. EchoCare requires manual download. | `python prepare_models.py` |
| 4 | **EchoCare checkpoint (manual)** | Obtain `echocare_encoder.pth` from the [official EchoCare repository](https://github.com/CAIR-HKISI/EchoCare) via its pretrained-weights link. Save it to `models/echocare/echocare_encoder.pth`. | Download and place the file before verification. |
| 5 | `model_factory.py` | Shared loader used by other scripts; handles model architectures, weights, and model-specific dependencies. **No standalone run needed.** | Import `get_foundation_model` |
| 6 | `verify_models.ipynb` | Use the factory to instantiate each model and audit pretrained-weight compatibility. | Open in Jupyter / VS Code → **Run All** |
| 7 | `image_preprocessing.py` | Shared model-specific image, mask, and prompt preprocessing. **No standalone run needed.** | Import `preprocess_image` |
| 8 | `test_foundation/test_foundation.ipynb` | Confirm end-to-end performance with a stratified held-out test split; train linear classification heads on frozen encoders and evaluate prompted segmentation. | Open in Jupyter / VS Code → **Run All** |
| 9 | `baseline/classification_baselines.ipynb` and `baseline/segmentation_baselines.ipynb` | Train supervised ResNet-50 classification and U-Net segmentation baselines from scratch and with ImageNet initialization, using the saved split. | Run both notebooks; results go to `baseline/results/`. |
| 10 | `baseline_foundation_comparison/classification_comparison.ipynb` and `baseline_foundation_comparison/segmentation_comparison.ipynb` | Compare the saved held-out predictions and metrics across supervised baselines and foundation models; check consistent test IDs. | Run both after steps 8–9; results go to `baseline_foundation_comparison/results/`. |

## Initial setup

Install the project dependencies from `requirements.txt` using **pip**, **uv**, or **Conda**. Choose **one** environment method; you do not need all three.

### Option 1 — Python `venv` + pip

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
python -m pip install -r requirements.txt
```

`python -m` means "run a Python module": `python -m venv` creates a virtual environment using Python's built-in `venv` module, while `python -m pip` runs the `pip` installed for that Python interpreter. This helps avoid accidentally installing packages into another Python environment.

### Option 2 — uv

```bash
uv venv .venv
source .venv/bin/activate        # macOS / Linux
uv pip install -r requirements.txt
```

`uv venv` is **uv's alternative** to `python -m venv`; both create a Python virtual environment. **Activate the environment for uv too**, especially before running Python scripts or Jupyter. `uv pip` can find `.venv` without activation, but activation ensures your `python` command uses the same environment.

**Windows activation (pip or uv):** Replace `source .venv/bin/activate` with the command for your shell:

```powershell
.venv\Scripts\Activate.ps1       # PowerShell
```

```bat
.venv\Scripts\activate.bat       # Command Prompt (cmd)
```

### Option 3 — Conda / Anaconda

```bash
conda create -n csci5526 python=3.12 pip -y
conda activate csci5526
python -m pip install -r requirements.txt
```

Run these commands in a terminal where `conda` is available (such as Anaconda Prompt on Windows). Conda manages the environment; pip installs the project's Python packages into that activated environment.

### NVIDIA GPUs (optional)

If you need a different **CUDA-enabled PyTorch** build than the one installed by `requirements.txt`, first install the project's requirements, then follow the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) to install compatible **`torch` and `torchvision`** versions into your **active environment**. The selector provides the appropriate command; use `uv pip install ...` instead of `pip install ...` if using uv.

Check your active environment and CUDA availability:

```bash
python -c "import sys, torch; print(sys.executable); print('CUDA available:', torch.cuda.is_available())"
```

A CUDA-enabled PyTorch installation does not itself install OpenUS's optional compiled acceleration extensions. Ensure your selected PyTorch/CUDA versions are compatible with any native extensions built for the project.

The model factory may install missing model-specific dependencies and clone upstream code into `third_party/` when a model is first loaded. Some native dependencies require platform-specific build tools.

## Reuse in experiments

```python
from prepare_breast import prepare_breast_dataset, load_breast_records
from model_factory import get_foundation_model

prepare_breast_dataset()           # Reuse cached dataset if ready
records = load_breast_records()    # Images, masks, labels, metadata
model = get_foundation_model("usfm", device="auto")
```

Available model names: `usfm`, `echocare`, `openus`, `radimagenet`, `samus`, `ultrasam`.

**Notes:** `verify_models.ipynb` checks architecture/weight compatibility; `test_foundation/test_foundation.ipynb` checks actual inference and saves its evaluation outputs under `test_foundation/results/`. Classification uses frozen encoders with trained linear heads; segmentation uses ground-truth-derived prompts, so these results are not automatic lesion detection. Models retain their native interfaces, and should be adapted separately for classification or segmentation. The factory can use unrestricted checkpoint deserialization for UltraSam; use only checkpoints from sources you trust. Do not commit `data/`, `models/`, or `third_party/` to Git.

## Generated results directories

- `test_foundation/results/` — foundation-model inference checks, linear-probe predictions, prompted segmentation metrics (including HD95), checkpoints, and the shared stratified split.
- `baseline/results/` — supervised ResNet-50 and U-Net training outputs, including a verified copy of the shared split.
- `baseline_foundation_comparison/results/` — comparison tables and plots that reuse saved predictions from both workflows.

When reorganizing an existing checkout, **move `results/test_models/` to `test_foundation/results/`** and `test_models.ipynb` to `test_foundation/test_foundation.ipynb`. Do not delete the saved predictions or split: the baseline and comparison notebooks reuse them.

Add `test_foundation/results/` to `.gitignore` if generated checkpoints and prediction files should remain local. The old `results/` ignore rule will not automatically cover this new location.

## Model evaluation methodology

Run `test_foundation/test_foundation.ipynb` after dataset and checkpoint verification to confirm **end-to-end inference and baseline performance**. It uses `model_factory.py` to load pretrained weights and `image_preprocessing.py` for model-specific resizing and normalization.

### Dataset split

- **252 labeled lesion cases** (154 benign, 98 malignant); exclude the four normal cases from binary classification and lesion segmentation.
- One reproducible **60% train / 20% validation / 20% held-out test** split, stratified by diagnosis at the **case-ID level** (`seed=5526`). All six models use the same saved split: `test_foundation/results/stratified_split.json`.
- Classification test cases are not used to fit the head, feature scaler, or choose hyperparameters.

### Adaptation for each model

| Model | Task | Input preprocessing | Adaptation / evaluation |
|---|---|---|---|
| USFM | Classification | 224×224; ImageNet normalization | Frozen BEiT encoder → pooled features → linear head |
| EchoCare | Classification | 256×256; RGB [0, 1] | Frozen Swin encoder → pool final feature map → linear head |
| OpenUS | Classification | 224×224; ImageNet normalization | Frozen V-Mamba teacher → CLS token features → linear head |
| RadImageNet | Classification | 224×224; ImageNet normalization | Frozen ResNet-50 trunk → pooled features → linear head |
| SAMUS | Segmentation | 256×256; RGB [0, 1] | No training; pretrained decoder with an oracle positive-point prompt |
| UltraSam | Segmentation | Aspect-preserving resize/pad to 1024; model-specific normalization | No training; pretrained decoder with an oracle bounding-box prompt |

**Classification (linear probing):** Extract features without gradient updates. Fit a `StandardScaler` and class-balanced logistic-regression head on training cases; select regularization `C ∈ {0.01, 0.1, 1, 10}` using **validation AUROC**. Refit the scaler and head on train + validation, then evaluate the untouched test set at a **0.5 probability threshold**. Report **accuracy, balanced accuracy, precision, recall/sensitivity, specificity, F1, AUROC, and AUPRC**.

**Segmentation (zero-shot prompted):** Use the **held-out test images** without fine-tuning. Derive a tight lesion box from each ground-truth tumor mask; give SAMUS a point inside the lesion and UltraSam the bounding box. Restore predicted masks to original image dimensions and report **mean Dice, IoU, mask precision, mask recall, and symmetric HD95** across cases. HD95 is recorded in pixels and as a **percentage of the original image diagonal** (lower is better; not millimeters). For an empty predicted mask, HD95 uses the image diagonal as a failure penalty, matching the supervised U-Net notebooks. These are *oracle-prompt* results, **not automatic lesion detection**; point and box prompts are not directly equivalent.

**Outputs:** `test_foundation/results/` stores the split, per-case test predictions/segmentation metrics, summary CSV/JSON, and `checkpoints/<model>_baseline.pt`. By default, checkpoints include the frozen pretrained weights; classification checkpoints also include the fitted linear head and feature-scaling parameters. Files can be large.

**Interpretation:** OpenUS and UltraSam have **potential prior BrEaST exposure** in their published training-data collections, so a local held-out split alone does not establish independence from foundation-model pretraining. A successful weight-loading check in `verify_models.ipynb` is not a substitute for the inference checks in `test_foundation/test_foundation.ipynb`.


### Supervised baselines and comparisons

- **Supervised baselines:** Both `baseline/` notebooks train full models with random and ImageNet-pretrained initialization using the shared case-level split, selecting checkpoints on validation data and evaluating the held-out test set once. The ResNet-50 experiment reports classification and clinical metrics; the U-Net experiment reports automatic segmentation metrics.
- **Cross-model comparison:** The two notebooks under `baseline_foundation_comparison/` reuse saved per-case predictions and metrics without retraining. They verify matching test cases and produce comparison tables, figures, and case-level bootstrap intervals.
- **Four-model boundary comparison:** `segmentation_comparison.ipynb` plots normalized HD95 for both U-Nets, SAMUS, and UltraSam using the same original-resolution distance definition. The comparison requires updated `samus_test_masks_metrics.csv` and `ultrasam_test_masks_metrics.csv` from `test_foundation.ipynb`. It does not calculate HD95 from Dice/IoU.
- **Interpretation:** U-Net is automatic; SAMUS uses an oracle foreground point, while UltraSam uses an oracle bounding box and may have prior BrEaST exposure. Their scores are displayed together, **not** as equivalent prompt-free performance.
