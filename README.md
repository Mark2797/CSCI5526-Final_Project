# CSCI 5526 — Dataset & Foundation Model Setup

Run these files in order from the project root. Keep all five files together; the downloaders automatically reuse valid cached files.

## Recommended workflow

| Step | File | Purpose | How to run |
|---|---|---|---|
| 1 | `prepare_breast.py` | Download BrEaST images, masks, and clinical metadata; create `data/BrEaST/manifest.csv`. | `python prepare_breast.py` |
| 2 | `verify_breast.ipynb` | Load the manifest, visualize scans/masks, and validate labels and image integrity. | Open in Jupyter / VS Code → **Run All** |
| 3 | `prepare_models.py` | Download/cache six pretrained checkpoints under `models/`. | `python prepare_models.py` |
| 4 | `model_factory.py` | Shared loader used by other scripts; handles model architectures, weights, and model-specific dependencies. **No standalone run needed.** | Import `get_foundation_model` |
| 5 | `verify_models.ipynb` | Use the factory to instantiate each model and audit pretrained-weight compatibility. | Open in Jupyter / VS Code → **Run All** |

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

**EchoCare:** Download `echocare_encoder.pth` manually from the [official EchoCare repository](https://github.com/CAIR-HKISI/EchoCare) and place it in `models/echocare/` before model verification.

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

**Notes:** Model verification checks architecture/weight compatibility, **not** preprocessing or inference. Models retain their native interfaces, and should be adapted separately for classification or segmentation. The factory can use unrestricted checkpoint deserialization for UltraSam; use only checkpoints from sources you trust. Do not commit `data/`, `models/`, or `third_party/` to Git.
