# CSCI 5526 — Explainable Deep Learning for Breast Ultrasound Lesion Classification

**Team:** Raghav Anand, Mark Tsai, Ajitesh Parthasarathy, Siyang Tao

Can ultrasound foundation models classify breast lesions and outline tumours better than standard ImageNet models, and do they look at the same features radiologists do? This repository benchmarks six ultrasound foundation models against ImageNet baselines on the public **BrEaST** dataset, then applies seven explainability methods to their representations and decisions.

- **Data:** BrEaST (TCIA, CC BY 4.0). 252 benign/malignant lesion images, each with a radiologist tumour mask, a biopsy- or follow-up-confirmed diagnosis and BI-RADS descriptors. The four normal cases are excluded.
- **Tasks:** benign vs malignant classification, and tumour segmentation.
- **Headline results:** [`final_results/`](final_results/README.md).

## 1. Repository layout

```text
CSCI5526-Final_Project/
├── README.md, proposal.pdf, CSCI5526-Mid_report.pdf
├── requirements.txt                    pinned environment
├── stratified_split.json               THE shared 150 / 51 / 51 split (seed 5526)
├── model_checkpoints.txt               link to the shared Google Drive with trained checkpoints
│
├── prepare_breast.py   verify_breast.ipynb     data download + checks      → data/
├── dataset_analysis/                   report Table I and Figs. 1–2 from BrEaST
├── prepare_models.py   verify_models.ipynb     pretrained weights + checks → models/, third_party/
├── model_factory.py                    loads any foundation model by name (shared utility)
├── image_preprocessing.py              model-specific preprocessing (shared utility)
│
├── 1. Training and evaluation
│   ├── foundation_frozen/              frozen foundation models; creates stratified_split.json if missing
│   ├── foundation_fine_tuned/          full fine-tuning of the foundation models
│   ├── baseline_frozen/                ImageNet ResNet-50 / U-Net with frozen encoders
│   ├── baseline_fine_tuned/            ImageNet-initialised and from-scratch ResNet-50 / U-Net
│   └── baseline_foundation_comparison/ frozen vs fine-tuned foundation comparison (saved results only)
│
├── 2. Explainability
│   ├── linear_probing/                 what each layer encodes (47 clinical targets)
│   ├── deep_feature_factorization/     unsupervised spatial factors vs lesion masks
│   ├── grad_cam/                       where the classifier's malignancy evidence lies
│   ├── concept_bottleneck/             diagnosis through 9 BI-RADS concepts; concept agreement
│   ├── tcav/                           do concept directions push toward malignant?
│   └── shap_explanations/              per-patient concept attributions of the CBM
│
└── 3. Synthesis
    └── final_results/                  8-configuration controlled comparison, figures for the report
```

Every experiment folder follows the same layout: one or more notebooks, `EXPERIMENT_SETUP.md` (method), `analysis.md` (results and interpretation; the training folders have none yet) and a `results/` folder. `data/`, `models/`, `third_party/` and all checkpoints (`*.pt`, `*.pth`) are generated locally and are not tracked by Git.

## 2. What each experiment does

### Models

| Task | Ultrasound foundation models | ImageNet baselines |
|---|---|---|
| Classification | USFM (ViT), EchoCare (Swin), OpenUS (V-Mamba), RadImageNet (ResNet-50, radiology pretraining) | ResNet-50 |
| Segmentation | SAMUS, UltraSam (SAM-based; one GT-derived point prompt) | U-Net / ResNet-34 (no prompt) |

Each model is evaluated **frozen** and **fine-tuned**. The baselines are also trained from scratch. This gives 18 encoder configurations, which are used by the representation analyses.

### Training and evaluation

| Folder | Purpose | Main outputs |
|---|---|---|
| `foundation_frozen/` | Linear probe on frozen features (classification); zero-shot prompted segmentation | test predictions, AUROC / Dice, `test_results_summary.csv` |
| `foundation_fine_tuned/` | Full fine-tuning; SAMUS and UltraSam with point prompts | `best.pt` (Drive), test predictions and metrics |
| `baseline_frozen/` | Frozen ImageNet encoder + trained head / decoder | predictions, per-case segmentation metrics |
| `baseline_fine_tuned/` | ImageNet fine-tuning and from-scratch training | predictions, per-case segmentation metrics |
| `baseline_foundation_comparison/` | Paired frozen vs fine-tuned comparison of the foundation models | comparison tables, bootstrap CIs |

### Explainability (proposal methods)

| # | Method | Folder | Question | Configurations |
|---|---|---|---|---|
| 1 | Grad-CAM | `grad_cam/` | Is the classifier's malignancy evidence on the lesion? | 7 CNN / Swin classifiers |
| 2 | Transformer explainability | — | Same question for ViTs | not included in the final repository |
| 3 | Deep Feature Factorization | `deep_feature_factorization/` | Do shared encoder factors localise lesions? | 18 |
| 4 | Linear probing | `linear_probing/` | Which clinical labels are linearly decodable, and at which layer? | 18 |
| 5 | Feature agreement | `concept_bottleneck/` | Do predicted BI-RADS concepts agree with the radiologist (Cohen's κ)? | 11 classifiers |
| 6 | TCAV | `tcav/` | Do concept directions align with the malignancy direction (incl. deconfounded CAVs)? | 18 |
| 7 | SHAP | `shap_explanations/` | How much does each concept contribute to one patient's diagnosis? | 11 |
| 8 | Concept Bottleneck Model | `concept_bottleneck/` | Diagnose only through concepts; can correcting a concept fix the diagnosis? | 11 |

### Synthesis

`final_results/` selects one classification pair (ResNet-50 vs EchoCare) and one segmentation pair (U-Net vs SAMUS), each frozen and fine-tuned. It compares them in a controlled 2 × 2 design, so every comparison changes only the pretraining data or only the training regime, across performance and all explainability metrics. Models with BrEaST pretraining exposure (OpenUS, UltraSam) or the USFM pooling bug are excluded there. See [`final_results/README.md`](final_results/README.md).

## 3. Setup

### Python environment

Use **Python 3.12** and select the same environment as your Jupyter kernel.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # macOS / Linux
python -m pip install -r requirements.txt
```

**Windows (PowerShell):**
- Activate with `.venv\Scripts\Activate.ps1`.
- `requirements.txt` was frozen on macOS. Skip the local `mmcv` path and the OpenMMLab download tools (`openxlab`, `opendatalab`, `openmim`), which pin an old `requests` that conflicts with Jupyter. `prepare_models.py` installs the OpenMMLab packages itself; only UltraSam needs them.

**CUDA:** install matching `torch` / `torchvision` wheels from the [PyTorch installer](https://pytorch.org/get-started/locally/) first.

### Prepare and verify (from the repository root)

1. `python prepare_breast.py` — download/cache BrEaST and create `data/BrEaST/manifest.csv`.
2. `verify_breast.ipynb` — verify images, masks and clinical metadata.
   - To reproduce Table I and Figs. 1–2, run [dataset_analysis.ipynb](dataset_analysis/dataset_analysis.ipynb). See [setup](dataset_analysis/EXPERIMENT_SETUP.md) and [results](dataset_analysis/analysis.md). This step does not require model weights.
3. `python prepare_models.py` — download/cache pretrained weights into `models/`.
4. Add `models/echocare/echocare_encoder.pth` manually from the [official EchoCare repository](https://github.com/CAIR-HKISI/EchoCare).
5. `verify_models.ipynb` — verify architectures and checkpoint loading.
6. To reuse trained models instead of retraining, download the checkpoints from the Drive link in [`model_checkpoints.txt`](model_checkpoints.txt) and place them at the same relative paths.

## 4. Run order and dependencies

Run each notebook with **Restart Kernel → Run All**. Each `EXPERIMENT_SETUP.md` lists its exact inputs and outputs.

| Order | Folder | Needs |
|---|---|---|
| 1 | `foundation_frozen/` | data, pretrained weights (creates the split if missing) |
| 2 | `baseline_frozen/`, `baseline_fine_tuned/`, `foundation_fine_tuned/` | split, data, weights |
| 3 | `baseline_foundation_comparison/` | step 1 and `foundation_fine_tuned/` results |
| 4 | `linear_probing/`, `deep_feature_factorization/` | all trained checkpoints from steps 1–2 |
| 4 | `grad_cam/` | trained classification checkpoints from steps 1–2 |
| 5 | `concept_bottleneck/`, `tcav/` | `linear_probing/results/` (saved features; CPU only) |
| 6 | `shap_explanations/` | `concept_bottleneck/results/` (uses `tcav/` if present) |
| 7 | `final_results/` | saved results of all experiments above |

```text
data + split ─► training folders ─► checkpoints ─┬─► linear_probing ─┬─► concept_bottleneck ─► shap_explanations
                                                 │                   └─► tcav ─────────────────┘
                                                 ├─► deep_feature_factorization
                                                 └─► grad_cam
                                       all results ─► final_results
```

The explainability experiments from step 5 onward read saved features and predictions, so they need **no GPU and no checkpoints**.

## 5. Project coordination

### Shared conventions (do not change without telling the team)

- **One split:** every experiment reads `stratified_split.json`. Never create an independent split; notebooks check the split fingerprint.
- **Test data is used once:** model selection, thresholds, regularisation and layer choice use train + validation only (cross-validation where needed). The 51 test cases are only for final evaluation.
- **Seed `5526`** everywhere, including bootstrap resampling.
- **Shared utilities:** load models through `model_factory.py` and preprocess through `image_preprocessing.py`. Score lesion heatmaps with `deep_feature_factorization/dff_utils.localization_scores` on a 96 × 96 grid, so DFF, Grad-CAM and later maps are directly comparable.
- **Result keys:** shared tables identify a configuration by `variant` (`pretrained` / `frozen` / `fine_tuned`) and `model` (e.g. `echocare`, `resnet50_imagenet`). Downstream notebooks join on these two columns.
- **Run policy:** notebooks default to `RUN_POLICY = 'reuse'` and skip finished, compatible runs; `'retrain'` / `'recompute'` regenerates them deliberately.

### Adding an experiment

1. Create a folder with a notebook, `EXPERIMENT_SETUP.md` and `results/`.
2. Read inputs from other folders' saved `results/` rather than recomputing them.
3. Write `analysis.md` from the actual saved results.
4. Add a row to the run-order table above.

### Sharing work with Git

- Run `git pull` before starting work. Shut down Jupyter kernels first: on Windows, an open kernel can block Git from updating its folder.
- Commit results and figures, never checkpoints or generated data (`.gitignore` covers `*.pt`, `*.pth`, `data/`, `models/`, `third_party/`).
- Do not commit local-only files such as `req-win.txt` or `__pycache__/`.
- Commit messages follow `type(scope): summary`, e.g. `feat(explainability): add TCAV concept sensitivity analysis`.
- **Windows line endings:** if `git status` lists files you did not edit, check with `git diff --ignore-cr-at-eol --stat`. If that is empty, the changes are line endings only; discard them with `git checkout -- <paths>`.
- Trained checkpoints are shared through the Google Drive in `model_checkpoints.txt`, at the same relative paths as in the repository.

## 6. Known issues and caveats

- **USFM pooling bug:** USFM's project classifiers average the 768 channels of each token (197-d features) instead of averaging the tokens. Results using these classifiers are flagged `*`. Linear probing, TCAV and DFF use correctly pooled 768-d features.
- **Possible pretraining exposure:** UltraSam's US-43d includes all 252 BrEaST images, and OpenUS lists BrEaST in its pretraining data. Their scores may be optimistic.
- **Prompted segmentation:** SAMUS and UltraSam receive one positive point derived from the ground-truth mask. They measure delineation given the lesion location, not automatic detection.
- **Small test set:** with 51 test cases, most differences between models are within the bootstrap confidence intervals.

If a notebook fails, report the failing cell, the traceback, your Python/PyTorch versions and the device (CUDA / MPS / CPU).