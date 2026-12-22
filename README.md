# CSCI 5526 — Explainable breast ultrasound classification and segmentation

**Team:** Raghav Anand, Mark Tsai, Ajitesh Parthasarathy, Siyang Tao

What do breast ultrasound models learn about lesions? We tested how well models classify lesions and outline tumours, then asked whether their features capture the location, shape and margins that radiologists describe.

[Final poster (PDF)](poster/CSCI_ML4H_Poster_Group_6_new.pdf) · [Presentation and Q&A](final_results/README-story.md) · [Results and figures](final_results/README.md) · [Study workflow](BrEaST%20Breast%20Ultrasound%20Study%20Workflow.png)

- **Data:** BrEaST (TCIA, CC BY 4.0). 252 benign/malignant lesion images, each with a radiologist tumour mask, a biopsy- or follow-up-confirmed diagnosis and BI-RADS descriptors. The four normal cases are excluded.
- **Tasks:** benign vs malignant classification, and tumour segmentation.
- **Study design:** The full benchmark covers 18 configurations. The final analysis focuses on ResNet-50 and EchoCare for classification and U-Net and SAMUS for segmentation, each frozen and fine-tuned.

## Key findings

On the **51 held-out cases**, fine-tuning improved mean Dice for both segmentation models. None of the four classification AUROC differences had a paired 95% confidence interval that excluded zero.

| Task | Model | Frozen | Fine-tuned |
|---|---|---:|---:|
| Classification (AUROC) | ResNet-50 | 0.806 | 0.855 |
| Classification (AUROC) | EchoCare | 0.829 | 0.755 |
| Segmentation (Dice) | U-Net | 0.706 | 0.802 |
| Segmentation (Dice) | SAMUS | 0.732 | 0.862 |

SAMUS received a point inside the reference mask. U-Net had to locate the lesion unaided. Architecture and training budgets also differ across families, so these results cannot isolate the effect of ultrasound pretraining.

- **Lesion location.** For frozen classifiers, EchoCare scored higher on Grad-CAM localization, while ResNet-50 scored higher on deep feature factorization (DFF). A simple map favouring the image centre outscored both methods for both classifiers.
- **Shape and agreement.** Linear probes distinguished irregular from round or oval lesions in all eight configurations (AUROC 0.74–0.88). Across the four classifier configurations, mean agreement between predicted and radiologist labels for nine BI-RADS traits was limited (Cohen’s κ 0.19–0.35).
- **Concept alignment.** In all eight configurations, halo and indistinct margin aligned positively with a separate malignancy probe fitted to each encoder’s features.

See the [summary table](final_results/results/final_summary.csv) and [paired comparisons](final_results/results/comparisons_performance.csv) for the underlying estimates.

## 1. Repository layout

```text
CSCI5526-Final_Project/
├── README.md, proposal.pdf, CSCI5526-Mid_report.pdf
├── poster/                             final poster PDF and PowerPoint files
├── BrEaST Breast Ultrasound Study Workflow.png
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
│   ├── tcav/                           concept alignment with a separate malignancy probe
│   └── shap_explanations/              per-patient concept attributions of the CBM
│
└── 3. Synthesis
    └── final_results/                  eight configurations, figures and summary tables
        ├── README.md                   results and limitations
        └── README-story.md             five-minute talk and Q&A
```

Experiment folders contain notebooks and saved outputs under `results/`. See each folder’s `EXPERIMENT_SETUP.md` for methods and `analysis.md` where available for interpretation. Data, downloaded models, third-party code and checkpoints are generated locally.

## 2. What each experiment does

### Models

| Task | Pretrained comparison models | ImageNet baselines |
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
| 6 | TCAV | `tcav/` | How closely do trait directions align with a separately fitted malignancy probe, before and after balancing by diagnosis? | 18 |
| 7 | SHAP | `shap_explanations/` | How much does each concept contribute to one patient's diagnosis? | 11 |
| 8 | Concept Bottleneck Model | `concept_bottleneck/` | Diagnose only through concepts; can correcting a concept fix the diagnosis? | 11 |

### Synthesis

[Final results](final_results/README.md) compares frozen and fine-tuned versions within each model and pairs the two model families within each training regime. The analysis excludes OpenUS and UltraSam because of possible BrEaST exposure and USFM because of the pooling issue described below. Frozen U-Net still trains its decoder, while frozen SAMUS receives no BrEaST training.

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
