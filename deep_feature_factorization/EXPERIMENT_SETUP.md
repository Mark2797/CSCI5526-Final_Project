# Deep Feature Factorization — Experiment Setup

**Purpose:** Discover spatial activation patterns shared across BrEaST ultrasound images using Deep Feature Factorization (DFF; [Collins et al., ECCV 2018](https://arxiv.org/abs/1806.10206)). This is an **unsupervised concept-discovery / visualization experiment**, not a new diagnosis classifier or automatic segmentation model.

## Requirements and run order

From the repository root, first complete the normal environment and checkpoint setup in `README.md`. Reuse `data/BrEaST/manifest.csv`, `stratified_split.json`, `model_factory.py`, and `image_preprocessing.py`. The six Foundation Models and the baseline checkpoints must be available locally. The notebooks use the existing project dependencies plus `scikit-learn`, `scipy`, `joblib`, and `matplotlib`.

1. Run **`training.ipynb` → Run All** to load frozen encoders, discover shared NMF factors, and cache validation/test heatmaps.
2. Run **`evaluation.ipynb` → Run All** to choose a lesion-associated factor on validation images and evaluate it on held-out test images. The evaluation notebook does **not** reload foundation models or refit NMF.
3. After results are generated, inspect `results/evaluation/` and create `analysis.md` from the actual tables and factor galleries.

## Models and split

| Family | Encoder configurations |
|---|---|
| Foundation | USFM, EchoCare, OpenUS, RadImageNet, SAMUS, UltraSam × **pretrained / fine-tuned** = 12 |
| Baseline | ResNet-50 and U-Net/ResNet-34 encoder × **ImageNet frozen / ImageNet fine-tuned / trained from scratch** = 6 |
| **Total** | **18** (no random frozen encoder) |

Uses the **existing 150/51/51 train/validation/test split**, excluding the four Normal cases. DFF fitting uses a fixed random subsample of the **training split only**, independently of labels. The validation set is used **only after factor discovery** to choose a factor that best localizes lesion masks. Test masks never participate in NMF fitting, factor choice, or tuning.

SAMUS and UltraSam provide **image-encoder features only**. DFF uses no point/box prompts (unlike the separate prompted segmentation experiment). Their fine-tuned encoder checkpoints are reused without further training.

## Method and defaults

- **Spatial layer:** `layer_4` (the deepest of four discovered intermediate encoder stages; not the globally pooled `final` embedding). To examine hierarchy, also set `LAYER_LABELS=('layer_3','layer_4')` before running.
- **DFF:** flatten the spatial feature maps from multiple training images and fit one **shared NMF basis** per rank, using `K_VALUES=(3,5)`, where **k=3 is the primary analysis** and k=5 is exploratory.
- **Input transformation:** clip negative encoder activations to zero for NMF. This is an adaptation of the original ReLU-CNN method for architectures whose intermediate outputs may be signed; the fraction clipped is recorded.
- **Compute controls:** `FIT_IMAGES=40`, `MAX_PIXELS_PER_IMAGE=192`, `MAP_SIZE=96`, seed `5526`, up to 300 NMF iterations. Both saved activation maps and original tumor masks are aligned to the same 96×96 image coordinates for spatial evaluation.
- **Lesion factor selection:** choose the factor with the highest **mean validation pixel AUROC**, independently for each model, layer, and k. Factor indices are arbitrary and not directly comparable between models.
- **Held-out metrics:** per-case pixel AUROC, within-lesion heatmap energy enrichment, and top-20%-activation localization precision/recall; case-level bootstrap confidence intervals and paired encoder comparisons. These are **not** Dice, IoU, or HD95 and must not be described as automatic segmentation metrics.

## Factor selection and heatmap scoring

**What is selected?** NMF discovers `k` shared spatial factors using **training images only**; the factors do not come with labels such as “lesion.” For each `(model, variant, layer, k)`, project the **validation** images into `k` factor heatmaps. Compare each heatmap with the radiologist's validation lesion masks, calculate its mean **per-image pixel AUROC**, and select the factor with the highest mean. **Freeze that factor choice before examining test scores**; evaluate only the selected factor on held-out test images. Factor IDs are arbitrary and may differ between models and ranks. Thus, NMF discovery is unsupervised, but identifying a *lesion-associated* factor is **validation-guided**, not fully unsupervised localization.

**How can a heatmap get an AUROC?** A factor heatmap assigns a continuous activation score to each pixel; no binary mask prediction or threshold is required. Resize both the heatmap and ground-truth mask to **96 × 96**, then, for **each image separately**, label pixels inside the lesion as positive (`1`) and background pixels as negative (`0`). `roc_auc_score(mask.ravel(), heatmap.ravel())` measures how well higher activations rank lesion pixels above background pixels (ties count as half). **0.5** is chance-level ranking; **1.0** is perfect. Average the 51 individual test-image AUROCs to produce the reported **mean test pixel AUROC**; this is *not* the AUROC obtained by pooling all pixels across patients.

**Interpretation:** A test AUROC of 0.95 means approximately 95% pairwise lesion-versus-background ranking performance *within a typical evaluated image*, averaged across cases—not 95% segmentation accuracy. Energy enrichment and top-20%-activation precision/recall provide complementary measures of heatmap concentration. None of these metrics makes DFF a segmentation model or demonstrates that the original diagnosis head uses the discovered factor.

## Run policy

`RUN_POLICY='reuse'` (default) skips complete matching `(model, variant, layer, k)` artifacts, without loading that encoder again; it refuses partial or incompatible outputs. `RUN_POLICY='retrain'` backs up existing DFF job folders and recomputes NMF. **Neither option retrains the underlying backbone.**

## Results layout

```text
deep_feature_factorization/
├── training.ipynb
├── evaluation.ipynb
├── dff_utils.py
├── EXPERIMENT_SETUP.md
└── results/                              # created by the notebooks
    ├── foundation/
    │   ├── pretrained/<model>/layer_4/k3/
    │   └── fine_tuned/<model>/layer_4/k3/
    ├── baseline/
    │   ├── frozen/<model>/layer_4/k3/
    │   └── fine_tuned/<model>/layer_4/k3/
    └── evaluation/
        ├── selected_factors_summary.csv
        ├── selected_factor_test_cases.csv
        ├── all_factor_test_metrics.csv
        ├── paired_differences.csv
        ├── test_localization_overview.png
        └── galleries/*.png
```

Each `k3/` (also `k5/`) includes `nmf.joblib`, `meta.json`, `val_maps.npz`, and `test_maps.npz`. Save the complete `results/` directory to share factors, evaluation metrics, and qualitative heatmaps. Do not unpickle `nmf.joblib` from untrusted sources.

## Interpretation limits

DFF reveals feature similarity, **not automatically the identity or causal importance of a radiologist's concept**. A validation-selected lesion factor is a post-hoc association; results cannot prove that the original diagnosis model *used* it to predict malignancy. Maps are coarse, ranks and layer depths are not perfectly equivalent across architectures, and pretraining exposure may overlap with BrEaST (notably OpenUS / UltraSam). Review both quantitative localization and qualitative galleries before making claims.
