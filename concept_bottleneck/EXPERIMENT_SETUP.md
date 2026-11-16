# Concept Bottleneck Model — Experiment Setup

**Task:** Diagnose benign vs. malignant **only through radiologist BI-RADS concepts**, so every prediction is explained by the concepts and a reader can correct a wrong concept and see the diagnosis change. This is a **sequential concept bottleneck model (CBM)** built on frozen encoder features; no encoder is loaded or trained.

```text
image ─► frozen encoder ─► features ─► [concept stage] ─► 9 concept probabilities ─► [diagnosis stage] ─► P(malignant)
          (already saved by linear_probing/)    logistic regression per concept          logistic regression on concepts only
```

## Requirements and run order

- `linear_probing/` must be complete: this experiment reads its `results/targets.csv`, `targets_metadata.json`, and each configuration's `features.npz` and `cv_metrics.csv`. No dataset download, GPU or model checkpoint is needed.
- Optional: `data/BrEaST/manifest.csv` lets the patient-explanation figure show the ultrasound image.

1. Run **`training.ipynb` → Run All** (about a minute on CPU).
2. Run **`evaluation.ipynb` → Run All**.

## Configurations

| Family | Encoders |
|---|---|
| Foundation | USFM, EchoCare, OpenUS, RadImageNet × pretrained / fine-tuned = 8 |
| Baseline | ResNet-50 ImageNet frozen, ResNet-50 ImageNet fine-tuned, ResNet-50 trained from scratch = 3 |
| **Total** | **11** |

SAMUS, UltraSam and U-Net are segmentation encoders and are not included.

## Concepts (the bottleneck)

Irregular shape, margin not circumscribed, indistinct margin, spiculated margin, microlobulated margin, hypoechoic, posterior shadowing, posterior enhancement, halo. Every lesion case has all nine labels. Calcifications and skin thickening (3 test positives each) and angular margin (5) are excluded as too rare to train or test.

## Protocol

- Uses the canonical root `stratified_split.json`. Only the 201 **train + validation** cases are used for fitting or selection; the 51 **test** cases are evaluated once in `evaluation.ipynb`.
- **Concept stage:** each concept probe (standardized features + class-balanced logistic regression) reuses the layer and `C` that linear probing selected by cross-validation on train + validation.
- **Out-of-fold stacking:** one 5-fold split of train + validation (stratified on malignancy, seed 5526) is shared by every concept and configuration. The diagnosis stage is trained on out-of-fold concept probabilities, so it never learns from concept predictions made by a probe that saw the same case.
- **Diagnosis stage:** class-balanced logistic regression on the nine raw probabilities; `C ∈ {0.01, 0.1, 1, 10}` chosen by cross-validated AUROC; threshold by Youden's J on out-of-fold predictions. Weights are malignancy log-odds per concept (absent → present).
- **Black-box comparator:** linear probing's malignancy probe on the same features (its CV-selected layer).
- `RUN_POLICY = "reuse"` (default) skips configurations whose saved hash matches the current inputs; `"retrain"` backs them up and refits.

## Evaluation

| Analysis | Output |
|---|---|
| Concept agreement with the radiologist (Cohen's κ, AUROC, sensitivity, specificity; stratified bootstrap CI) | `concept_agreement.csv`, `01_concept_agreement_bars.png`, `02_concept_kappa_heatmap.png` |
| Diagnosis from concepts vs. black-box probe (paired bootstrap ΔAUROC) | `diagnosis_comparison.csv`, `03_diagnosis_auroc.png` |
| Intervention: replace the *k* least-certain concepts with radiologist labels | `intervention_curve.csv`, `intervention_flips.csv`, `04_intervention_curves.png` |
| Explanations: concept weights and two fixed patient examples | `diagnosis_weights.csv`, `05_diagnosis_weights.png`, `06_patient_explanations.png` |

## Results layout

```text
concept_bottleneck/results/
├── <foundation|baseline>/<variant>/<model>/
│   ├── cbm.joblib          concept probes + diagnosis model (locally generated; do not load untrusted copies)
│   ├── predictions.csv     out-of-fold (train+val) and test concept / malignancy probabilities with labels
│   └── metadata.json       layers, C, thresholds, weights, input hashes (written last)
└── evaluation/
    ├── *.csv
    └── figures/*.png
```

## Interpretation limits

- Fine-tuned encoders were trained on the training cases, so their **cross-validated** scores are optimistic; compare configurations on the held-out test results.
- The fine-tuned USFM encoder was trained with the 197-d pooling bug; its row is flagged until it is re-run.
- A sequential CBM on frozen features is not an end-to-end trained CBM, and radiologist concept labels are themselves subjective.
