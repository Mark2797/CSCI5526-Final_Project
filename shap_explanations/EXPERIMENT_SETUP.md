# SHAP — Experiment Setup

**Task:** For every held-out patient, split the concept bottleneck model's malignancy prediction into one contribution per radiologist BI-RADS concept, so that the contributions add up exactly to the prediction. This is a **post-hoc explanation experiment**: no encoder or classifier is loaded, trained or tuned.

```text
saved CBM (concept_bottleneck/) ─► 9 predicted concept probabilities ─► diagnosis stage w·x + b ─► P(malignant)
                                         │                                    │
     train+val out-of-fold concepts ─────┴─► background ("average patient") ──┴─► exact Shapley values φ_j
                                                                                  Σ φ_j = f(patient) − E[f]
```

## Requirements and run

- `concept_bottleneck/` must be complete (`training.ipynb`). This experiment reads each configuration's `metadata.json` (diagnosis weights, intercept, threshold) and `predictions.csv` (concept probabilities and radiologist labels), and checks that they reproduce the saved test predictions.
- Optional: `tcav/results/tcav_scores.csv` for the cross-method comparison, and `data/BrEaST/manifest.csv` to show the ultrasound image in the patient figure.
- No dataset download, checkpoint, GPU or `shap` package is needed; uses `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`.
- Run **`shap_explanations.ipynb` → Restart Kernel → Run All** (under a minute on CPU).

## Configurations

The same **11** configurations as `concept_bottleneck/`:

| Family | Encoders |
|---|---|
| Foundation | USFM, EchoCare, OpenUS, RadImageNet × pretrained / fine-tuned = 8 |
| Baseline | ResNet-50 ImageNet frozen, ResNet-50 ImageNet fine-tuned, ResNet-50 trained from scratch = 3 |

Concepts: irregular shape, margin not circumscribed, indistinct / spiculated / microlobulated margin, hypoechoic, posterior shadowing, posterior enhancement, halo. For grouped results they are combined into BI-RADS report sections: Shape, Margin (4 concepts), Echogenicity, Posterior features (2), Halo.

## Protocol

- **Explained model:** the CBM diagnosis stage, a logistic regression on the nine raw concept probabilities. Explaining it in log-odds is exact because the model is linear.
- **Explained cases:** the **51 test cases** of the root `stratified_split.json`.
- **Background:** the **201 train + validation** out-of-fold concept probabilities, the inputs the diagnosis stage was trained on.
- **Interventional SHAP, exact:**
  - log-odds: closed form `φ_j = w_j (x_j − mean_background(x_j))`;
  - probability: full enumeration of all 2⁹ = 512 concept coalitions, averaged over the background (no sampling).

  This is what `shap.LinearExplainer` / `shap.ExactExplainer` with an independent masker on the same background compute. It is implemented directly to avoid a new dependency; the saved values were checked against `shap` 0.54.1 and agree to < 1e-9.
- **Checks (notebook stops if any fails, tolerance 1e-9):**
  - the saved weights reproduce the saved `p_malignant`;
  - the enumeration with an identity link equals the closed form;
  - both explanations add up to the model output.
- **Radiologist-concept SHAP:** the same model explained when its inputs are the radiologist's labels (fully corrected concepts, as in the CBM intervention).
- **Uncertainty:** diagnosis-stratified case bootstrap on the test set (1000 draws, seed 5526). It covers sampling uncertainty only.

## Analyses

| Analysis | Output |
|---|---|
| Per-case, per-concept SHAP values (log-odds, probability, radiologist concepts) | `shap_values.csv` |
| Global importance: mean \|SHAP\| with 95% CI, compared with CBM weight ranks | `global_importance.csv`, `01_global_importance_heatmap.png` |
| Importance grouped by BI-RADS report section | `grouped_importance.csv`, `02_grouped_importance.png` |
| Summary plot (predicted vs radiologist concepts) for the explanation model | `03_shap_summary_beeswarm.png` |
| Patient waterfalls for the two fixed CBM example cases; SHAP vs weight × probability | `patient_examples.csv`, `04_patient_waterfalls.png` |
| Agreement of attribution direction with the radiologist (correct vs misdiagnosed) | `radiologist_agreement.csv` |
| Misdiagnosis attribution: which concept error pushed hardest toward the wrong answer | `misdiagnosis_attribution.csv`, `05_misdiagnosis_attribution.png` |
| Rank agreement with CBM weights and TCAV (final layer, standard CAV) | `method_agreement.csv` |
| One row per configuration | `summary.csv` |

The explanation model for figures 03–04 is chosen as in `concept_bottleneck/evaluation.ipynb`: the pretrained/frozen configuration with the best **cross-validated** diagnosis AUROC (currently ResNet-50 ImageNet frozen). It is never chosen on test results.

## Results layout

```text
shap_explanations/results/
├── shap_values.csv                5049 rows = 11 configurations × 51 test cases × 9 concepts
├── global_importance.csv          99 rows  = 11 × 9
├── grouped_importance.csv         55 rows  = 11 × 5 report sections
├── patient_examples.csv
├── radiologist_agreement.csv
├── misdiagnosis_attribution.csv   one row per misdiagnosed (configuration, case)
├── method_agreement.csv
├── summary.csv
└── figures/01–05_*.png
```

Key columns of `shap_values.csv`:

| Column | Meaning |
|---|---|
| `p_concept`, `radiologist` | Predicted concept probability and the radiologist's label |
| `background_mean`, `weight` | Background average of the concept and its diagnosis weight |
| `shap_logodds`, `shap_probability` | SHAP value in malignancy log-odds / probability (> 0 pushes toward malignant) |
| `shap_logodds_radiologist` | SHAP value if the concept were the radiologist's label |
| `base_logodds`, `base_probability` | Expected model output over the background; base + Σ SHAP = this case's output |
| `cbm_prediction` | Diagnosis at the CBM's out-of-fold Youden threshold |

## Interpretation limits

- SHAP explains the diagnosis **given the concepts**, not where in the image the concepts were found (that is Grad-CAM / transformer explainability).
- Interventional SHAP treats concepts as independent. Margin descriptors are correlated, so read the grouped importance when individual margin values disagree.
- Magnitudes depend on each diagnosis model's regularization (`C`), so compare **shares and ranks** across configurations, not raw |SHAP|.
- Known issues are inherited: the fine-tuned USFM encoder (*) carries the 197-d pooling bug; OpenUS† may have seen BrEaST during pretraining.
