# Final Results — ImageNet Baselines vs Ultrasound Foundation Models

This folder brings together the results of **eight model configurations** that are spread across the experiment folders, and compares them in one controlled design. The notebook `final_results_extraction.ipynb` **does not train or load any model**: it reads saved predictions and explainability outputs, recomputes summary statistics on the same **51 held-out test cases** (31 benign, 20 malignant), and draws the figures below.

Run: `final_results_extraction.ipynb` → **Restart Kernel → Run All** (about 10 s, CPU only). All upstream experiments must have been run first (see the root `README.md`).

## 1. Models and design

| Task | ImageNet baseline | Ultrasound foundation model |
|---|---|---|
| Benign vs malignant classification | ResNet-50 | EchoCare (Swin Transformer) |
| Tumour segmentation | U-Net / ResNet-34 (no prompt) | SAMUS (SAM ViT-B for ultrasound, one point prompt) |

Each model appears **frozen** (encoder not updated) and **fine-tuned** (whole model trained on the 150 training cases), giving a 2 × 2 grid per task. Every comparison changes exactly one factor:

```text
                      frozen                 fine-tuned
ImageNet baseline     A ─────────── ① ─────────── B
                      │                           │
                      ②                           ③
                      │                           │
Ultrasound foundation C ─────────── ④ ─────────── D
```

| # | Δ = second − first | Factor changed | Question |
|---|---|---|---|
| ① | baseline: fine-tuned − frozen | training regime | Does fine-tuning help the ImageNet model? |
| ② | frozen: foundation − baseline | pretraining data | Is ultrasound pretraining better when both are frozen? |
| ③ | fine-tuned: foundation − baseline | pretraining data | Is ultrasound pretraining better when both are fine-tuned? |
| ④ | foundation: fine-tuned − frozen | training regime | Does fine-tuning help the ultrasound model? |

**② and ③ answer the project question**: does ultrasound pretraining help? ① and ④ explain why ② and ③ can disagree.

**Why these models**
- **Data exposure.** OpenUS and UltraSam were excluded: BrEaST is listed in their pretraining data, and UltraSam's US-43d includes all 252 BrEaST images. SAMUS (US30K) and EchoCare have no documented BrEaST exposure.
- **USFM** was excluded because of the 197-d pooling bug in its project classifiers.
- **RadImageNet** was excluded as the weakest classifier.
- All eight configurations are reported, so no configuration was chosen by its test score.

**Statistics.** Each Δ has a 95% CI from a **paired, diagnosis-stratified case bootstrap** (2000 draws, seed 5526, the same resampled cases on both sides). A difference is called significant only when its CI excludes 0. With 51 test cases, a CI that includes 0 means *no detectable difference*, not *equivalent*.

## 2. Figures

### How to read the 2 × 2 plots (Figure 01 left and middle, Figure 03)

- **x-axis:** training regime (frozen → fine-tuned).
- **Colour:** blue = ImageNet baseline, orange = ultrasound foundation.
- **Slope of a line:** comparison ① (blue) or ④ (orange).
- **Vertical gap between the lines:** comparison ② (left) or ③ (right).
- **Crossing lines:** which family is better depends on the training regime.
- **Error bars:** 95% CIs. Heavily overlapping bars mean the difference may be noise.

### `01_performance_2x2.png` — does pretraining or fine-tuning change performance?

**Compares:** test AUROC (classification) and mean Dice (segmentation) across the 2 × 2 grid. The right panel is a **forest plot** of all eight Δs. Black = CI excludes 0; grey = not significant.

**Results**

| Δ [95% CI] | Classification AUROC | Segmentation Dice |
|---|---|---|
| ① baseline fine-tuning | +0.048 [−0.048, +0.157] | **+0.096 [+0.058, +0.139]** |
| ② frozen: foundation − baseline | +0.023 [−0.121, +0.160] | +0.027 [−0.042, +0.097] |
| ③ fine-tuned: foundation − baseline | −0.100 [−0.273, +0.063] | **+0.060 [+0.012, +0.118]** |
| ④ foundation fine-tuning | −0.074 [−0.197, +0.047] | **+0.130 [+0.074, +0.188]** |

**Interpretation**
- **Classification:** the lines cross (EchoCare is slightly ahead when frozen, ResNet-50 when fine-tuned), but the CIs overlap heavily and none of the four Δs is significant. There is no detectable advantage of ultrasound pretraining.
- **Segmentation:** fine-tuning helps both models, and fine-tuned SAMUS is significantly better than fine-tuned U-Net. *SAMUS receives a point prompt derived from the radiologist mask; U-Net receives none*, so this comparison favours SAMUS.

### `02_roc_and_dice.png` — what is behind the averages?

**Compares:** ROC curves of the four classifiers (solid = frozen, dashed = fine-tuned), and per-case Dice distributions of the four segmenters (light = frozen, dark = fine-tuned).

**Interpretation**
- The ROC curves cross repeatedly, so the classifiers are close; fine-tuned EchoCare lies lowest over the middle range.
- Fine-tuned SAMUS is both the best **and the most consistent** segmenter (every case ≥ 0.56).
- Both U-Nets have a tail of near-total failures (Dice ≈ 0), which lowers their means. Frozen U-Net has one empty prediction; its HD95 is recorded as 100% of the image diagonal.

### `03_explainability_2x2.png` — do the explanations follow the same pattern as performance?

**Compares:** six explainability metrics in the same 2 × 2 layout (top row classification, bottom row segmentation).

> ⚠️ Each panel has its own y-axis range. Judge the size of a change from the printed values, not from the steepness of the line.

| Column | Metric (source experiment) | Asks |
|---|---|---|
| 1 | Grad-CAM pixel AUROC vs radiologist mask (`grad_cam/`) | Is the **decision's** evidence on the lesion? |
| 2 | DFF lesion-factor pixel AUROC (`deep_feature_factorization/`) | Can the **features** localise the lesion? |
| 3 | Linear-probe malignancy AUROC (`linear_probing/`) | Can malignancy be read linearly from the features? |
| 4 | Mean linear-probe AUROC of 9 BI-RADS concepts | Do the features encode radiologist concepts? |
| 5 | Mean TCAV sensitivity, deconfounded CAV, final layer (`tcav/`) | Does the decision direction align with those concepts? |
| 6 | Mean Cohen's κ of CBM-predicted concepts (`concept_bottleneck/`) | Do predicted concepts agree with the radiologist? |

In columns 1–2, the grey dashed line marks chance (0.5) and the red dotted line marks a centred Gaussian that uses no model (0.81).

**Results and interpretation**
- **Grad-CAM (column 1):** the largest effect in the whole study. When frozen, EchoCare's evidence is on the lesion while ResNet-50's points *away* from it: 0.759 vs 0.404, ② = **+0.355 [+0.270, +0.439]**. Fine-tuning moves the two in opposite directions until they meet near chance (0.56 vs 0.52). No classifier beats the centre prior.
- **"In the features" ≠ "used by the decision" (columns 1 vs 2):** frozen ResNet-50 features *can* localise the lesion (DFF 0.76), but its decision does not use them (Grad-CAM 0.40).
- **DFF (column 2):** ultrasound encoders score lower than ImageNet ones in every controlled comparison. The segmentation U-Net reaches 0.98. SAMUS stays at ~0.65 although its Dice is the highest, so its segmentation relies on its prompted decoder rather than on lesion-specific encoder features.
- **Linear probing (columns 3–4):** fine-tuning raises the malignancy probe for both ImageNet models (U-Net 0.75 → 0.90, despite never being trained on malignancy). Concept decodability changes by less than 0.07 everywhere.
- **TCAV (column 5):** classification fine-tuning lowers concept alignment, most for ResNet-50 (0.19 → 0.06).
- **CBM (column 6):** agreement with the radiologist is fair at best (κ 0.19–0.35).

### `04_concepts_detail.png` — which concepts?

**Compares:** the concept-level detail behind Figure 03. A white line separates the classification (left) and segmentation (right) configurations.

- **Left — linear-probe AUROC for malignancy + 9 concepts.** No model is best on every concept.
  - Strong cells: irregular shape for most configurations (0.74–0.88), spiculated margin for frozen U-Net (0.89).
  - Fine-tuned EchoCare loses several concepts: halo 0.54, indistinct margin 0.57, posterior shadowing 0.57.
- **Middle — TCAV, deconfounded** (red = pushes toward malignant, blue = toward benign, grey = not significant).
  - **Indistinct margin and halo** are positive in all eight configurations: the most consistent malignancy cues.
  - **Posterior enhancement** is near zero or negative, consistent with its association with benign cysts.
  - Fine-tuned ResNet-50 is the weakest column; fine-tuned SAMUS is the strongest.
  - Irregular shape, margin not circumscribed and spiculated margin cannot be deconfounded and are omitted.
- **Right — Cohen's κ per concept for the four classifiers** (light = frozen, dark = fine-tuned). All values are < 0.55; irregular shape agrees best.

## 3. Tables

| File | Content |
|---|---|
| `performance.csv` | One row per configuration: AUROC / AUPRC / sensitivity / specificity, or Dice / IoU / HD95, with 95% CI and data exposure |
| `comparisons_performance.csv` | ①–④ for AUROC and Dice |
| `comparisons_localization.csv` | ①–④ for DFF (8 configurations) and Grad-CAM (4 classifiers) |
| `comparisons_all.csv` | All 20 controlled comparisons with Δ, CI and significance |
| `explainability_summary.csv` | Every explainability metric per configuration, incl. the top-3 SHAP concepts |
| `linear_probing.csv`, `tcav_final_layer.csv` | Per-concept detail used in Figure 04 |
| `final_summary.csv` | **One row per configuration with all key numbers — use this when writing the report** |

## 4. Main conclusions

1. **Performance.** There is no detectable benefit of ultrasound pretraining for classification. For segmentation, fine-tuned SAMUS is best, with a prompt advantage.
2. **Fine-tuning** helps all segmenters but has inconsistent, non-significant effects on the classifiers.
3. **Similar accuracy can hide very different evidence.** Frozen EchoCare looks at the lesion and frozen ResNet-50 avoids it, and lesion information present in the features is not necessarily used by the decision.
4. **Agreement with radiologist concepts is only fair.** Indistinct margin and halo are the concepts every model uses as malignancy evidence.

## 5. Limitations

- **Small test set.** 51 cases; the intervals reflect case sampling only.
- **Segmentation is not like-for-like.**
  - SAMUS is prompted and U-Net is not.
  - "Frozen" U-Net still trains its decoder, while frozen SAMUS is not trained on BrEaST.
  - Encoder-level analyses (DFF, linear probing, TCAV) use no prompt and are the fair comparison.
- **Training budgets differ.** Baselines were fine-tuned for up to 100 epochs, foundation models for up to 30.
- **Explanations show association, not causation.**