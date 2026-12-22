# Final results — What do breast ultrasound models learn about lesions?

[Project overview](../README.md) · [Poster (PDF)](../poster/CSCI_ML4H_Poster_Group_6_new.pdf) · [Presentation and Q&A](README-story.md) · [Summary CSV](results/final_summary.csv)

We evaluated eight configurations on the same **51 held-out BrEaST cases** (31 benign, 20 malignant). Fine-tuning improved segmentation for both models. All eight encoders carried information about irregular shape, but the four classifier-based concept models showed limited average agreement with radiologist labels.

To reproduce the figures, follow the [project setup and run order](../README.md) to generate the upstream outputs. Open [final_results_extraction.ipynb](final_results_extraction.ipynb) and select **Restart Kernel → Run All**. The notebook reads saved predictions and explanation outputs, recomputes summary statistics and draws figures on CPU without loading or training models.

## 1. Models and design

| Task | ImageNet baseline | Ultrasound foundation model |
|---|---|---|
| Benign vs malignant classification | ResNet-50 | EchoCare (Swin Transformer) |
| Tumour segmentation | U-Net / ResNet-34 (no prompt) | SAMUS (SAM ViT-B for ultrasound, one point prompt) |

Each task has a 2 × 2 grid of model family and training regime. **Frozen** means the encoder weights stay fixed. Frozen U-Net still trains a decoder, while frozen SAMUS receives no BrEaST training. **Fine-tuned** models update the encoder on the 150 training cases.

```text
                      frozen                 fine-tuned
ImageNet baseline     A ─────────── ① ─────────── B
                      │                           │
                      ②                           ③
                      │                           │
Ultrasound foundation C ─────────── ④ ─────────── D
```

| # | Δ = second − first | Comparison | Question |
|---|---|---|---|
| ① | baseline: fine-tuned − frozen | training regime | Does fine-tuning help the ImageNet model? |
| ② | frozen: foundation − baseline | model family | How do the frozen models compare? |
| ③ | fine-tuned: foundation − baseline | model family | How do the fine-tuned models compare? |
| ④ | foundation: fine-tuned − frozen | training regime | Does fine-tuning help the ultrasound model? |

Comparisons ① and ④ track changes within a model. Comparisons ② and ③ contrast complete systems. Architecture, training budget and, for segmentation, access to a point prompt differ across families. The design cannot isolate the effect of pretraining data.

**Why these models**
- **Data exposure.** OpenUS and UltraSam were excluded: BrEaST is listed in their pretraining data, and UltraSam's US-43d includes all 252 BrEaST images. SAMUS (US30K) and EchoCare have no documented BrEaST exposure.
- **USFM** was excluded because of the 197-d pooling bug in its project classifiers.
- **RadImageNet** was part of the wider benchmark. The final grid uses EchoCare as the ultrasound classifier.

**Statistics.** Each Δ has a 95% CI from a **paired, diagnosis-stratified case bootstrap** (2000 draws, seed 5526, the same resampled cases on both sides). A difference is called significant only when its CI excludes 0. With 51 test cases, a CI that includes 0 means *no detectable difference*, not *equivalent*.

## 2. Figures

### How to read the 2 × 2 plots (Figure 01 left and middle, Figure 03)

- **x-axis:** training regime (frozen → fine-tuned).
- **Colour:** blue = ImageNet baseline, orange = ultrasound foundation.
- **Slope of a line:** comparison ① (blue) or ④ (orange).
- **Vertical gap between the lines:** comparison ② (left) or ③ (right).
- **Crossing lines:** the ranking of the point estimates changes between training regimes.
- **Error bars:** the intervals around individual scores describe their uncertainty. To assess a difference, use the paired interval for Δ.

### Figure 1 — How did performance change with fine-tuning?

![AUROC and Dice by training regime, with paired confidence intervals for eight differences](results/figures/01_performance_2x2.png)

**Compares:** test AUROC (classification) and mean Dice (segmentation) across the 2 × 2 grid. The right panel is a **forest plot** of all eight Δs. Black = CI excludes 0; grey = not significant.

**Results**

| Δ [95% CI] | Classification AUROC | Segmentation Dice |
|---|---|---|
| ① baseline fine-tuning | +0.048 [−0.048, +0.157] | **+0.096 [+0.058, +0.139]** |
| ② frozen: foundation − baseline | +0.023 [−0.121, +0.160] | +0.027 [−0.042, +0.097] |
| ③ fine-tuned: foundation − baseline | −0.100 [−0.273, +0.063] | **+0.060 [+0.012, +0.118]** |
| ④ foundation fine-tuning | −0.074 [−0.197, +0.047] | **+0.130 [+0.074, +0.188]** |

**Interpretation**
- **Classification:** EchoCare led by 0.023 AUROC when frozen and trailed by 0.100 after fine-tuning. All four paired intervals included zero. The data leave the ranking uncertain.
- **Segmentation:** mean Dice increased by 0.096 for U-Net and 0.130 for SAMUS. Fine-tuned SAMUS scored 0.060 higher than fine-tuned U-Net (95% CI 0.012–0.118). Only SAMUS received a point inside the radiologist’s mask.

### Figure 2 — What do the averages hide?

![Classifier ROC curves and distributions of per-case segmentation Dice](results/figures/02_roc_and_dice.png)

**Compares:** ROC curves of the four classifiers (solid = frozen, dashed = fine-tuned), and per-case Dice distributions of the four segmenters (light = frozen, dark = fine-tuned).

**Interpretation**
- The ROC curves cross. Which classifier has higher sensitivity depends on the false-positive rate allowed.
- Fine-tuned SAMUS had the highest mean Dice (0.862). Its lowest observed Dice was 0.56 after rounding. This minimum describes only these 51 cases.
- Each U-Net configuration had at least one case with zero overlap. Frozen U-Net produced one empty mask, for which HD95 was recorded as 100% of the image diagonal.

### Figure 3 — Do localization and concept scores track performance?

![Localization, linear probes, adjusted TCAV and concept agreement by task and training regime](results/figures/03_explainability_2x2.png)

**Compares:** six explainability metrics in the same 2 × 2 layout (top row classification, bottom row segmentation).

> ⚠️ Each panel has its own y-axis range. Judge the size of a change from the printed values, not from the steepness of the line.

| Column | Metric (source experiment) | Asks |
|---|---|---|
| 1 | Grad-CAM pixel AUROC vs radiologist mask (`grad_cam/`) | Where does the classifier highlight positive evidence for malignancy? |
| 2 | DFF lesion-factor pixel AUROC (`deep_feature_factorization/`) | Can the **features** localise the lesion? |
| 3 | Linear-probe malignancy AUROC (`linear_probing/`) | Can malignancy be read linearly from the features? |
| 4 | Mean linear-probe AUROC of 9 BI-RADS concepts | Do the features encode radiologist concepts? |
| 5 | Mean adjusted TCAV alignment, final layer (`tcav/`) | Do trait directions align with a separately fitted malignancy probe? |
| 6 | Mean Cohen's κ of CBM-predicted concepts (`concept_bottleneck/`) | Do predicted concepts agree with the radiologist? |

For localization, pixel AUROC measures how often a lesion pixel scores higher than a background pixel in the same image. We average these scores over valid maps. Frozen ResNet-50 had **50 valid Grad-CAM maps** because Case 123 had no positive signal. The grey dashed line marks chance (0.5). The red dotted line marks a centred Gaussian (0.81) that uses no image information.

**Results and interpretation**
- **Grad-CAM.** Frozen EchoCare localized lesions better than frozen ResNet-50 (0.759 vs 0.404, Δ +0.355, 95% CI +0.270 to +0.439). After fine-tuning the scores were closer to chance (0.522 and 0.565, respectively).
- **DFF.** The frozen classifiers reversed order when we measured how well spatial factors extracted from encoder features localized lesions. ResNet-50 scored 0.764 and EchoCare 0.698. Both methods fell below the centre prior for both frozen classifiers. These maps cannot establish which features caused a prediction.
- **Segmentation.** Fine-tuned U-Net scored higher on DFF (0.975 vs 0.643), while prompted SAMUS scored higher on Dice (0.862 vs 0.802). Separating the contributions of the encoder, decoder and prompt would require additional experiments.
- **Linear probing (columns 3–4):** fine-tuning raises the malignancy probe for both ImageNet models (U-Net 0.75 → 0.90, despite never being trained on malignancy). Concept decodability changes by less than 0.07 everywhere.
- **Adjusted TCAV (column 5).** Mean alignment with the malignancy probe fell after fine-tuning for ResNet-50 (0.19 → 0.06) and EchoCare (0.18 → 0.09).
- **Concept bottleneck models (column 6).** Each model predicts nine trait probabilities and uses them to estimate malignancy. Mean Cohen’s κ across the nine traits ranged from 0.19 to 0.35 across the four classifier configurations.

### Figure 4 — Which traits were easiest to recover?

![Trait-level linear probe AUROC, adjusted TCAV alignment and Cohen’s kappa](results/figures/04_concepts_detail.png)

The three panels answer different questions. The first two include all eight configurations. The agreement panel covers the four classifiers.

- **Linear probes (left).** Probes distinguished irregular from round or oval lesions in every configuration (AUROC 0.74–0.88). Performance varied by trait. For example, the fine-tuned EchoCare probe scored 0.86 for irregular shape and 0.54 for halo.
- **Adjusted TCAV (middle).** We fitted a separate linear malignancy probe to each encoder’s features and measured cosine similarity between its direction and each trait direction. Red indicates positive alignment, blue negative alignment and grey a nonsignificant result. Halo and indistinct margin aligned positively in all eight configurations. This measures the probe’s sensitivity and cannot establish how the original models made decisions.
  - We balanced trait presence within diagnosis groups. Irregular shape, non-circumscribed margin and spiculated margin had fewer than five cases in at least one subgroup, leaving six traits for adjusted TCAV.
- **Agreement (right).** Cohen’s κ compares thresholded trait predictions with radiologist labels, adjusting for chance agreement. A high AUROC for ranking cases by one trait can coexist with limited mean agreement across nine traits. In a separate SHAP analysis, irregular shape ranked first in both fine-tuned concept models.

## 3. Tables

| File | Content |
|---|---|
| [performance.csv](results/performance.csv) | One row per configuration: AUROC / AUPRC / sensitivity / specificity, or Dice / IoU / HD95, with 95% CI and data exposure |
| [comparisons_performance.csv](results/comparisons_performance.csv) | ①–④ for AUROC and Dice |
| [comparisons_localization.csv](results/comparisons_localization.csv) | ①–④ for DFF (8 configurations) and Grad-CAM (4 classifiers) |
| [comparisons_all.csv](results/comparisons_all.csv) | All 20 paired comparisons with Δ, CI and significance |
| [explainability_summary.csv](results/explainability_summary.csv) | Every explainability metric per configuration, incl. the top-3 SHAP concepts |
| [linear_probing.csv](results/linear_probing.csv), [tcav_final_layer.csv](results/tcav_final_layer.csv) | Per-concept detail used in Figure 04 |
| [final_summary.csv](results/final_summary.csv) | **One row per configuration with all key numbers — use this when writing the report** |

## 4. Main conclusions

1. **Performance.** Fine-tuning improved Dice for both segmenters. The four classification AUROC differences remained uncertain.
2. **Location.** Grad-CAM favoured frozen EchoCare and DFF favoured frozen ResNet-50. A simple centre prior outscored both.
3. **Shape and agreement.** All eight encoders captured information about irregular shape. Agreement with radiologists varied by trait and averaged κ 0.19–0.35 across classifier configurations.
4. **Concept alignment.** Halo and indistinct margin aligned consistently with the separate malignancy probes.

## 5. Limitations

- **Small test set.** 51 cases; the intervals reflect case sampling only.
- **Segmentation is not like-for-like.**
  - SAMUS is prompted and U-Net is not.
  - "Frozen" U-Net still trains its decoder, while frozen SAMUS is not trained on BrEaST.
  - DFF, linear probing and TCAV use encoder features without a point prompt. The encoders still differ in architecture and training history.
- **Training budgets differ.** Baselines were fine-tuned for up to 100 epochs, foundation models for up to 30.
- **Interpretation.** Heatmaps and probe scores describe associations. Testing whether a particular feature drives a prediction would require targeted interventions.

A follow-up study could evaluate external scans with matched location cues and training budgets, then compare model–reader agreement with agreement between independent radiologists.
