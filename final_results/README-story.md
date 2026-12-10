# What do breast ultrasound models learn about lesions?

**Research question.** Does ultrasound pretraining improve diagnosis or segmentation on BrEaST? When models perform well, do their features and heatmaps align with lesion outlines and with the imaging descriptors recorded by radiologists?

[Print poster](BrEaST%20Research%20Poster.pdf) · [Editable poster](BrEaST%20Research%20Poster.pptx) · [Study workflow](https://lucid.app/lucidchart/a6c1b8c5-24d8-46d8-b6b6-93053096531c/edit) · [Two-minute poster presentation](Research%20Story.md)

## Study design

BrEaST provides an ultrasound image, diagnosis, lesion mask and clinical descriptors for each lesion case. After excluding four normal cases, 252 cases remained. The proposal called for cross-validation. The experiments used one shared stratified split with 150 training, 51 validation and 51 test cases. The test set contained 31 benign and 20 malignant cases.

Diagnostic AUROC measures how often a malignant case ranks above a benign one. Dice measures overlap between predicted and annotated masks, averaged across cases. For localization, pixel AUROC measures how often a lesion pixel receives a higher score than a background pixel.

| Task and model | Frozen | Fine-tuned | Role in the comparison |
|---|---:|---:|---|
| Diagnosis AUROC · ResNet-50 | 0.806 | 0.855 | ImageNet baseline |
| EchoCare | 0.829 | 0.755 | Ultrasound classifier |
| RadImageNet | 0.698 | 0.548 | Lower observed performance informed its exclusion from the focused analysis |
| USFM | 0.795 | 0.782 | A pooling error affected the project classifier |
| OpenUS | 0.840 | 0.760 | Its pretraining data include BrEaST |
| Segmentation Dice · U-Net | 0.706 | 0.802 | ImageNet baseline |
| SAMUS | 0.732 | 0.862 | Ultrasound segmenter with a mask-derived point prompt |
| UltraSam | 0.892 | 0.895 | Its pretraining data include BrEaST |

The broad comparison covered eight models. The focused analysis covered four models under two training regimes, giving eight configurations. Architecture and pretraining source varied together, which limits attribution of performance differences to pretraining alone.

## 1. Fine-tuning improved segmentation. Diagnostic differences remained uncertain.

| Paired comparison | Difference in diagnostic AUROC [95% CI] | Difference in mean Dice [95% CI] |
|---|---|---|
| ImageNet baseline, fine-tuned minus frozen | +0.048 [−0.048, +0.157] | +0.096 [+0.058, +0.139] |
| Frozen, ultrasound model minus baseline | +0.023 [−0.121, +0.160] | +0.027 [−0.042, +0.097] |
| Fine-tuned, ultrasound model minus baseline | −0.100 [−0.273, +0.063] | +0.060 [+0.012, +0.118] |
| Ultrasound model, fine-tuned minus frozen | −0.074 [−0.197, +0.047] | +0.130 [+0.074, +0.188] |

EchoCare ranked above ResNet-50 when frozen and below it after fine-tuning. All four diagnostic intervals crossed zero. The test set gives insufficient evidence to establish superiority or equivalence.

Both segmenters improved with fine-tuning. Fine-tuned SAMUS had the highest mean Dice in the focused comparison (0.862). Its lowest per-case Dice was 0.5563, or approximately 0.56. Both U-Net configurations had a minimum of zero. The distributions show failures that a mean alone can obscure.

![Classification and segmentation results with paired confidence intervals](results/figures/01_performance_2x2.png)

![Classifier ROC curves and per-case Dice distributions](results/figures/02_roc_and_dice.png)

## 2. Lesion signals in the features and in the classifier heatmap can differ.

The frozen classifiers differed by only 0.023 in diagnostic AUROC. Their Grad-CAM maps differed by **0.355 in pixel AUROC** (EchoCare 0.759, ResNet-50 0.404, 95% CI 0.270–0.439). ResNet-50 produced one empty map. Restricting the comparison to the 50 cases with valid maps from both models gave a difference of 0.358. After fine-tuning, pixel AUROC reached 0.522 for EchoCare and 0.565 for ResNet-50. Placing a Gaussian at the center of every image scored **0.814**, showing how lesion position can contribute to apparent localization.

Deep feature factorization (DFF) asks whether a spatial factor extracted from encoder features overlaps the lesion. Frozen ResNet-50 reached 0.764 on DFF despite its Grad-CAM score of 0.404. Fine-tuned U-Net reached 0.975 on DFF and SAMUS reached 0.643, reversing their Dice ranking. These comparisons distinguish what the encoder represents, where a score map peaks and how accurately the final mask follows the lesion. They do not identify which tissue caused a prediction.

![Localization, linear probes, concept sensitivity and agreement across training regimes. Panel scales vary.](results/figures/03_explainability_2x2.png)

## 3. Which clinical features can be recovered, and do the labels agree?

- **Linear probing.** A simple classifier could recover irregular shape from all eight configurations (AUROC 0.74–0.88). For U-Net, the malignancy probe rose from 0.75 to 0.90 after training for segmentation. Results varied by concept. Fine-tuned EchoCare achieved approximately 0.54 for halo, 0.57 for indistinct margin and 0.57 for posterior shadowing.
- **TCAV.** The project measured alignment between a concept direction and a separately fitted malignancy probe. After adjustment for diagnosis, halo and indistinct margin aligned positively in all eight configurations. ResNet-50’s average alignment fell from 0.19 to 0.06 after fine-tuning. This measures an association in feature space. It cannot establish that the original classifier used that feature in an individual case.
- **Concept bottleneck models (CBMs) and SHAP.** Across the four classifier configurations, mean Cohen’s κ for nine predicted BI-RADS descriptors ranged from 0.19 to 0.35 against radiologist labels. In both fine-tuned CBMs, irregular shape had the largest mean absolute SHAP contribution to diagnosis. A concept can carry substantial weight in a model while its case-level predictions still disagree with the reader. These SHAP values describe the CBM’s concept-to-diagnosis step.

![Concept-level probe AUROC, adjusted TCAV sensitivity and agreement with radiologist labels](results/figures/04_concepts_detail.png)

## Interpretation and next steps

The paired intervals use 2,000 diagnosis-stratified case bootstrap samples (seed 5526). They capture variation from resampling test cases. Variation across retraining runs was outside this analysis. SAMUS received a point derived from the reference mask, while U-Net was unprompted. Frozen U-Net still trained its decoder, whereas frozen SAMUS received no BrEaST training. Maximum fine-tuning budgets also differed (100 epochs for the baselines and 30 for the foundation models).

External scans with off-center lesions would test how well the localization findings generalize. Matched prompts and training budgets would make segmentation comparisons easier to interpret. An evaluation with multiple readers would help distinguish model disagreement from variation among clinical annotations.
