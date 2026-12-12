# What do breast ultrasound models learn about lesions?

Five-minute poster presentation · CSCI 5526 · Final Project Group 6

[Open the poster](https://docs.google.com/presentation/d/1IvxZboL82RjUTUgPe1Rd0UVLbXbAT2QQ/edit). Italic text gives pointing cues. Read the paragraphs aloud and pause at the indicated panels.

## 0:00–0:55 | Follow the approach diagram

*Start at Abstract & Clinical Background, then point to Data in the upper-right diagram.*

A malignancy score tells us little about what the model learned. We found that all eight settings encoded irregular shape, yet the classifiers often disagreed with radiologists about individual traits.

*Follow the top row from Data to Models to Tasks.*

We held out 51 of 252 BrEaST cases. We compared ResNet-50 with EchoCare for diagnosis and U-Net with SAMUS for segmentation. We tested each encoder frozen and fine-tuned.

*Follow the arrow down to the three orange questions, then left to Comparison.*

We asked where the maps lit up, which of nine selected BI-RADS traits we could recover, and how those traits related to diagnosis. We compared models on the same cases using 2,000 paired bootstrap samples. Let’s start with what fine-tuning changed.

## 0:55–1:45 | Figure 1 · Read the slopes, then the intervals

*Point to the crossing lines on the left, the rising lines in the middle, then the vertical zero line in the forest plot.*

For diagnosis, follow each line from frozen to fine-tuned. ResNet-50 rises from about 0.81 to 0.85, while EchoCare falls from about 0.83 to 0.75. The forest plot tells us how much confidence to put in that reversal. Each horizontal interval describes a difference measured on the same test cases. All four diagnostic intervals cross zero, so these data leave the classifier ranking uncertain.

Now look at segmentation. Both lines rise. Fine-tuning increases mean Dice by about 0.10 for U-Net and 0.13 for SAMUS. Dice measures overlap with the radiologist’s mask. Those averages suggest an improvement, but they leave a practical question: how badly did either model do on an individual scan?

## 1:45–2:25 | Figure 2 · Follow the distributions down to the difficult cases

*At the upper right of Results & Conclusions, trace the crossing ROC curves. Then point to the lower ends of the two blue violins and the dark orange violin.*

The ROC curves cross as the diagnostic threshold changes. For segmentation, look at the bottom of each distribution. Both U-Net configurations have a case with zero overlap. Fine-tuned SAMUS has a mean Dice of 0.862, and even its lowest case scores about 0.56. There is an important difference in the inputs: SAMUS received a point inside the annotated lesion. U-Net had to locate it unaided. To understand the models better, we next looked inside their features.

## 2:25–3:40 | Figure 3 · Which frozen classifier localized lesions better?

*Point to the cyan outline in case 70, then to the brightest area of a Grad-CAM map.*

Both heatmaps show Grad-CAM for one scan. The cyan outline marks the lesion. ResNet-50’s brightest area falls below it, while EchoCare highlights part of its edge. Now look at the plots for the average scores on the test set.

*In the top-left panel, point to the two left endpoints, orange for frozen EchoCare and blue for frozen ResNet-50. Trace both lines to the right.*

EchoCare’s Grad-CAM map matched the lesion outline more closely than ResNet-50’s. The scores were 0.76 and 0.40. After tuning, both ended up near chance, at 0.52 and 0.56.

*In column two, point to the frozen endpoints in the top row, then the red dotted line.*

In the second column, DFF asks whether we can recover the lesion location by grouping features that activate together. Here the order flipped and the gap was smaller. ResNet-50 scored 0.76 and EchoCare scored 0.70. ResNet-50’s features carried location information even though its Grad-CAM map localized lesions poorly. A map that simply highlighted the center scored 0.81, above all four frozen classifier results. Next, what can those features tell us about the lesion’s shape?

## 3:40–4:35 | Figure 4 · Move from shape to agreement

*Point to the irregular-shape row in the left heatmap, halo and indistinct margin in the middle heatmap, then the agreement bars on the right.*

Each cell in the irregular-shape row asks the same question: can a linear classifier use this encoder’s features to predict whether the radiologist labeled the lesion irregular? Across four models, each frozen and fine-tuned, AUROC ranged from 0.74 to 0.88. The middle panel asks whether a feature direction aligns with a separately fitted malignancy probe. Halo and indistinct margin aligned positively across all eight configurations.

The right panel asks the question closest to the reader: on a particular scan, does the model give the same descriptor as the radiologist? Across the four classifier configurations, average agreement was limited, with kappa from 0.19 to 0.35. SHAP ranked irregular shape first in both fine-tuned concept models. A descriptor can matter to the model even when its predictions of that descriptor sometimes disagree with the reader.

## 4:35–5:00 | Close on what the evidence supports

*Pause on the bold conclusion above Figure 4, then point to Future Directions at the bottom.*

Our clearest performance gain was in segmentation. With frozen classifiers, EchoCare led on Grad-CAM and ResNet-50 narrowly led on DFF. All eight settings also encoded irregular shape, while agreement with radiologists on individual descriptors remained limited in the classifiers. We would next test external scans, give the segmenters comparable location cues and training budgets, and ask several radiologists to label each scan independently. That would let us compare model–reader disagreement with disagreement among readers.

---

## Team handout · Poster revisions

| Section | Original poster | First revision | Current copy |
|---|---|---|---|
| Dataset & Preprocessing | Mentioned resizing and mask alignment. | Specified three-channel inputs of 224 × 224 for ResNet-50 and 256 × 256 for EchoCare, U-Net and SAMUS. | Added original scan dimensions before resizing. Width ranged from 363 to 1,024 pixels and height from 289 to 618 pixels. |
| Main contributions | Methods were listed in prose. | Added two bullets on comparing maps with lesion outlines and linking features to BI-RADS traits and diagnosis. | The bullets identify the model pairs and the radiologist annotations used to evaluate explanations. |
| Result 3 | The example images showed model names only. | Labeled both heatmaps as Grad-CAM for Case 70 and identified the scores as averages across 51 cases. | The caption now says “on the test set.” Frozen ResNet-50 had 50 valid Grad-CAM maps because Case 123 produced an empty map. |
| Abstract | Introduced the research question. | Added the finding that all eight settings encoded irregular shape, while classifiers showed limited agreement with radiologists on BI-RADS traits. | Combined the clinical motivation and the main finding under Abstract & Clinical Background. |
| Approach & Evaluation | Described the methods in text. | Listed the four models and two training settings. | Added the five-step diagram with the shared split, task metrics, explainability questions and paired bootstrap intervals. |
| Five-minute talk | Introduced the models and test set. | Added the headline result, contributions, model input sizes and pointing cues for Case 70. | Follows the diagram from Data to Comparison before moving to Figure 1. |

## Questions after the talk

- **How large were the original images?** Across the 252 lesion scans, widths ranged from 363 to 1,024 pixels and heights from 289 to 618 pixels. We counted 52 distinct width–height pairs in the original-image annotations for the 150 training, 51 validation and 51 test cases. For example, Case 70 was 623 pixels wide and 526 pixels high. We aligned the masks and used three-channel inputs of 224 × 224 for ResNet-50 and 256 × 256 for the other models.

- **Why use a paired comparison?** Each model ran on the same test cases. The intervals come from 2,000 diagnosis-stratified bootstrap samples of those cases. They describe case-sampling uncertainty; variation across retraining runs remains unmeasured.
- **What else is in Figure 3?** From left to right: Grad-CAM localization, DFF localization, malignancy-probe AUROC, mean descriptor-probe AUROC, adjusted TCAV alignment, and concept-model agreement. The gray chance line and red center prior apply to localization. Compare printed values because the panels have different axis ranges. U-Net’s malignancy-probe AUROC rose from 0.75 to 0.90 after segmentation fine-tuning.
- **How large was the DFF–Dice reversal?** For fine-tuned U-Net and SAMUS respectively, DFF pixel AUROC was 0.975 and 0.643; Dice was 0.802 and 0.862. The paired Dice difference favoring prompted SAMUS was 0.060 (95% CI 0.012 to 0.118).
- **Did pretraining cause the differences?** Model families differed in architecture and training budget. In addition, frozen U-Net trained its decoder and frozen SAMUS had no BrEaST training. Interpret the comparisons as results for these model configurations.
- **Where do the results come from?** The four numbered figures are the complete outputs of the project's final-results extraction notebook. The illustrative case beside Figure 3 comes from the Grad-CAM experiment. Dataset: [BrEaST, The Cancer Imaging Archive](https://doi.org/10.7937/9WKK-Q141).

## Data and method references

The poster lists short citations. The papers below introduce the methods; the reported numbers come from this project’s BrEaST experiments. In particular, the project’s adjusted TCAV analysis measures alignment with a separately fitted malignancy probe.

- **Data.** BrEaST breast ultrasound scans and clinical annotations. The Cancer Imaging Archive, CC BY 4.0. [Dataset record](https://doi.org/10.7937/9WKK-Q141).
- **Grad-CAM.** Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV, 2017. [Paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf).
- **Deep feature factorization.** Collins E, Achanta R, Süsstrunk S. *Deep Feature Factorization for Concept Discovery.* ECCV, 2018. [Paper](https://arxiv.org/abs/1806.10206).
- **Linear probing.** Alain G, Bengio Y. *Understanding Intermediate Layers Using Linear Classifier Probes.* arXiv:1610.01644, 2016. [Paper](https://arxiv.org/abs/1610.01644).
- **TCAV.** Kim B, Wattenberg M, Gilmer J, Cai C, Wexler J, Viégas F, Sayres R. *Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV).* ICML, 2018. [Paper](https://proceedings.mlr.press/v80/kim18d.html).
- **Concept bottleneck models.** Koh PW, Nguyen T, Tang YS, Mussmann S, Pierson E, Kim B, Liang P. *Concept Bottleneck Models.* ICML, 2020. [Paper](https://proceedings.mlr.press/v119/koh20a.html).
- **SHAP.** Lundberg SM, Lee SI. *A Unified Approach to Interpreting Model Predictions.* Advances in Neural Information Processing Systems 30, 2017. [Paper](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
