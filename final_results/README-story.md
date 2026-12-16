# What do breast ultrasound models learn about lesions?

Five-minute poster presentation · CSCI 5526 · Final Project Group 6

[Open the poster](https://docs.google.com/presentation/d/1IvxZboL82RjUTUgPe1Rd0UVLbXbAT2QQ/edit). Read the plain paragraphs aloud. *Italics tell you where to point.* Skip the indented **If asked** notes unless someone asks a question. Allow about 120 words per minute plus short pauses.

## 0:00–0:55 | Approach · What can a score tell us?

*Point to Abstract & Clinical Background, then Data → Models → Tasks in the upper right.*

Radiologists describe a lesion’s shape and edges when assessing breast ultrasound scans. When a model predicts malignancy, can we tell whether it learned those same traits? We found that all eight settings captured information about shape, yet agreement with radiologists varied by trait.

We used 252 BrEaST cases and held out 51 for testing. ResNet-50 and EchoCare classified lesions. U-Net and SAMUS outlined them. We tested each encoder frozen and fine-tuned.

> **If asked · Why eight settings?** Four models × two training conditions. The encoder turns an image into features. Freezing keeps its weights fixed. Fine-tuning lets those weights change. Frozen U-Net still trained its decoder, while frozen SAMUS had no BrEaST training.
>
> **If asked · Which cases and inputs?** We excluded four normal scans. The split was 150 training, 51 validation and 51 test cases. Diagnoses came from biopsy or follow-up. We aligned masks and resized three-channel inputs to 224 × 224 for ResNet-50 and 256 × 256 for the others.

*Trace the three orange questions, then point to Paired bootstrap.*

We examined where the models found evidence, which traits we could recover and how those traits related to diagnosis. To estimate uncertainty, we resampled the same test cases together for each comparison. What changed with fine-tuning?

> **If asked · What does “2,000 paired bootstrap samples” mean?** In each round we drew 31 benign and 20 malignant cases with replacement. Both models got the same draw, including duplicates. We recalculated the difference in scores 2,000 times using stored predictions. The middle 95% of those differences gives our interval. This measures uncertainty from sampling cases. It leaves variation from retraining unmeasured.

## 0:55–1:45 | Result 1 · Read the slopes, then the intervals

*Trace blue and orange from frozen to fine-tuned on the left. Point to the four gray CLA rows and dashed zero line on the right.*

For diagnosis, the lines cross. ResNet-50’s AUROC rises from about 0.81 to 0.85, while EchoCare’s falls from 0.83 to 0.75. The apparent winner changes. But all four classification intervals include zero. We can’t confidently rank the classifiers or say that tuning helped either one.

> **If asked · What is AUROC?** AUROC stands for area under the receiver operating characteristic curve. It measures how often a randomly chosen malignant case scores higher than a benign one, with half credit for ties. A score of 0.5 is chance ranking. An AUROC of 0.85 does not mean 85% of diagnoses were correct.
>
> **If asked · How do I read this forest plot?** A dot is the observed difference B − A. Its line is the paired 95% confidence interval. Zero means no difference. Black intervals exclude zero. Rows ① and ④ compare tuned minus frozen within each model. Rows ② and ③ compare the ultrasound model minus the ImageNet model under the same training condition.
>
> **If asked · Did the reversal reach significance?** The four rows test individual comparisons. Testing the reversal itself would require comparing the two tuning effects directly. Intervals crossing zero also leave room for meaningful differences in either direction.

*Move to the rising lines in the middle and the two black tuning intervals in SEG rows ① and ④.*

For segmentation, Dice measures how closely the predicted mask overlaps the radiologist’s outline. Fine-tuning improved mean Dice by about 0.10 for U-Net and 0.13 for SAMUS. Both intervals stay above zero. But what happens on the hardest scans?

> **If asked · How large were the gains?** U-Net gained 0.096 (95% CI 0.058 to 0.139). SAMUS gained 0.130 (0.074 to 0.188). The third black SEG interval, row ③, compares the two tuned systems. SAMUS led by 0.060 (0.012 to 0.118).

## 1:45–2:25 | Result 2 · Look beyond the average

*Trace the ROC curves, then the bottom tips of both blue violins and the dark orange violin.*

The ROC curves cross, so the better classifier depends on the false-positive rate we allow. Now look at the bottom of each segmentation distribution. Both U-Net settings had a case with zero overlap. Fine-tuned SAMUS averaged 0.86, and its lowest Dice was 0.56. SAMUS also received a point inside the annotated lesion. U-Net had to locate it unaided. That raises another question. Where did the models find evidence?

> **If asked · How do I read these plots?** The ROC curve plots sensitivity against false-positive rate as the decision threshold changes. Wider parts of a violin show where more scores cluster. Dice is twice the overlapping area divided by the sum of both mask areas. Zero means no overlap and one means identical masks.
>
> **If asked · Is SAMUS safer?** The minimum describes the lowest score among these 51 cases. SAMUS received a point derived from the reference mask. A direct comparison of unaided localization would require comparable inputs. We cannot predict a future worst case from this minimum.

## 2:25–3:40 | Result 3 · Where is the evidence?

*Point to the cyan outline in Case 70, then to the brightest area in each Grad-CAM map.*

Both heatmaps show Grad-CAM, which highlights regions associated with a higher malignancy score. The cyan outline marks the lesion. ResNet-50’s brightest area is below it. EchoCare highlights part of its edge. That’s one scan. Let’s check the averages.

> **If asked · How does Grad-CAM work?** Gradient-weighted Class Activation Mapping uses gradients of the malignancy score to weight feature maps. It highlights positive contributions to that score. The colors estimate where evidence lies and cannot establish what caused a prediction. Both pictures show Grad-CAM. The DFF results are in the plots.

*Use the top row of the grid. In column one, compare the left endpoints, then follow the lines right.*

We measured how often pixels inside the outline scored higher than background pixels. With frozen encoders, EchoCare led on Grad-CAM, 0.76 versus 0.40. After tuning, both scores were near chance.

> **If asked · What is pixel AUROC?** Within each image we compare lesion pixels with background pixels on a 96 × 96 grid, then average the image scores. The unit here is a pixel pair within a scan. Diagnostic AUROC compares cases. Frozen ResNet-50 had 50 valid maps because Case 123 had no positive Grad-CAM signal.

*Point to the frozen endpoints in column two and the red dotted line at 0.81.*

DFF asks a different question. Can we recover lesion location from the features themselves? ResNet-50 narrowly led, 0.76 versus 0.70. So even when its Grad-CAM highlighted other tissue, ResNet-50’s features still contained location information. A map that simply favored the image center scored 0.81, higher than either method for both frozen classifiers. That makes it hard to separate image evidence from a tendency to highlight the center. What else did the models learn about the lesion?

> **If asked · How does DFF work?** Deep Feature Factorization groups patterns that activate together. We learned three factors from training features using nonnegative matrix factorization. Validation masks identified the factor with the best mean pixel AUROC. We kept that choice fixed for testing. Recovering location from a feature does not prove the classifier relied on it.
>
> **If asked · How narrow was the lead?** Frozen ResNet-50 led on DFF by 0.066 (paired 95% CI 0.007 to 0.128). Frozen EchoCare led on Grad-CAM by 0.355 (0.270 to 0.439). The center baseline uses a fixed bright spot in the middle of every scan. Its high score shows how far location bias alone can go.

## 3:40–4:35 | Result 4 · From shape to agreement

*Left heatmap. Trace the irregular-shape row across all eight columns.*

Using each encoder’s features, a linear probe predicted whether the radiologist labeled a lesion irregular. AUROCs ranged from 0.74 to 0.88 across all eight settings.

> **If asked · What counts as irregular?** We grouped round and oval lesions together and compared them with irregular lesions. Shape describes the overall form. Margin describes the boundary. A linear probe learns to predict one label while the encoder stays fixed.
>
> **If asked · Why nine BI-RADS traits?** We selected nine ultrasound descriptors with enough examples to study. They were irregular shape, non-circumscribed margin, indistinct margin, spiculated margin, microlobulated margin, hypoechogenicity, posterior shadowing, posterior enhancement and halo. Calcifications and skin thickening each had only three positive test cases.

*Middle heatmap. Point to indistinct margin at the top and halo at the bottom.*

We then trained a separate classifier to score malignancy. With TCAV, we found that its score rose as features shifted toward a halo or an indistinct margin. We saw this in all eight settings.

> **If asked · What is TCAV?** Testing with Concept Activation Vectors measures sensitivity to a concept. Think of two arrows in feature space. One points toward scans with a halo, a rim around the lesion. The other points toward higher malignancy scores. Our version measures how closely those arrows point in the same direction. An indistinct margin means the boundary is hard to trace.
>
> **If asked · What does a red cell mean?** We fit two logistic regressions on the 201 training and validation cases, one for the trait and one for malignancy. We averaged the cosine similarity over 20 resampled concept directions. Positive means the probe score rises in that direction, negative means it falls, and near zero means little linear sensitivity. A value of 0.30 is an alignment score, not a 30% increase in cancer risk.
>
> **If asked · Why a separate probe?** U-Net and SAMUS produce masks. A common malignancy probe lets us ask the same question of all four encoders. These results describe their learned features. They cannot establish which traits the original diagnostic classifiers used.
>
> **If asked · Why only six rows?** We balanced trait present versus absent within each diagnosis to reduce confounding. Irregular shape, non-circumscribed margin and spiculated margin had fewer than five cases in at least one subgroup. We left them out of adjusted TCAV. Gray cells mark nonsignificant results among the traits we could test.
>
> **If asked · How did you test alignment?** We compared the 20 alignments with 27 obtained from shuffled trait labels using Welch’s t-test and a Bonferroni cutoff of 0.05/9. Both highlighted traits passed in all eight settings. The resamples come from the same cohort, so independent validation remains important.

*Right panel. Point to the agreement bars, then the SHAP sentence beside them.*

Did the predicted traits match the radiologist’s labels? Average agreement was limited, with Cohen’s kappa from 0.19 to 0.35. Yet SHAP ranked irregular shape first in both fine-tuned concept models. A trait can influence a prediction even when the model sometimes misidentifies it.

> **If asked · What is a CBM?** Our concept bottleneck model makes a diagnosis in two steps. First, it estimates how likely each of nine BI-RADS traits is to be present. Then a logistic regression uses only those nine probabilities to estimate malignancy. We call this a bottleneck because all the image information reaching the diagnosis must pass through those traits. The bars on the right evaluate the first step.
>
> **If asked · Why Cohen’s kappa?** It adjusts agreement for the matches expected by chance given how often each side uses each label. If a trait is absent 90% of the time, always saying “absent” gives 90% agreement but κ = 0. Perfect agreement gives κ = 1. We averaged nine trait-specific kappas per setting.
>
> **If asked · Why can probe AUROC be high when κ is low?** AUROC rewards ranking positive cases above negative ones. Kappa measures yes/no matches after choosing a threshold. The shape AUROC is for one trait, while mean κ covers nine.
>
> **If asked · What does SHAP explain?** SHAP (SHapley Additive exPlanations) explains the second step. Start with the CBM’s average prediction on our reference data. For one scan, SHAP tells us how much each predicted trait moves the score up or down from that baseline. Add all nine contributions to the baseline and you recover the model’s prediction.
>
> **If asked · Can you show me an example?** *Point back to Case 70 in Result 3. The pictures show Grad-CAM. These numbers come from a separate analysis of the same scan using the CBM built on fine-tuned ResNet-50 features.*
>
> The baseline malignancy probability was **48.34%**. The model gave irregular shape a **99.36%** chance of being present. That raised the malignancy estimate by **3.33 percentage points**. An indistinct margin added **2.52 points**. Other contributions largely canceled those increases. After all nine traits, the estimate was **48.80%**.
>
> **If asked · How can halo be positive in TCAV but negative in Case 70?** TCAV asks what happens to a separate malignancy probe’s score as the features move toward a halo. For fine-tuned ResNet-50, the direction was positive (cosine **+0.107**). SHAP asks what the CBM did with the halo estimate for this scan. It predicted only **0.01%** probability of a halo, well below the reference average of **22.78%**. That lowered the CBM’s malignancy estimate by **0.89 percentage points**. A model can be sensitive to a trait even when a particular scan shows little evidence of it.
>
> **If asked · Why did SHAP highlight irregular shape while TCAV highlighted halo and indistinct margin?** SHAP ranked traits by their average absolute contribution to CBM predictions across test cases, measured in log-odds. Irregular shape ranked first in both fine-tuned CBMs. TCAV highlighted two traits that consistently aligned with higher probe scores across all eight settings. We could evaluate only six traits in adjusted TCAV because some subgroups were too small. Irregular shape was one of the three omitted traits, so TCAV never ranked it against halo.

## 4:35–5:00 | Close · What should we test next?

*Return to the bold conclusion above Result 4, then point to Future Directions.*

Fine-tuning improved segmentation. For diagnosis, the two localization methods favored different frozen classifiers. And even when models encoded shape, agreement with radiologists remained limited. Next we’d test external scans with comparable location cues and training budgets, and compare model agreement with how often independent radiologists agree with each other.

> **If asked · Why multiple readers?** Several radiologists would independently label the same scans. Their agreement would help us interpret how much disagreement reflects ambiguity in the traits themselves.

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

## Additional questions after the talk

- **How large were the original images?** Across the 252 lesion scans, widths ranged from 363 to 1,024 pixels and heights from 289 to 618 pixels. We counted 52 distinct width–height pairs in the original-image annotations for the 150 training, 51 validation and 51 test cases. For example, Case 70 was 623 pixels wide and 526 pixels high. We aligned the masks and used three-channel inputs of 224 × 224 for ResNet-50 and 256 × 256 for the other models.

- **What else is in Figure 3?** From left to right: Grad-CAM localization, DFF localization, malignancy-probe AUROC, mean descriptor-probe AUROC, adjusted TCAV alignment, and concept-model agreement. The gray chance line and red center prior apply to localization. Compare printed values because the panels have different axis ranges. U-Net’s malignancy-probe AUROC rose from 0.75 to 0.90 after segmentation fine-tuning.
- **How large was the DFF–Dice reversal?** For fine-tuned U-Net and SAMUS respectively, DFF pixel AUROC was 0.975 and 0.643; Dice was 0.802 and 0.862. The paired Dice difference favoring prompted SAMUS was 0.060 (95% CI 0.012 to 0.118).
- **Did pretraining cause the differences?** Model families differed in architecture and training budget. In addition, frozen U-Net trained its decoder and frozen SAMUS had no BrEaST training. Interpret the comparisons as results for these model configurations.
- **Where do the results come from?** The four figures use the project’s final-results extraction notebook. Result 1 was re-rendered to keep the confidence interval label visible. The illustrative case beside Figure 3 comes from the Grad-CAM experiment. Dataset: [BrEaST, The Cancer Imaging Archive](https://doi.org/10.7937/9WKK-Q141).

## Data and method references

The poster lists short citations. The papers below introduce the methods; the reported numbers come from this project’s BrEaST experiments. In particular, the project’s adjusted TCAV analysis measures alignment with a separately fitted malignancy probe.

- **Data.** BrEaST breast ultrasound scans and clinical annotations. The Cancer Imaging Archive, CC BY 4.0. [Dataset record](https://doi.org/10.7937/9WKK-Q141).
- **Grad-CAM.** Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV, 2017. [Paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf).
- **Deep feature factorization.** Collins E, Achanta R, Süsstrunk S. *Deep Feature Factorization for Concept Discovery.* ECCV, 2018. [Paper](https://arxiv.org/abs/1806.10206).
- **Linear probing.** Alain G, Bengio Y. *Understanding Intermediate Layers Using Linear Classifier Probes.* arXiv:1610.01644, 2016. [Paper](https://arxiv.org/abs/1610.01644).
- **TCAV.** Kim B, Wattenberg M, Gilmer J, Cai C, Wexler J, Viégas F, Sayres R. *Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV).* ICML, 2018. [Paper](https://proceedings.mlr.press/v80/kim18d.html).
- **Concept bottleneck models.** Koh PW, Nguyen T, Tang YS, Mussmann S, Pierson E, Kim B, Liang P. *Concept Bottleneck Models.* ICML, 2020. [Paper](https://proceedings.mlr.press/v119/koh20a.html).
- **SHAP.** Lundberg SM, Lee SI. *A Unified Approach to Interpreting Model Predictions.* Advances in Neural Information Processing Systems 30, 2017. [Paper](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
