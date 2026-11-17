# Linear Probing — Clinical Concept Decodability

## Research question and evaluation protocol

**Question:** Which BrEaST annotations can be linearly decoded from the models' image-encoder representations, and how does task-specific fine-tuning affect that information?

The analysis covers **18 encoder configurations**: six foundation models (USFM, EchoCare, OpenUS, RadImageNet, SAMUS, and UltraSam), each **pretrained and fine-tuned**; plus ResNet-50 and U-Net/ResNet-34 with **ImageNet-frozen, ImageNet-fine-tuned, and randomly initialized then trained-from-scratch** configurations. There is **no random-frozen baseline**. The **47 prediction targets** are derived from a smaller number of original BrEaST spreadsheet fields; categorical and multilabel annotations generate additional binary indicators, so these are not 47 independent clinical concepts.

For each encoder and target, four intermediate representations and the final representation are probed with a separate linear estimator. The encoder is **frozen during probing**. Regularization and the best representation depth are chosen by **target-specific cross-validation on the 201 train + validation cases**; the selected probe is evaluated on the original **51 held-out test cases**. Segmentation encoders are probed *without* oracle prompts or segmentation decoders. There are **18 × 47 × 5 = 4,230 layer-specific probe fits/configurations** in the nominal design (the actual CV fitting requires additional fold-level fits). The selected-layer test score is not chosen by inspecting the test set.

**Metric boundaries:** binary labels use **AUROC** (and AUPRC with its prevalence baseline); multiclass labels use **balanced accuracy**; age uses **MAE in years and R²**. These metrics must not be averaged together. AUROCs of different binary targets may be summarized descriptively, but the targets are correlated and unevenly supported.

### What the target groups mean

| Saved group | Interpretation | Examples | Primary metric |
|---|---|---|---|
| `image_descriptor` | Image-visible radiological attributes | Shape, margin, echogenicity, posterior features, halo, calcifications, skin thickening | Binary AUROC; multiclass balanced accuracy |
| `diagnosis` | Malignancy and diagnosis-category annotations | `malignancy`, `diagnosis__*` | Binary AUROC |
| `assessment` | Radiologist assessment/interpretation | BI-RADS, `interpretation__*` | Binary AUROC or multiclass balanced accuracy |
| `clinical` | Signs, symptoms, verification | `signs__*`, `symptoms__*`, `verification` | Binary AUROC or multiclass balanced accuracy |
| `patient` | Patient metadata | `age` | MAE, R² |

The main representation-analysis comparisons below prioritize the **12 predeclared binary imaging descriptors**. Diagnosis, assessment, other clinical metadata, and age are analyzed separately because not all of these variables are directly observable in ultrasound images.

## Finding 1 — Decodability depends more on the concept than on a single model ranking

The descriptive mean AUROC over the **same 12 binary image descriptors** was:

| Encoder | Pretrained / ImageNet frozen | Fine-tuned | Trained from scratch |
|---|---:|---:|---:|
| USFM | 0.753 | **0.766** | — |
| EchoCare | **0.701** | 0.671 | — |
| OpenUS† | 0.724 | **0.757** | — |
| RadImageNet | 0.666 | **0.671** | — |
| SAMUS | 0.662 | **0.664** | — |
| UltraSam† | **0.776** | 0.756 | — |
| ResNet-50 (ImageNet) | 0.723 | **0.729** | — |
| U-Net / ResNet-34 (ImageNet) | **0.725** | 0.711 | — |
| ResNet-50 (random initialization) | — | — | 0.735 |
| U-Net / ResNet-34 (random initialization) | — | — | 0.629 |

*These are descriptive, **unweighted** averages of 12 target-level AUROCs—not pooled predictions, a validated composite clinical score, or evidence of statistically distinct model ranks. “Trained from scratch” is not the excluded random-frozen baseline. † Potential exposure to BrEaST during foundation pretraining is a concern for OpenUS and UltraSam.*

The leading means—pretrained UltraSam **0.776**, fine-tuned USFM **0.766**, and fine-tuned OpenUS **0.757**—are numerically close. More importantly, the per-target spread within each configuration can be substantial. The `22_report_concept_variability.png` plot shows each descriptor's score distribution across **18 distinct model configurations**; its median and interquartile range summarize **between-model variation**, *not* a confidence interval.

Some morphology-related descriptors (e.g., irregular shape and spiculated margin) have strong individual probes. However, the **test support is uneven**: irregular shape has **33 positives / 18 negatives**, spiculated margin **6 / 45**, posterior shadowing **10 / 41**, while skin thickening and calcifications have only **3 positive cases each**. A high AUROC on the latter targets, or an unexpectedly low AUROC for calcifications, should not be treated as a stable ordering of concept difficulty. A strong probe means the annotation is *linearly decodable* from the representation—not that the original model uses it to make a diagnosis.

![Imaging descriptor AUROC by model and variant](results/visualization/03_imaging_binary_auroc_heatmap.png)

![Between-concept variation and rare-target flags](results/visualization/22_report_concept_variability.png)

![Test-label support for imaging descriptors](results/visualization/23_report_imaging_target_support.png)

## Finding 2 — Foundation models do not consistently outperform task-matched ImageNet baselines

The updated visualization makes **30 prespecified, same-case comparisons**: four fine-tuned *classification* foundation encoders versus **fine-tuned ImageNet ResNet-50**, and two fine-tuned *segmentation* foundation encoders versus **fine-tuned ImageNet U-Net**; each pair is evaluated on five binary targets (malignancy, irregular shape, spiculated margin, posterior shadowing, and BI-RADS ≥ 4).

Here **ΔAUROC = foundation − ImageNet baseline**, with a **paired case-level bootstrap CI** using the same eligible held-out test cases. The notebook executed **750 bootstrap iterations**. Exactly **4 of the 30** *unadjusted* 95% intervals excluded zero:

| Comparison (both fine-tuned) | Target | ΔAUROC | Unadjusted paired 95% CI | Observed direction |
|---|---|---:|---:|---|
| SAMUS − U-Net ImageNet | Malignancy | **−0.218** | [−0.365, −0.081] | U-Net higher |
| UltraSam − U-Net ImageNet | Malignancy | **−0.166** | [−0.316, −0.025] | U-Net higher |
| SAMUS − U-Net ImageNet | Posterior shadowing | **+0.105** | [+0.002, +0.224] | SAMUS higher |
| RadImageNet − ResNet-50 ImageNet | Spiculated margin | **−0.122** | [−0.256, −0.015] | ResNet-50 higher |

The other **26/30 intervals cross zero**; that is *not proof of equivalence*, particularly with a 51-case test set and only **6 positive cases** for spiculated margin. These four findings are **exploratory**, since the intervals are **not adjusted for the 30 simultaneous comparisons**; the posterior-shadowing lower bound (+0.002) is especially borderline. This is **task-family matching, not architecture matching**, and does not isolate the causal contribution of ultrasound-specific pretraining.

The conclusion supported by these comparisons is **no universal foundation-model advantage** on the selected probes—not that foundation pretraining is useless or that an ImageNet baseline wins every target.

![Foundation minus task-matched baseline paired AUROC](results/visualization/19_cross_model_paired_auroc.png)

## Finding 3 — Fine-tuning effects are mixed and concept-dependent

Across the eight models with a pretrained/frozen and fine-tuned pair, and the 12 predeclared binary image descriptors, **96 comparisons** were made. Observed AUROC differences comprise **51 increases, 43 decreases, and 2 unchanged**; only **4 of 96** associated *unadjusted* paired 95% intervals exclude zero. Counting the direction of a point estimate does not constitute a significance test; concepts are also correlated.

| Encoder | Increase / decrease / unchanged (of 12) | Mean ΔAUROC | Paired CIs excluding zero (unadjusted) |
|---|---|---:|---:|
| USFM | 4 / 7 / 1 | +0.013 | 1 (negative) |
| EchoCare | 4 / 7 / 1 | −0.030 | 0 |
| OpenUS | **11 / 1 / 0** | **+0.033** | 1 (positive) |
| RadImageNet | 6 / 6 / 0 | +0.006 | 0 |
| SAMUS | 9 / 3 / 0 | +0.002 | 0 |
| UltraSam | 5 / 7 / 0 | −0.020 | 1 (negative) |
| ResNet-50 ImageNet | 8 / 4 / 0 | +0.006 | 0 |
| U-Net ImageNet | 4 / 8 / 0 | −0.014 | 1 (negative) |

*Mean ΔAUROC is an unweighted descriptive average over 12 correlated image-descriptor targets. CIs shown in the accompanying evaluation refer to individual **target-level paired differences**, not a CI around this mean.*

OpenUS is the clearest example of a **broad but modest** positive pattern: 11/12 directions improve, but only one individual paired interval excludes zero. By contrast, SAMUS improves on 9/12 descriptors with an almost unchanged **mean** (+0.002), showing why counts and average effects must be interpreted together. USFM's positive mean despite decreases on more descriptors likewise illustrates asymmetric target-specific changes. These results do **not** establish catastrophic forgetting or universal gains from fine-tuning.

![Fine-tuning increases, declines, and unchanged descriptors](results/visualization/20_finetuning_direction_summary.png)

![Fine-tuning effects by model and individual descriptor](results/visualization/21_report_finetuning_concept_effects.png)

![Selected target-specific paired intervals](results/visualization/09_selected_paired_binary_ci.png)

## Finding 4 — Segmentation encoders can retain diagnostic information

**Malignancy AUROC here is from a newly trained linear probe**, not from any original classifier or segmentation decoder.

| Encoder representation | Malignancy probe AUROC |
|---|---:|
| **Fine-tuned ImageNet U-Net / ResNet-34** | **0.897** |
| Fine-tuned ImageNet ResNet-50 | 0.863 |
| Pretrained EchoCare | 0.808 |
| Fine-tuned OpenUS | 0.781 |
| Fine-tuned USFM | 0.779 |
| Fine-tuned UltraSam | 0.731 |
| Fine-tuned SAMUS | 0.679 |

The fine-tuned U-Net segmentation encoder has the **highest observed malignancy probe AUROC** among these examples. Its representation contains information a separately trained linear estimator can use to distinguish benign from malignant lesions. The task-matched paired comparisons above provide additional evidence of a higher malignancy probe AUROC for U-Net versus fine-tuned SAMUS and UltraSam, although architecture and objective differences remain confounded.

ImageNet initialization versus **scratch training within the same baseline architecture** offers a more controlled initialization contrast than comparing different architecture families; see `17_imagenet_vs_scratch.png`. Still, probing a segmentation encoder does **not** turn its original segmentation model into a malignancy classifier.

![Held-out malignancy probe AUROCs and model-specific CIs](results/visualization/10_malignancy_probe_ci.png)

![Same-architecture ImageNet versus scratch comparisons](results/visualization/17_imagenet_vs_scratch.png)

## Other targets, layer depth, and coverage

The 47-target catalogue comprises **12 binary + 4 multiclass image-descriptor targets; 10 binary diagnosis targets; 12 binary + 1 multiclass assessment targets; 6 binary + 1 multiclass clinical targets; and 1 patient regression target**. **43/47 targets** have an estimable primary held-out metric under the current evaluation rules.

- **Undefined binary AUROC (zero held-out positives):** `interpretation__mastitis` (**0 positive / 51 negative**) and `diagnosis__pseudoangiomatous_stromal_hyperplasia_pash` (**0 / 40**). These are **undefined**, not chance (0.5) or failure (0.0).
- **Incomplete multiclass test coverage:** `posterior_features` and `tissue_composition` lack classes needed for the saved full multiclass evaluation; they are not assigned fabricated balanced-accuracy scores.
- **Among estimable multiclass targets:** median balanced accuracy across configurations is approximately **0.467 for Shape** (three-class chance-like reference 0.333), **0.298 for BI-RADS** (six-class reference 0.167), and **0.211 for Echogenicity** (six-class reference 0.167). **Verification** has a median balanced accuracy of approximately **0.609** (two-class reference 0.5). Such scores are **not comparable in scale or meaning to a binary AUROC**.
- **Age:** evaluate using MAE (years) and R²; the observed probe MAEs are on the order of **11–15 years**, and several R² values are near or below zero. Age is not a directly annotated imaging descriptor and should be a secondary comparison.
- **Depth:** layer choice is made by train + validation CV. Best layers vary across targets; `layer_1` at one architecture does not represent the same absolute depth as `layer_1` in another. The layer-frequency and fixed-target figures are exploratory, not proof that a concept originated at one layer.

![Other binary clinical and diagnostic targets](results/visualization/04_other_binary_auroc_heatmap.png)

![Multiclass balanced accuracy](results/visualization/11_multiclass_balanced_accuracy.png)

![Age regression MAE and R²](results/visualization/12_age_regression.png)

## Limitations and recommended report framing

1. **Small, unequal test support:** 51 held-out lesion cases overall, with missing clinical annotations and rare positive classes for some targets. Individual rare-label AUROCs and bootstrap intervals can be unstable.
2. **Multiplicity:** many targets, model pairs, and layers are examined. Displayed 95% CIs are **unadjusted**; an interval excluding zero does not establish family-wise significant improvement. Non-crossing intervals are better viewed as candidates for replication.
3. **Representation versus reliance:** linear probing detects *recoverable information*. It cannot show that an original malignancy decision actually *uses* that concept, or that an image-derived correlation is causal.
4. **Confounding:** encoders differ by architecture, input handling, pretraining corpus, and previous task. The paired same-case comparisons control **which test examples are compared**, not these model-level differences. OpenUS and UltraSam may have seen BrEaST during pretraining.
5. **Annotation correlation:** several of the 47 targets are related or expanded from the same original clinical field. An overall average over all targets would implicitly overweight fields expanded into more binary indicators.
6. **No test-set tuning:** ranks, representations, and regularization used in probing are selected during train + validation CV; test AUROC is only used for held-out evaluation and descriptive comparison.

**Recommended core figures for the Final Report:**

| Main claim | Primary figure | Supporting check |
|---|---|---|
| No universal foundation advantage | `19_cross_model_paired_auroc.png` | Same-test-case paired CIs; task-family caveat |
| Fine-tuning is model/concept dependent | `20_finetuning_direction_summary.png` | `09_selected_paired_binary_ci.png`; `21_report_finetuning_concept_effects.png` |
| Concept-specific decodability | `22_report_concept_variability.png` | `03_imaging_binary_auroc_heatmap.png`; `23_report_imaging_target_support.png` |
| Cross-task diagnostic information | `10_malignancy_probe_ci.png` | `17_imagenet_vs_scratch.png` |

**Takeaway:** There is no single clearly superior encoder across the investigated clinical targets. **What is linearly decodable depends on both the concept and the encoder/training setup.** Fine-tuning changes some concepts substantially but does not improve them uniformly, and carefully controlled, same-case comparisons do not establish a general ultrasound-foundation advantage over ImageNet baselines. The segmentation-trained U-Net's malignancy probe is an important *cross-task representation* result, not a claim that the native U-Net performs cancer diagnosis.

### Reproducibility and source tables

- `results/evaluation/best_layers.csv`, `per_layer_metrics.csv`, `paired_differences.csv`, `best_layers_bootstrap_ci.csv`, `target_test_coverage.csv`, and `test_predictions.csv` (used for paired same-case model comparison).
- `results/visualization/cross_model_paired_auroc.csv`, `finetuning_imaging_direction_summary.csv`, `report_concept_variability_summary.csv`, `target_category_evaluability.csv`, and `figure_index.csv` (produced by the visualization notebook, where applicable).
- Figures are under `results/visualization/`. This report is based on the **executed `visualization.ipynb` with 23 generated figures** and the saved evaluation outputs available in that notebook; not an independent refit or an external validation cohort.
