# Linear Probing — Clinical Concept Decodability

This report summarizes the executed `training.ipynb` and `evaluation.ipynb`. The experiment compares **18 encoder configurations**: 12 foundation variants (six pretrained + six fine-tuned) and six baseline variants (ImageNet-frozen and ImageNet-fine-tuned ResNet-50/U-Net encoders, plus two trained-from-scratch encoders). **Random frozen** baselines have been removed.

The **47 probe targets are not 47 original Excel columns**: they include original BrEaST clinical annotations and binary indicators expanded from recorded categories, such as `margin__spiculated` or `shape_irregular`. Five depths are probed per configuration (**4,230 trained heads**). Each target uses its own stratified cross-validation over the canonical **train + validation cases (201)** for regularization and layer selection; final test evaluation uses the **same 51 held-out cases** for every configuration. Segmentation encoder features are extracted **without any prompt**.

## Clinical image descriptors

For an interpretable comparison, the table below averages **12 binary ultrasound image-descriptor AUROCs** rather than averaging all 47 targets indiscriminately. It is a *descriptive* mean across correlated, unevenly supported clinical concepts—not a validated composite metric or a test of significance. The multiclass Shape/Echogenicity/Posterior Features targets and non-image metadata are evaluated separately in the notebook.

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
| ResNet-50 (random init.) | — | — | 0.735 |
| U-Net / ResNet-34 (random init.) | — | — | 0.629 |

**Key findings.** Pretrained UltraSam has the highest mean across these twelve descriptors (0.776); fine-tuned USFM (0.766) and OpenUS (0.757) are close. Fine-tuning is **not uniformly beneficial for concept decodability**: OpenUS improves on **11 of 12** individual descriptors, but the mean falls for EchoCare and UltraSam. ImageNet ResNet-50 and U-Net encoders are competitive, so ultrasound-specific pretraining is **not universally superior** across these concepts. These are descriptive rankings, not statistically established differences between models.

Individual concepts tell a more specific story (best selected-layer test AUROC among all configurations): **irregular shape** 0.875 (fine-tuned SAMUS), **spiculated margin** 0.889 (fine-tuned UltraSam and frozen ImageNet U-Net, rounded), **hypoechoic echogenicity** 0.835 (pretrained USFM), and **posterior enhancement** 0.924 (pretrained USFM). This suggests that different encoders preserve different radiological cues; no single model dominates every concept.

![Foundation encoder concept decodability](results/evaluation/concept_decodability_foundation.png)

![Baseline encoder concept decodability](results/evaluation/concept_decodability_baseline.png)

## Malignancy: a cross-task representation finding

Here **malignancy AUROC comes from a newly fitted, validation-selected linear probe**, not the original model's classification head or segmentation output.

| Encoder / source | Original representation | After task training |
|---|---:|---:|
| U-Net / ResNet-34 (ImageNet) | 0.755 (frozen) | **0.897** (fine-tuned) |
| ResNet-50 (ImageNet) | 0.752 (frozen) | **0.863** (fine-tuned) |
| EchoCare | **0.808** (pretrained) | 0.790 (fine-tuned) |
| OpenUS† | 0.768 (pretrained) | 0.781 (fine-tuned) |
| USFM | 0.753 (pretrained) | 0.779 (fine-tuned) |

The strongest observed malignancy probe is on the **fine-tuned U-Net encoder** (AUROC 0.897). This is informative because the U-Net was trained for segmentation: its intermediate representation can nevertheless be linearly decoded for benign/malignant status. It **does not mean** the original U-Net automatically diagnoses malignancy, nor can its score be equated to a separately trained classification head.

## Reliability and interpretation

- **Four targets lack complete held-out class coverage**, including multiclass `posterior_features`, `tissue_composition`, and rare binary interpretation/diagnosis labels. Their class-dependent metrics are undefined where appropriate; they were **not** imputed. Some original rare classes were excluded from the training CV plan consistently for all models.
- **Data-driven layer selection uses CV only**, not test performance. Best-layer scores are still noisy on a 51-case test set; small subgroup counts and correlated labels make apparent rankings unstable.
- **Clinical concepts vs. other metadata:** prioritize image-visible features (shape, margin, echogenicity, posterior effects, halo, calcifications, skin thickening). Age, symptoms, verification, interpretation, and diagnosis should not be interpreted as directly visible image findings.
- **Decodability is not causal reliance:** a high probe AUROC means information is linearly recoverable from an encoder, not that its original clinical decision *uses* that concept. Attribution or concept-intervention experiments are needed for that claim.
- **Fairness caveats:** architecture, input preprocessing, and pretraining corpora differ; OpenUS and UltraSam have possible BrEaST pretraining exposure. Results therefore support nuanced representation comparisons, not a definitive external-generalization ranking.

*Source: executed linear-probing training and evaluation notebooks; values rounded. Full per-layer metrics, paired intervals, concept scores and other targets are in `results/evaluation/`.*
