# Grad-CAM — Results and Interpretation

This report summarizes the executed `grad_cam.ipynb` (setup in `EXPERIMENT_SETUP.md`). For **7 trained classifiers**, Grad-CAM maps of the malignancy logit on the **51 test cases** are compared with the radiologist's lesion outlines.

**How to read the metric.** *Pixel AUROC* is the probability that a random lesion pixel receives more malignancy evidence than a random background pixel, computed per image and averaged. 0.5 means no preference for the lesion; values below 0.5 mean the evidence avoids it.

## Sanity checks

- **Same classifiers as evaluated.** Every rebuilt classifier reproduces its saved test probabilities (max |Δ| ≤ 4.4 × 10⁻⁶) and its test AUROC exactly.
- **Correct implementation.** The Grad-CAM implementation matches `pytorch-grad-cam` (correlation 1.0000, all models and both stages).
- **Maps depend on the trained weights.** Re-initializing the head and last stage drops the correlation with the original maps to ρ = −0.18 to 0.08 for every model. With only the head randomized, ρ is 0.06–0.31 for most models. The exception is **ResNet-50 scratch (ρ = 0.62)**, whose maps are partly driven by image structure rather than the learned head.
- **Resolution is not the limit.** The lesion mask itself, reduced to the 7 × 7 feature grid, still scores **0.995**.

## Finding 1 — The classifiers' malignancy evidence is mostly not on the lesion

![Lesion localization](results/figures/01_lesion_localization.png)

| Configuration | Test AUROC (diagnosis) | Grad-CAM pixel AUROC (`stage_4`, 95% CI) | Energy enrichment |
|---|---:|---:|---:|
| **EchoCare (pretrained)** | 0.829 | **0.759** (0.708–0.800) | **2.33** |
| ResNet-50 ImageNet (fine-tuned) | 0.855 | 0.565 (0.485–0.648) | 1.82 |
| RadImageNet (fine-tuned) | 0.548 | 0.550 (0.488–0.613) | 1.11 |
| ResNet-50 scratch (fine-tuned) | 0.715 | 0.541 (0.475–0.605) | 0.99 |
| EchoCare (fine-tuned) | 0.755 | 0.522 (0.467–0.574) | 0.97 |
| RadImageNet (pretrained) | 0.698 | 0.496 (0.439–0.557) | 0.91 |
| ResNet-50 ImageNet (frozen) | 0.806 | **0.404** (0.343–0.468) | 0.59 |
| *Reference: centred Gaussian, no model* | — | *0.814* | *1.78* |
| *Reference: lesion mask at 7 × 7 (ceiling)* | — | *0.995* | — |

- **Only one classifier clearly favours the lesion:** pretrained EchoCare. Five are within chance.
- **Frozen ResNet-50 ImageNet points away from the lesion**: its CI lies entirely below 0.5, even though its diagnostic AUROC is 0.806.
- **No classifier beats a centred blob that uses no model at all** (0.814). The proposal's first question, *"is the model actually looking at the tumour?"*, gets a mostly negative answer: the classifiers reach their AUROCs largely from evidence spread across the surrounding image.
- **`stage_3` maps are no better** (0.30–0.49, none above chance). Fine-tuned RadImageNet's `stage_3` evidence clearly avoids the lesion (0.295).

## Finding 2 — The features can localize the lesion; the decision does not use that

The orange diamonds in the figure are the DFF lesion factors for the same encoders. DFF searches the encoder's features for a factor that best matches lesions, selected on validation. Two encoders show a large gap between what their features *can* do and what the decision *uses*:

| Encoder | DFF lesion factor | Grad-CAM of the decision |
|---|---:|---:|
| ResNet-50 ImageNet (frozen) | 0.764 | 0.404 |
| RadImageNet (fine-tuned) | 0.783 | 0.550 |

The lesion is represented in these features, but the malignancy head relies on other directions. EchoCare (pretrained) is the one case where the decision's evidence (0.759) is at least as lesion-focused as the best DFF factor (0.698).

## Finding 3 — Fine-tuning moves the evidence, in opposite directions for different encoders

| Paired comparison (`stage_4`) | Δ pixel AUROC (95% CI) |
|---|---:|
| ResNet-50 ImageNet: fine-tuned − frozen | **+0.158** (+0.083 to +0.231) |
| EchoCare: fine-tuned − pretrained | **−0.237** (−0.301 to −0.172) |
| RadImageNet: fine-tuned − pretrained | +0.054 (−0.034 to +0.149) |
| ResNet-50 fine-tuned: ImageNet − scratch | +0.020 (−0.080 to +0.120) |

These shifts follow the diagnostic results:
- **ResNet-50:** fine-tuning raised AUROC (0.806 → 0.855) *and* moved its evidence onto the lesion.
- **EchoCare:** fine-tuning lowered AUROC (0.829 → 0.755) *and* moved its evidence off the lesion.

This gives a concrete, image-level account of the project's "frozen ultrasound models beat their fine-tuned versions" result. At least for EchoCare, fine-tuning on 150 cases replaced lesion-focused evidence with diffuse context.

## Finding 4 — When the evidence is on the lesion, it concentrates on the lesion and its boundary, not the posterior region

![Region attention](results/figures/02_region_attention.png)

Enrichment = share of Grad-CAM mass in the region ÷ share of image area (1 = no preference):

| Configuration | Core | Margin band | Posterior | Other |
|---|---:|---:|---:|---:|
| EchoCare (pretrained) | **2.19** | **2.13** | 0.68 | 0.91 |
| ResNet-50 ImageNet (fine-tuned) | **3.15** | **1.65** | 0.87 | 0.91 |
| All other configurations | 0.71–1.18 | 0.69–1.07 | 0.80–1.13 | 0.96–1.04 |

- **The two lesion-focused classifiers** put their evidence on the lesion core and the band around its boundary, where BI-RADS margin and halo are judged.
- **No classifier emphasizes the region below the lesion.** Posterior enrichment is at most 1.13, so posterior acoustic features (shadowing, enhancement) do not appear as a spatially distinct cue.
- **For all models, 67–77% of the evidence lies in the "other" region** (74% of the image area).

## Finding 5 — Evidence is more lesion-focused for malignant lesions in the ResNet baselines

| Configuration | Benign cases | Malignant cases |
|---|---:|---:|
| ResNet-50 ImageNet (fine-tuned) | 0.487 | **0.680** |
| ResNet-50 scratch (fine-tuned) | 0.487 | 0.624 |
| ResNet-50 ImageNet (frozen) | 0.355 | 0.479 |
| EchoCare (pretrained) | 0.761 | 0.757 |

- **ResNet-50 baselines:** for malignant cases the evidence sits more on the lesion; for benign cases it is diffuse.
- **Pretrained EchoCare** is lesion-focused for both diagnoses.
- **Correct vs misclassified:** there is no consistent difference (`localization_by_group.csv`). Looking at the lesion does not by itself make a prediction right.

## Examples

![Examples](results/figures/04_examples.png)

## Limitations

- `stage_4` maps have 7–8 cells per side, so the margin and posterior regions are approximate. The 7 × 7 ceiling (0.995) shows that this limits fine detail, not the main result.
- The lesion mask is a proxy. Context outside it, such as surrounding tissue distortion, can be clinically relevant. "Other" covers 74% of the image, so diffuse evidence is not necessarily wrong, only not lesion-specific.
- Grad-CAM shows association with the decision, not causation. At `stage_4` it equals CAM for these linear heads.
- 51 test cases; intervals describe case sampling only.
- USFM and OpenUS are not included (see the transformer-explainability experiment). None of the models here is affected by the USFM pooling bug or by possible BrEaST pretraining exposure.
