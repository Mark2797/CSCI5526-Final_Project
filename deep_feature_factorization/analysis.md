# Deep Feature Factorization — Results and Analysis

## Experiment overview

We applied **Deep Feature Factorization (DFF)** to spatial encoder representations from **18 configurations**: 12 ultrasound foundation-model configurations and six ResNet-50/U-Net baselines. For each encoder, a shared non-negative matrix factorization (NMF) basis was fitted using training images only. The factor with the highest mean **validation pixel AUROC** against radiologist lesion masks was selected and evaluated on the **51 held-out test cases**.

All reported results below use the deepest sampled spatial stage (`layer_4`). **NMF rank 3 (k=3) is the primary analysis; rank 5 is a sensitivity check.** DFF is an exploration of spatial representations—not an additional diagnosis or segmentation predictor.

## How to interpret the heatmap evaluation

DFF produces **continuous factor-activation heatmaps**, not lesion masks. Each encoder's NMF basis is fitted without lesion labels using training images. The **validation masks are then used to identify which factor is most lesion-associated**: of the `k` factor maps, choose the one with the highest average validation pixel AUROC and keep that factor fixed for the held-out test set. This selection step makes the *lesion-factor identification* validation-guided, even though the factorization itself is unsupervised.

For each test case, resize the factor map and the radiologist mask to **96 × 96** and calculate pixel AUROC using the mask as binary lesion/background labels and the heatmap intensities as continuous scores. This is the probability (with ties weighted by one-half) that a randomly chosen lesion pixel receives a higher score than a background pixel. **The reported AUROC is the average of per-case AUROCs across 51 test images**, not accuracy at a fixed threshold, a pooled-pixel AUROC, Dice, or IoU. Thus, **0.975** for fine-tuned U-Net indicates strong lesion-versus-background *ranking*, not a 97.5%-accurate segmentation.

A high ranking score may still produce a broad highlight: fine-tuned U-Net's **top-20% precision was 0.239** even though its **top-20% recall was 0.962**. The maps highlight many pixels outside the lesion while covering most lesion pixels. Inspect qualitative factor galleries alongside the quantitative metrics; a selected factor is a **lesion-associated activation pattern**, not automatically an identifiable BI-RADS concept or causal explanation of a diagnosis.

## Key findings

**Segmentation encoders yielded the clearest lesion-associated factors.** At k=3, the fine-tuned ImageNet U-Net achieved the highest test pixel AUROC (**0.975**, 95% case-bootstrap CI **0.960–0.987**), followed by fine-tuned UltraSam (**0.952**, CI **0.939–0.964**) and pretrained UltraSam (**0.950**). U-Net's selected factor concentrated approximately **5.19×** as much normalized heatmap energy inside the lesion as would be expected from its area; its top-20%-activation region covered **96.2%** of annotated lesion pixels on average. These values describe heatmap localization, **not** segmentation Dice or detection performance.

**Fine-tuning had strongly model-dependent effects.** RadImageNet and ImageNet U-Net became substantially more lesion-localizing, while EchoCare and ImageNet ResNet-50 became less so. UltraSam changed little from its already strong pretrained result. Notably, these trends need not match the models' original classification or prompted-segmentation performance.

### Frozen/pretrained versus fine-tuned (k=3)

| Encoder | Before AUROC | After AUROC | Paired Δ AUROC (95% CI) |
|---|---:|---:|---:|
| U-Net / ResNet-34 (ImageNet) | 0.859 | **0.975** | **+0.117** (+0.073, +0.162) |
| UltraSam | 0.950 | **0.952** | +0.003 (−0.003, +0.008) |
| RadImageNet | 0.494 | **0.783** | **+0.289** (+0.216, +0.359) |
| USFM | 0.679 | **0.722** | +0.043 (+0.016, +0.074) |
| SAMUS | **0.649** | 0.643 | −0.006 (−0.015, +0.002) |
| OpenUS | **0.541** | 0.487 | **−0.054** (−0.078, −0.030) |
| ResNet-50 (ImageNet) | **0.764** | 0.691 | **−0.073** (−0.137, −0.003) |
| EchoCare | **0.698** | 0.495 | **−0.203** (−0.269, −0.135) |

*Bold Δ values indicate that the reported paired bootstrap interval excludes zero. These are exploratory model-specific comparisons, not multiple-comparison-adjusted significance claims. “Before” denotes frozen ImageNet baselines or pretrained foundation encoders.*

For the **scratch-trained baselines**, k=3 test pixel AUROC was **0.939** for U-Net and **0.565** for ResNet-50. This further suggests that a segmentation training objective—rather than ultrasound-specific pretraining alone—can yield features that spatially track lesions. It does **not** isolate architecture, pretraining data, and task as independent causal factors.

## Sensitivity to factor count

Changing NMF rank affected some encoders substantially:

| Configuration | k=3 AUROC | k=5 AUROC |
|---|---:|---:|
| Fine-tuned OpenUS | 0.487 | **0.660** |
| Fine-tuned EchoCare | 0.495 | **0.619** |
| Frozen ImageNet ResNet-50 | 0.764 | **0.803** |
| Fine-tuned ImageNet U-Net | **0.975** | 0.937 |
| Fine-tuned UltraSam | **0.952** | 0.952 |

A larger rank can separate mixed spatial patterns but does not consistently improve localization. Consequently, results should be compared **within a fixed rank**; do not select the better rank after inspecting test scores.

## Interpretation and limitations

- **What DFF establishes:** Some shared encoder activation patterns can be spatially associated with radiologist-annotated lesions. The selected factors were identified using validation masks, so this is *validation-guided concept localization*, not proof that NMF independently discovered a named radiological concept.
- **What it does not establish:** A strong lesion-associated factor does not show that the original model relies on that factor to diagnose malignancy, nor that its DFF heatmap is an automatic segmentation mask.
- **Task and architecture matter:** U-Net was trained using segmentation masks, whereas classification encoders were optimized for different objectives. SAMUS's relatively weak DFF score does not contradict good point-prompted segmentation: the mask decoder and oracle point are absent from this encoder-only analysis.
- **Activation preprocessing matters:** Negative activations were clipped to zero before NMF. This affected roughly **87%** of sampled `layer_4` SAMUS activations and 42–54% for several other foundation models, potentially altering which factors can be recovered.
- **Generalization limits:** The test set has only 51 cases, factor selection was validation-guided, and only `layer_4` and ranks 3/5 were studied. Possible BrEaST pretraining overlap (especially UltraSam and OpenUS) further limits strong cross-model ranking claims.

## Visual inspection

The galleries below are helpful for judging whether selected factors follow the lesion across individual images, emphasize background artifacts, or vary with lesion appearance. **Factor IDs are arbitrary and cannot be matched by index across encoders.**

- [Fine-tuned ImageNet U-Net gallery](results/evaluation/galleries/baseline_fine_tuned_unet_resnet34_imagenet_layer_4_k3.png)
- [Fine-tuned UltraSam gallery](results/evaluation/galleries/foundation_fine_tuned_ultrasam_layer_4_k3.png)
- [Fine-tuned EchoCare gallery](results/evaluation/galleries/foundation_fine_tuned_echocare_layer_4_k3.png)
- [All-model localization overview](results/evaluation/test_localization_overview.png)

**Reproducibility:** All figures and metrics are generated by `training.ipynb` and `evaluation.ipynb`. Source tables are `results/evaluation/selected_factors_summary.csv`, `paired_differences.csv`, `selected_factor_test_cases.csv`, and `all_factor_test_metrics.csv`. The analysis is based on those saved results from the shared [Google Drive experiment folder](https://drive.google.com/drive/folders/1hsQgW8v53lyza9HrWbTS7HtnwvQLI7iA?usp=drive_link).
