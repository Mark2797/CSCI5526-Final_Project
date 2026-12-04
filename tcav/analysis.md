# TCAV — Results and Interpretation

This report summarizes the executed `tcav.ipynb` (setup in `EXPERIMENT_SETUP.md`). For **18 encoder configurations** and **5 layers**, we test whether 9 radiologist BI-RADS concepts point in the direction that increases the malignancy score. All directions are fitted on the **201 train + validation cases**; the 51 test cases are used only to report the malignancy head's AUROC.

**How to read the metric.** *Sensitivity* = cos(CAV, malignancy direction). Values > 0 mean the concept pushes toward malignant; ≈ 0 means no relationship; < 0 means it pushes toward benign. Random (shuffled-label) CAVs have cosines of about 0 ± 0.06–0.08, so values well above this range indicate a real association.

**Standard vs deconfounded.** Because BI-RADS concepts are strongly correlated with malignancy in BrEaST, a *standard* CAV partly learns malignancy itself. The *deconfounded* CAV weights the four (concept × diagnosis) cells equally and asks whether a concept still aligns with malignancy **among lesions with the same diagnosis**. Irregular shape, margin not circumscribed and spiculated margin cannot be deconfounded (a cell has < 5 train + validation cases).

## Sanity check: the malignancy heads are faithful

The linear malignancy head reproduces the project's frozen-encoder results (test AUROC: frozen OpenUS **0.840**, frozen EchoCare **0.831**, as in `foundation_frozen/`). For frozen encoders the explained model is therefore the same frozen-feature classifier used elsewhere in the project; for fine-tuned encoders it is a linear surrogate of the original head.

![TCAV heatmap, final layer](results/tcav_heatmap_final.png)

## Finding 1 — Without deconfounding, almost every concept aligns with malignancy

At the final layer, **8 of 9 concepts are significantly positive in all 18 configurations**:

| Concept | Mean sensitivity (standard, final) | Significant configurations |
|---|---:|---:|
| Margin not circumscribed | **0.498** | 18 / 18 |
| Irregular shape | **0.476** | 18 / 18 |
| Indistinct margin | **0.407** | 18 / 18 |
| Halo | 0.333 | 18 / 18 |
| Spiculated margin | 0.305 | 18 / 18 |
| Posterior shadowing | 0.213 | 18 / 18 |
| Microlobulated margin | 0.193 | 18 / 18 |
| Hypoechoic | 0.163 | 18 / 18 |
| Posterior enhancement | −0.010 | 5 / 18 |

This pattern is expected but **not sufficient** evidence of concept use, because these concepts are themselves strong markers of malignancy in BrEaST.

## Finding 2 — After deconfounding, halo and indistinct margin remain robust

Among the six testable concepts, deconfounding reduces sensitivity to roughly **60–73%** of the standard value, but most effects survive:

| Concept | Mean sensitivity (deconfounded, final) | Significant configurations |
|---|---:|---:|
| Indistinct margin | **0.272** | 17 / 18 |
| Halo | **0.245** | **18 / 18** |
| Microlobulated margin | 0.142 | 17 / 18 |
| Posterior shadowing | 0.133 | 16 / 18 |
| Hypoechoic | 0.105 | 16 / 18 |
| Posterior enhancement | −0.029 | 8 / 18 (mixed sign) |

**Halo** and **indistinct margin** are the most consistent concept directions: even when diagnosis is held fixed, lesions with these features lie further along each encoder's malignancy direction. Hypoechogenicity, which is common in both benign and malignant lesions, has the smallest positive effect and is not significant for SAMUS (pretrained or fine-tuned).

**Posterior enhancement** is negative in 14/18 configurations, most clearly for OpenUS (−0.13 pretrained, −0.14 fine-tuned), consistent with its BI-RADS association with benign, fluid-containing lesions. The sign is not uniform (e.g., fine-tuned SAMUS +0.16), so this effect is model-dependent.

## Finding 3 — End-to-end classification fine-tuning weakens concept alignment

Mean standard sensitivity over the 9 concepts at the final layer:

| Encoder | Frozen / pretrained | Fine-tuned | Head test AUROC (fine-tuned) |
|---|---:|---:|---:|
| ResNet-50 (ImageNet) | 0.316 | **0.132** | 0.861 |
| EchoCare | 0.305 | **0.162** | 0.776 |
| U-Net / ResNet-34 (ImageNet) | 0.306 | 0.293 | 0.882 |
| SAMUS | 0.358 | **0.453** | 0.679 |

Fine-tuned ResNet-50 and fine-tuned EchoCare have the lowest alignment, together with ResNet-50 trained from scratch (**0.084**). Fine-tuned ResNet-50 nevertheless has one of the highest malignancy AUROCs (0.861): its malignancy direction separates benign from malignant well while being **less aligned with radiologist concept directions** — the "right answer, possibly for different reasons" situation the proposal set out to detect. Segmentation fine-tuning (SAMUS, U-Net) preserves or increases alignment.

**High alignment does not imply high accuracy:** fine-tuned SAMUS has the highest alignment (0.453) but one of the lowest malignancy AUROCs (0.679).

## Interpretation limits

- **Linear surrogate head.** TCAV is computed on saved encoder features with a logistic-regression malignancy head. For fine-tuned models this approximates, but is not, the original network head; a gradient-based TCAV on the fine-tuned checkpoints would be a useful follow-up.
- **Effect size over p-values.** The t-test treats bootstrap CAVs as independent samples, which is liberal: effects as small as 0.025 reach significance. Sensitivities below about 0.05 should be treated as negligible even when flagged significant.
- **Alignment, not causation.** A positive sensitivity shows that a concept direction and the malignancy direction coincide in feature space, not that the model causally relies on the concept.
- **Data limits.** 201 fitting cases; three concepts cannot be deconfounded; radiologist concept labels are subjective. OpenUS and UltraSam may have seen BrEaST during pretraining; fine-tuned USFM (\*) was trained with the 197-d pooling bug.
- **Cross-architecture comparison.** Feature dimensionality differs (256–2048), which can affect cosine magnitudes; compare configurations of the same architecture first.

*Source: `results/tcav_scores.csv` and `results/tcav_heatmap_final.png`, generated by `tcav.ipynb`; values rounded.*