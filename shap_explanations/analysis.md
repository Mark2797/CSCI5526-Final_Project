# SHAP — Results and Interpretation

This report summarizes the executed `shap_explanations.ipynb` (setup in `EXPERIMENT_SETUP.md`). For the **11 concept bottleneck configurations**, every prediction on the **51 test cases** is split exactly into contributions from the nine radiologist BI-RADS concepts. The reference is the average of the 201 train + validation cases.

**How to read the metric.** A SHAP value is the amount a concept moves this patient's malignancy score away from the average patient's score. A value > 0 pushes toward malignant and < 0 toward benign. The nine values add up exactly to (this patient's score − average score). Global importance = mean |SHAP| over test cases (log-odds).

## Sanity checks

- The saved CBM weights reproduce every saved test prediction (max gap 2 × 10⁻¹⁶), and the held-out AUROCs match `concept_bottleneck/` exactly.
- The 512-coalition enumeration equals the closed form, and both explanations add up to the model output (all errors < 10⁻¹⁵).
- Independently re-checked against the `shap` library (0.54.1): `LinearExplainer` and `ExactExplainer` with the same 201-case independent masker agree with the saved values to < 10⁻⁹ in all 11 configurations.

## Finding 1 — Halo, not shape or margin, drives most ultrasound foundation models

![Global importance](results/figures/01_global_importance_heatmap.png)

| Most important concept (mean \|SHAP\|) | Configurations |
|---|---|
| **Halo** | USFM, OpenUS†, RadImageNet (pretrained); OpenUS†, RadImageNet (fine-tuned) — **5** |
| Irregular shape | USFM *, EchoCare, ResNet-50 ImageNet (all fine-tuned) — 3 |
| Margin not circumscribed | ResNet-50 ImageNet (frozen), ResNet-50 scratch — 2 |
| Posterior shadowing | EchoCare (pretrained) — 1 |

Grouped by BI-RADS report section (figure 02), the split between model families is clear:

- **ResNet-50 baselines:** the **Margin** section dominates, with 41–47% of total |SHAP|.
- **Ultrasound foundation models:** Halo is the largest section for four of them (34–46%: pretrained USFM and OpenUS†, fine-tuned OpenUS† and RadImageNet). For fine-tuned USFM *, Shape and Halo are nearly tied (32% each).
- **EchoCare (pretrained)** relies mostly on **posterior features** (39%).
- **Echogenicity** is used substantially only by pretrained RadImageNet (20%).

![Grouped importance](results/figures/02_grouped_importance.png)

SHAP and the raw CBM weights rank concepts similarly (Spearman ρ = 0.82–1.00). They disagree where a heavily weighted concept barely varies between patients:

- **Fine-tuned USFM *:** the largest weight is on halo, but irregular shape has the largest actual effect.
- **ResNet-50 scratch:** the largest weight is on halo, but margin not circumscribed has the largest actual effect.

## Finding 2 — SHAP corrects the CBM's earlier patient explanations

![Patient waterfalls](results/figures/04_patient_waterfalls.png)

The CBM figure 06 scored each concept as weight × predicted probability, which is never centred on a reference patient. SHAP changes the story for the benign example:

- **Case 70 (benign, ResNet-50 ImageNet frozen):** weight × p scored 8 of the 9 concepts as evidence *for* malignancy (the ninth was 0). SHAP shows the opposite. The model calls the case benign (P = 0.30 vs. average 0.47) mainly because it predicts **margin not circumscribed** (p = 0.09, −0.073), **halo** (p = 0.02, −0.048) and **posterior shadowing** (p = 0.05, −0.033) as absent. The radiologist marked all three as **present**, so this benign diagnosis is right **for reasons the radiologist would not give**. This is exactly the failure that per-patient explanations are meant to expose.
- **Case 13 (malignant):** P = 0.69 is driven by **margin not circumscribed** (+0.080), **irregular shape** (+0.066) and **indistinct margin** (+0.046). The radiologist confirmed all three.

## Finding 3 — Misdiagnoses rest on evidence the radiologist would contradict

| | Range over 11 configurations |
|---|---:|
| Attribution agreement, all cases | 0.63–0.75 |
| Attribution agreement, **correct** cases | 0.70–0.79 |
| Attribution agreement, **misdiagnosed** cases | **0.44–0.61** |
| Top-concept agreement | 0.55–0.73 |

In **every** configuration, misdiagnosed cases have lower agreement than correctly diagnosed ones. For RadImageNet and pretrained EchoCare it falls to chance (≈ 0.45). The model's own evidence is less radiologist-consistent precisely when it is wrong, so a reader who checks the SHAP explanation against the image has a practical signal for when not to trust the call.

## Finding 4 — Halo is the concept error behind most fixable misdiagnoses

![Misdiagnosis attribution](results/figures/05_misdiagnosis_attribution.png)

- Across the 11 configurations there are **151 misdiagnoses**: 84 false negatives and 67 false positives.
- **86 (57%)** would be fixed if the concepts were replaced by the radiologist's labels.
- For the remaining 65, the diagnosis rule itself is responsible, or the lesion is atypical.

Among the fixable errors, the concept whose error pushed hardest toward the wrong answer is:

| Blamed concept | Fixable misdiagnoses |
|---|---:|
| **Halo** | **39** |
| Margin not circumscribed | 18 |
| Irregular shape | 10 |
| Indistinct margin | 8 |
| Posterior shadowing | 6 |
| Hypoechoic / spiculated margin | 3 / 2 |

The halo errors are symmetric in kind:

- **23 false negatives:** the radiologist marked a halo, and the model predicted it as absent.
- **16 false positives:** the model predicted a halo the radiologist did not see.

This links two earlier results. Halo has the **largest diagnosis weight in 7 of 11 configurations**, but it is among the concepts the models predict **least reliably** (mean κ = 0.25 vs. the radiologist in `concept_bottleneck/`). The diagnosis stage therefore leans hardest on one of its weakest inputs. Improving the halo concept prediction is the single most effective lever for these models.

## Finding 5 — Agreement with TCAV is moderate, and the methods answer different questions

| | Value |
|---|---|
| ρ(SHAP separation, TCAV sensitivity at final layer) | 0.05–0.93, median 0.48 |
| Top TCAV concept | Margin not circumscribed in 8 / 11 |
| Top SHAP concept | Halo in 5 / 11 |

The highest agreement is for ResNet-50 ImageNet frozen and EchoCare fine-tuned (0.93). The lowest is for fine-tuned USFM * and fine-tuned RadImageNet (0.05).

TCAV measures what the **encoder's feature space** associates with malignancy; SHAP measures what the **diagnosis rule** actually uses. Margin is the dominant malignancy direction in feature space, but the CBM's diagnosis stage concentrates on halo. This is consistent with TCAV's own deconfounded result that halo is the concept most robustly tied to malignancy (18 / 18 configurations), so the CBM's reliance on halo is plausible, not an artefact.

## Limitations

- SHAP explains the diagnosis **given** the concepts; it does not show where in the image a concept was detected.
- Interventional SHAP treats correlated margin descriptors as independent. The grouped results are the safer reading.
- Magnitudes depend on each diagnosis model's regularization. Fine-tuned EchoCare and the fine-tuned ResNet-50 models have small total |SHAP|, so compare shares and ranks rather than raw values.
- 51 test cases (20 malignant): intervals are wide and correlations over nine concepts are descriptive. "Fixed by correcting concepts" is the fully corrected upper bound.
- Fine-tuned USFM * carries the known 197-d pooling bug; OpenUS† may have seen BrEaST during pretraining.
