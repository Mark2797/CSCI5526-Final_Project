# Concept Bottleneck Model — Results and Interpretation

This report summarizes the executed `training.ipynb` and `evaluation.ipynb`. A **sequential concept bottleneck model (CBM)** first predicts nine radiologist BI-RADS concepts from frozen encoder features, then diagnoses benign vs. malignant **from those nine probabilities only**. All results are on the same **51 held-out test cases** (20 malignant, 31 benign); 95% intervals are case-bootstrap intervals.

## 1. Do the models describe lesions like the radiologist?

Mean Cohen's κ across the nine concepts (0 = chance, 1 = perfect agreement):

| Encoder | Pretrained / frozen | Fine-tuned |
|---|---:|---:|
| USFM | **0.41** | 0.38* |
| ResNet-50 ImageNet | 0.35 | 0.35 |
| ResNet-50 scratch | — | 0.35 |
| OpenUS† | 0.30 | 0.30 |
| EchoCare | 0.19 | 0.27 |
| RadImageNet | 0.17 | 0.20 |

**Key finding.** Agreement is **fair to moderate at best**. Pretrained USFM agrees most with the radiologist (κ ≥ 0.44 on irregular shape, indistinct margin, hypoechoic and posterior enhancement), but no model reaches consistently substantial agreement. ImageNet ResNet-50 is as good as or better than most ultrasound foundation models, so **ultrasound pretraining does not by itself produce radiologist-like concepts**. Fine-tuning for malignancy changes concept agreement little on average. Individual κ intervals are wide, especially for rare concepts (spiculated n+=6, posterior enhancement n+=8, microlobulated n+=9).

![Concept agreement](results/evaluation/figures/01_concept_agreement_bars.png)

## 2. Does explaining through concepts cost accuracy?

| Configuration | CBM AUROC | Black-box AUROC | Δ (95% CI) |
|---|---:|---:|---|
| OpenUS† pretrained | 0.789 | 0.768 | +0.021 (−0.068, 0.113) |
| OpenUS† fine-tuned | 0.790 | 0.781 | +0.010 (−0.071, 0.090) |
| EchoCare pretrained | 0.785 | 0.808 | −0.023 (−0.111, 0.065) |
| ResNet-50 ImageNet frozen | 0.776 | 0.752 | +0.024 (−0.094, 0.145) |
| ResNet-50 ImageNet fine-tuned | **0.824** | **0.863** | −0.039 (−0.110, 0.029) |
| USFM pretrained | 0.745 | 0.753 | −0.008 (−0.116, 0.098) |
| USFM fine-tuned* | 0.684 | 0.779 | −0.095 (−0.219, 0.019) |

(Full table: `results/evaluation/diagnosis_comparison.csv`.)

**Key finding.** Forcing the diagnosis through nine radiologist concepts costs **little or no measurable accuracy**: every paired interval includes zero, and differences range from −0.04 to +0.02 AUROC except for the bug-affected fine-tuned USFM. The interpretable model is therefore a reasonable trade: similar discrimination, with every decision expressed in clinical vocabulary.

![Diagnosis AUROC](results/evaluation/figures/03_diagnosis_auroc.png)

## 3. Can a reader fix the model by correcting concepts?

Replacing the model's concept predictions with the radiologist's labels raises test AUROC for **10 of 11** configurations (e.g. pretrained RadImageNet 0.750 → 0.827, scratch ResNet-50 0.753 → 0.839, fine-tuned EchoCare 0.758 → 0.832). Pretrained EchoCare is the exception (0.785 → 0.735). Corrected-concept AUROC lands in a narrow band (0.735–0.840) regardless of encoder, which suggests that **concept prediction, not the diagnosis rule, is the main bottleneck**. At the saved threshold, full correction changes 11–19 diagnoses per model, but the changes are mixed (5–12 become correct, 5–9 become wrong), so threshold-level accuracy improves for only 5 of 11 models (unchanged for 2, lower for 4).

![Intervention](results/evaluation/figures/04_intervention_curves.png)

## 4. What does the diagnosis rely on?

Across configurations the largest malignancy weights are on **halo**, **spiculated margin**, **posterior shadowing** and **margin not circumscribed / irregular shape**, consistent with BI-RADS descriptors of suspicious lesions. Hypoechogenicity carries little weight, plausibly because it is common in both benign and malignant lesions in this cohort (36/51 test cases). Correlated margin sub-types sometimes receive opposite-signed weights, so individual weights should be read together.

![Diagnosis weights](results/evaluation/figures/05_diagnosis_weights.png)

Per-patient explanations (`06_patient_explanations.png`) show, for two fixed test cases, how each predicted concept moves the malignancy score, next to the radiologist's own concept labels.

## Limitations

- **Small test set.** 51 cases; rare concepts have very wide κ intervals. Calcifications and skin thickening were excluded (3 positives each).
- **Sequential CBM on frozen features.** Concept probes reuse linear probing's layers and regularization; a jointly trained CBM could behave differently.
- **Fine-tuned encoders** were trained on the training cases, so their cross-validated scores are optimistic (e.g. ResNet-50 fine-tuned: 0.953 CV vs. 0.824 test). Compare models on test results only.
- **\*USFM fine-tuned** was trained with the 197-d pooling bug and should be re-run after the fix. **†OpenUS** may have seen BrEaST during pretraining.
- **Radiologist labels are subjective**; intervention with them is an upper bound, not a clinical workflow.

*Source: executed concept bottleneck notebooks; values rounded. Full metrics are in `results/evaluation/`.*
