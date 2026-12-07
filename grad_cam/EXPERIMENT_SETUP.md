# Grad-CAM — Experiment Setup

**Task:** Show which image regions push each trained classifier toward *malignant*, and measure whether those regions are the lesion the radiologist outlined. This is a **post-hoc explanation experiment**: the trained classifiers are rebuilt from their checkpoints and only run forward and backward. Nothing is trained or tuned.

```text
ultrasound ─► encoder ─► stage_3 ─► stage_4 (B,C,h,w) ─► global average pool ─► trained head ─► malignancy logit
                                          │                                                        │
                                          └──── Grad-CAM = ReLU( Σ_c mean(∂logit/∂A_c) · A_c ) ◄──────┘
                                                      │
                     resize to 96×96 ─► compare with radiologist lesion mask (same scoring as DFF)
```

## Requirements and run

- **Data:** `data/BrEaST/` prepared by `prepare_breast.py` (images and lesion masks).
- **Checkpoints:** the trained classifiers from the shared folder in `model_checkpoints.txt`, at the same relative paths:

  | Configuration | Checkpoint |
  |---|---|
  | RadImageNet / EchoCare pretrained | `foundation_frozen/results/classification/{radimagenet,echocare}/frozen_model.pt` |
  | RadImageNet / EchoCare fine-tuned | `foundation_fine_tuned/results/classification/{radimagenet,echocare}/best.pt` |
  | ResNet-50 ImageNet frozen | `baseline_frozen/results/classification/checkpoints/resnet50_frozen_imagenet_best.pt` |
  | ResNet-50 ImageNet / scratch fine-tuned | `baseline_fine_tuned/results/classification/checkpoints/resnet50_{imagenet,scratch}_best.pt` |

  No pretrained weights from `models/` are needed, because each checkpoint contains the full trained encoder.
- **Also used:** the saved `test_predictions.csv` of those experiments, and `deep_feature_factorization/dff_utils.py` (mask loading and scoring). Optionally, `deep_feature_factorization/results/evaluation/selected_factors_summary.csv` for the DFF comparison.
- **Packages:** project requirements (`torch`, `torchvision`, `monai`, `einops`, `scipy`, `scikit-learn`, `matplotlib`).
- **Run:** `grad_cam.ipynb` → **Restart Kernel → Run All**. About 15 minutes on CPU, mostly EchoCare; a GPU is used automatically if available.
- **Run policy:** `RUN_POLICY='reuse'` (default) skips configurations whose saved maps match the checkpoint's SHA-256. `'recompute'` recomputes them.

## Configurations

| Family | Configurations (7) | `stage_3` / `stage_4` map |
|---|---|---|
| Foundation | RadImageNet pretrained / fine-tuned | `backbone.6` 14×14 / `backbone.7` 7×7 |
| Foundation | EchoCare pretrained / fine-tuned | `layers3` 16×16 / `layers4` 8×8 |
| Baseline | ResNet-50 ImageNet frozen, ImageNet fine-tuned, scratch fine-tuned | `layer3` 14×14 / `layer4` 7×7 |

- **"Pretrained"** means the frozen encoder plus the logistic-regression probe saved by `foundation_frozen/` (standardize, then a linear head).
- **"Fine-tuned"** means the encoder plus the linear head trained by `foundation_fine_tuned/` or `baseline_fine_tuned/`.
- **USFM (ViT) and OpenUS (V-Mamba)** have no convolution-style spatial stage feeding their head (BEiT token pooling; OpenUS uses the CLS token). They are covered by the transformer-explainability experiment.

## Protocol

1. **Faithfulness gate.** Each rebuilt classifier must reproduce its saved test probabilities (tolerance 1e-4) before any map is used. Observed max |Δ| ≤ 4.4e-6, and the test AUROCs are identical.
2. **Grad-CAM** of the malignancy logit at `stage_4` (primary) and `stage_3` (secondary), for the 51 **test** cases. Layers were fixed in advance; nothing is selected on data. Raw maps are saved at native resolution.
3. **Localization**, scored with DFF's own functions on a 96 × 96 grid: per-image pixel AUROC, energy enrichment and top-20% precision / recall, averaged over cases.
   - Maps with no positive evidence ("empty") are counted and excluded from the averages.
   - 95% CIs come from a diagnosis-stratified case bootstrap (1000 draws, seed 5526).
4. **Reference maps**, which use no model:
   - a centred Gaussian (σ = ¼ image);
   - the **ceiling**: the lesion mask averaged onto the 7 × 7 / 14 × 14 grid, then upsampled. This is the best score achievable at the feature-map resolution.
5. **Paired comparisons:** fine-tuned vs frozen for each encoder, and ImageNet vs scratch, using a paired bootstrap.
6. **Region analysis.** Grad-CAM mass share in four lesion-relative regions, compared with each region's area share:
   - *core*: interior, more than 4 grid pixels from the boundary;
   - *margin*: ± 4 px around the boundary, where margin and halo are judged;
   - *posterior*: below the lesion within its width, where shadowing and enhancement appear;
   - *other*: the rest of the image.
7. **Sanity check** (Adebayo et al., 2018): `stage_4` maps are recomputed after (a) randomizing the head with the same norm, and (b) also re-initializing every layer of the last stage. The output is the Spearman ρ with the original map.

The implementation was cross-checked against `pytorch-grad-cam`: correlation 1.0000 for all 7 configurations and both stages on 8 test cases each.

## Outputs

```text
grad_cam/
├── grad_cam.ipynb
├── gradcam_utils.py              classifier rebuild, Grad-CAM, randomization, lesion regions
├── EXPERIMENT_SETUP.md
├── analysis.md
└── results/
    ├── maps/<variant>_<model>.npz    raw stage_3 / stage_4 / randomized maps, probabilities (+ .json marker)
    ├── case_metrics.csv              per case × stage × configuration
    ├── localization_summary.csv      means + 95% CI, DFF comparison
    ├── reference_maps.csv            centre prior and resolution ceilings
    ├── paired_differences.csv
    ├── region_attention.csv
    ├── localization_by_group.csv     benign vs malignant, correct vs misclassified
    ├── sanity_check.csv
    ├── summary.csv
    └── figures/01–04_*.png
```

## Interpretation limits

- **Grad-CAM shows correlation with the decision, not causation, at a coarse resolution** (7–8 cells per side at `stage_4`).
- **At `stage_4` with a linear head on pooled features, Grad-CAM equals CAM** (Zhou et al., 2016) up to a constant.
- **The lesion mask is a proxy.** Valid malignancy cues (posterior shadowing, halo, surrounding distortion) lie outside it, which is why the region analysis is reported separately.
- **51 test cases;** intervals cover case sampling only.
