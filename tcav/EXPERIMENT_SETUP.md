# TCAV — Experiment Setup

**Task:** Test whether radiologist BI-RADS concepts point in the direction that increases the malignancy score in each encoder's feature space . This is a **post-hoc explanation experiment**: no encoder is loaded, trained or fine-tuned.

```text
saved encoder features ─┬─► concept classifier (present vs absent) ─► CAV (concept direction)
  (linear_probing/)     │                                              │
                        └─► malignancy head (logistic regression) ──► w (malignancy direction)
                                                                       │
                                     sensitivity = cos(CAV, w)  ◄──────┘
```

## Requirements and run

- `linear_probing/` must be complete. This experiment reads `linear_probing/results/targets.csv` and every configuration's `features.npz`. It also uses the root `stratified_split.json` to check that feature rows follow the shared split.
- No dataset download, model checkpoint or GPU is needed; uses `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`.
- Run **`tcav.ipynb` → Restart Kernel → Run All** (about 7–10 minutes on CPU for all layers). For a quick check, set `LAYERS = ['final']` in the first cell.

## Configurations

| Family | Encoders |
|---|---|
| Foundation | USFM, EchoCare, OpenUS, RadImageNet, SAMUS, UltraSam × pretrained / fine-tuned = 12 |
| Baseline | ResNet-50 and U-Net/ResNet-34 × ImageNet frozen / ImageNet fine-tuned / trained from scratch = 6 |
| **Total** | **18** |

Each configuration is analysed at **5 layers** (`layer_1`–`layer_4` and the encoder output `final`), as saved by linear probing. Layer depths are not equivalent across architectures; cross-model comparisons use `final`.

## Concepts

The same nine BI-RADS concepts as `concept_bottleneck/`: irregular shape, margin not circumscribed, indistinct margin, spiculated margin, microlobulated margin, hypoechoic, posterior shadowing, posterior enhancement, halo. Calcifications and skin thickening are excluded (3 test positives each).

## Protocol

All fitting uses only the **201 train + validation cases**; the **51 test cases** are used only to report the malignancy head's AUROC. Features are standardized with statistics from train + validation.

1. **Malignancy direction (`w`).** Class-balanced logistic regression on the features; `C ∈ {0.001, 0.01, 0.1, 1}` chosen by 5-fold stratified CV AUROC. Its unit weight vector is the gradient of the malignant logit and serves as the reference direction. Test AUROC is saved as a sanity check.
2. **Concept direction (CAV).** Logistic regression (`C = 0.1`) separating concept present vs absent; its unit normal vector is the CAV. **20 bootstrap resamples** per concept give 20 CAVs.
3. **Sensitivity.** `cos(CAV, w)` for each CAV; the mean is the main result. > 0 means the concept pushes toward malignant, < 0 toward benign. With a linear head the gradient is identical for every case, so the original per-example TCAV score reduces to this cosine.
4. **Significance.** Random CAVs are trained on shuffled concept labels (27 per layer and CAV type). The 20 concept cosines are compared with the random cosines by Welch's t-test; **Bonferroni** correction over the 9 concepts (`p < 0.05 / 9`).

### Standard vs deconfounded CAV

BI-RADS concepts are strongly correlated with malignancy, so a standard CAV can partly learn malignancy itself.

- **Standard:** class-balanced concept classifier on all cases.
- **Deconfounded:** each of the four (concept present/absent × benign/malignant) cells receives equal total weight, so the CAV must separate the concept **within** each diagnosis. A concept is not testable when any cell has fewer than **5** train + validation cases (`MIN_CELL`); with the current split this applies to irregular shape, margin not circumscribed and spiculated margin.

## Outputs

```text
tcav/results/
├── tcav_scores.csv          1620 rows = 18 configurations × 5 layers × 9 concepts × 2 CAV types
└── tcav_heatmap_final.png   sensitivity heatmap at the final layer (standard | deconfounded)
```

| Column | Meaning |
|---|---|
| `variant`, `model`, `config`, `layer`, `concept`, `cav` | Identify the row (`cav` = `standard` / `deconfounded`) |
| `sensitivity`, `sensitivity_std` | Mean and SD of cos(CAV, w) over 20 bootstrap CAVs |
| `tcav_score` | Share of bootstrap CAVs with positive sensitivity |
| `null_mean`, `null_std` | Cosines of random (shuffled-label) CAVs |
| `p_value`, `significant` | Welch t-test vs random CAVs; Bonferroni-corrected decision |
| `head_C`, `head_test_auroc` | Selected regularization and held-out AUROC of the malignancy head |
| `note` | Reason a deconfounded concept was not testable |

In the heatmap, coloured cells are significant, grey numbers are not, and `–` marks untestable concepts.