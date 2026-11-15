# Clinical Linear Probing — Training and Evaluation Setup

**Task:** Test which original BrEaST clinical labels can be decoded from the models' image-encoder representations. The encoders are **never updated** by probing.

## Notebooks and model coverage

Run `training.ipynb` **before** `evaluation.ipynb`.

| Family | Configurations |
|---|---|
| Foundation | USFM, EchoCare, OpenUS, RadImageNet, SAMUS, UltraSam × pretrained/fine-tuned = **12** |
| Baseline | ResNet-50 and U-Net/ResNet-34: ImageNet frozen, ImageNet fine-tuned, random **trained from scratch** = **6** |
| **Total** | **18 model configurations** |

For each model, extract **four intermediate encoder representations plus the final embedding**. Independently fit logistic regression for categorical features and ridge regression for continuous age. Target definitions come from the dataset's clinical annotations; multi-valued fields may be expanded into binary indicators. The default plan produces **47 probing tasks**, **not 47 separate Excel columns**.

## Data split and fitting

- Requires root `stratified_split.json`, the BrEaST manifest, and completed foundation / baseline checkpoints.
- For each target, use **target-specific stratified K-fold CV** on canonical **train + validation** (`CV_FOLDS = 5`, adaptively reduced when necessary). This selects regularization and probe layer without consulting test data.
- Refit eligible probes on their full training/validation cases, then evaluate once on the unchanged 51-case held-out test set.
- Rare or missing classes are handled by the shared target plan; an ineligible category cannot be made evaluable merely by changing the split.
- SAMUS / UltraSam contribute **image encoder features only**; no oracle prompt is provided to the linear probes.

## Run policy

- `RUN_POLICY = "reuse"` (default): skip complete model/variant artifacts, including feature extraction; protect partial or mismatched results.
- `RUN_POLICY = "retrain"`: archive old probing results and refit probes. This does **not** retrain the original encoders.
- `evaluation.ipynb` only reads finished training artifacts and produces metrics, plots, and confidence intervals; it does not train probes.

## Outputs

```text
linear_probing/results/
├── target_catalog.csv
├── target_cv_plan.json
├── targets.csv
├── pretrained/<foundation-model>/
├── fine_tuned/<foundation-or-baseline-model>/
├── frozen/<baseline-model>/
└── evaluation/
    ├── best_layers.csv
    ├── per_layer_metrics.csv
    ├── concept_score_matrix.csv
    ├── best_layers_bootstrap_ci.csv
    └── *.png
```

Only **ImageNet** baselines use the `frozen/` probing variant; random baselines have **fine-tuned / trained-from-scratch** checkpoints only. A probe score measures **linear decodability**, not whether the original model relies on that feature for its diagnosis or segmentation.
