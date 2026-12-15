# BrEaST — Dataset Analysis Setup

## Requirements and run order

1. Use the project environment from the [root README](../README.md). This notebook only needs Jupyter, NumPy, pandas, Matplotlib, Pillow and openpyxl. It runs on CPU without checkpoints.
2. Run **Restart Kernel → Run All** in [dataset_analysis.ipynb](dataset_analysis.ipynb) from the repository root or this folder. If the manifest is missing, the notebook calls [prepare_breast.py](../prepare_breast.py) to download and index the public BrEaST files. To repair an incomplete local dataset, run `python prepare_breast.py` from the root.
3. Check the four files in [results/](results/). Each run replaces these files. No training or saved model predictions are needed.

## Data and checks

We match the manifest's case IDs against [stratified_split.json](../stratified_split.json) and check that the three sets are disjoint. We summarize all included cases together. The age groups are only used to describe the patients.

| Report item | Source | Output in results/ |
|---|---|---|
| Table I | Age, Classification, Verification | patient_characteristics.csv |
| Fig. 1 | Case 77 and case 13 images and tumor masks | representative_ultrasound_cases.png |
| Fig. 2 | Shape and Classification | lesion_shape_distribution.csv and lesion_shape_distribution.png |

## Source and license

A. Pawłowska et al., [BrEaST, version 1](https://doi.org/10.7937/9WKK-Q141), The Cancer Imaging Archive, 2024. [Dataset paper](https://doi.org/10.1038/s41597-024-02984-z). The source data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We arranged and labeled the original scans and masks, displayed transparent margins on white, and added cyan outlines derived from the masks. The table and bar chart summarize the clinical spreadsheet.
