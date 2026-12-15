# BrEaST — Dataset Analysis

## Table I. Patient characteristics

We excluded the four normal scans. Of the remaining 252 cases, 154 were benign and 98 were malignant. Biopsy confirmed 99 benign and all 98 malignant cases. Follow-up confirmed the other 55 benign cases.

We calculated the mean, sample standard deviation, median and range using the 211 patients with recorded ages. We kept the 41 cases with missing ages in the other counts. See the [patient characteristics table](results/patient_characteristics.csv).

## Fig. 1. What did the radiologists outline?

![Benign case 77 and malignant case 13 with masks and outlines](results/representative_ultrasound_cases.png)

The middle column shows the radiologists’ masks. The last column shows the same boundaries in cyan on each scan. We used these examples to show how the image and mask line up.

## Fig. 2. How did diagnoses vary by shape?

![Benign and malignant cases by lesion shape](results/lesion_shape_distribution.png)

Of the 140 irregular lesions, 92 were malignant and 48 were benign. Five of the 97 oval lesions and one of the 15 round lesions were malignant. These [counts](results/lesion_shape_distribution.csv) describe this sample. The model predictions do not enter the calculation.

Source: A. Pawłowska et al., [BrEaST](https://doi.org/10.7937/9WKK-Q141), TCIA, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [setup and image processing](EXPERIMENT_SETUP.md).
