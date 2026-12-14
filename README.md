# Predicting Localised Infrastructure Failure

CSCU9M5 — Introduction to Machine Learning coursework and supplementary experimental study.

This project investigates machine learning classifiers for predicting localised infrastructure failure using a dataset of 456 city blocks.

**[View the final coursework poster](poster/assign_ml.pdf)**

## Main Results

| Metric | Result |
|---|---|
| Final model | L2 Logistic Regression (C = 1) |
| Configurations evaluated | 254 across 9 model families |
| Cross-validation | 5 folds × 10 repeats |
| Mean CV AUC | 0.963 |
| Test AUC | 0.996 |
| Test accuracy | 96.7% |
| Sensitivity | 94.1% |
| Specificity | 98.3% |
| Median AUC across 300 re-splits | 0.974 |

The initial exploratory analysis accessed the full dataset. Subsequent analyses were repeated on the training partition and supported the same methodological decisions. The final model was evaluated on the designated test partition.

## Repository Structure

- `data/` — Input dataset (place `urbandata.csv` here if not included).
- `src/` — Main machine learning pipeline, exploratory analysis, model selection and robustness checks.
- `exploratory/experiments/outlier_sensitivity/` — Outlier treatment, coefficient stability and synthetic stress tests.
- `exploratory/experiments/outlier_extension/` — Deletion, calibration and redundancy ablation experiments.
- `exploratory/experiments/data_quality/` — Cross-feature investigation and imputation comparisons.
- `exploratory/reports/supplementary_study.md` — [Supplementary experimental report](exploratory/reports/supplementary_study.md).
- `results/` — Saved experimental outputs, statistical comparisons and figures.
- `poster/assign_ml.pdf` — Final A3 landscape poster.
- `requirements.txt` — Recorded Python dependencies.

## Reproduction

Use Python 3.13 and install the recorded dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the scripts from the repository root in the order below. Use a fresh output directory to avoid reusing cached cross-validation results.

### Main pipeline

```bash
mkdir rerun_results
python -I src/eda.py data/urbandata.csv
python -I src/eda2.py data/urbandata.csv
python -I src/run_cv.py data/urbandata.csv rerun_results
python -I src/final.py data/urbandata.csv rerun_results
python -I src/extra.py data/urbandata.csv rerun_results
python -I src/l1_vs_l2.py data/urbandata.csv rerun_results
```

### Supplementary experiments

Run these after the main pipeline, using the same output directory.

```bash
python -I exploratory/experiments/outlier_sensitivity/outlier_sensitivity.py data/urbandata.csv rerun_results
python -I exploratory/experiments/outlier_sensitivity/outlier_mechanism.py data/urbandata.csv rerun_results
python -I exploratory/experiments/outlier_sensitivity/outlier_figures.py rerun_results
python -I exploratory/experiments/outlier_extension/outlier_extension.py data/urbandata.csv rerun_results
python -I exploratory/experiments/outlier_extension/outlier_ext_figures.py rerun_results
python -I exploratory/experiments/data_quality/data_quality.py data/urbandata.csv rerun_results
python -I exploratory/experiments/data_quality/imputation_check.py data/urbandata.csv rerun_results
```