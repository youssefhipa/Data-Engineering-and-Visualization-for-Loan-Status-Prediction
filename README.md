# Data Engineering and Visualization for Loan Status Prediction

This repo holds a full workflow (data engineering, modeling, and visualization outputs) for the Lending Club accepted loans data. The pipeline is written in Python and is ready for Power BI / Looker exports. A quick start script (`src/pipeline.py`) cleans the raw CSV, engineers features, and trains Logistic Regression and Decision Tree models to show how data prep choices impact performance.

## Project structure
```
Data_Project/
├─ data/                       # Put the raw accepted loans CSV here (e.g., accepted_2007_to_2018Q4.csv)
├─ outputs/
│  ├─ cleaned_sample.csv       # Optional: sampled, cleaned data for BI tools
│  ├─ metrics.json             # Model metrics from the latest run
│  └─ plots/                   # Visualizations saved as PNGs
├─ notebooks/                  # Optional spot for ad‑hoc EDA notebooks
├─ reports/                    # Draft report/notes
├─ src/
│  └─ pipeline.py              # Main data engineering + modeling script
├─ requirements.txt            # Python deps
└─ README.md
```

## Setup
1) Download the **accepted loans** CSV from Kaggle (https://www.kaggle.com/datasets/wordsforthewise/lending-club/data) and place it under `data/` (unzip first). Name doesn't matter; pass the path with `--data-path`.
2) (Recommended) Create a virtual env and install deps:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the end-to-end pipeline
```bash
python src/pipeline.py --data-path data/accepted_2007_to_2018Q4.csv --sample 50000
```
Flags:
- `--sample`: optional row sample for faster iteration (uses stratified sampling).
- `--max-missing-col`: drop columns with more than this fraction of missing values (default 0.8).
- `--max-missing-row`: drop rows with more than this fraction of missing values (default 0.5).
- `--discretize`: enable quantile-based binning for skewed numeric features.
- `--export-cleaned`: save a BI-friendly cleaned sample to `outputs/cleaned_sample.csv`.

Outputs:
- Metrics for Logistic Regression and Decision Tree printed to console and saved to `outputs/metrics.json`.
- Plots (target balance, top categorical, numeric distributions, correlation heatmap) under `outputs/plots/`.
- Cleaned sample CSV (optional) for Power BI/Looker.

## Current run snapshot (Dec 13 build)
- Command: `python src/pipeline.py --data-path data/accepted_2007_to_2018Q4.csv --sample 50000 --discretize --export-cleaned`
- Cleaned shape: 29,471 rows, 100 columns (after dropping leakage/high-missing fields and ambiguous statuses).
- Metrics: Logistic Regression acc 0.9062 / F1_default 0.8027 / ROC-AUC 0.9542; Decision Tree acc 0.8702 / F1_default 0.7519 / ROC-AUC 0.9352.
- Outputs generated: `outputs/metrics.json`, `outputs/plots/`, `outputs/cleaned_sample.csv`.

## Pipeline architecture (high level)
- `src/pipeline.py`: orchestrates load → target mapping → cleaning (leakage + missingness limits) → type conversion → preprocessing (impute/scale/encode/bin) → train/evaluate Logistic Regression & Decision Tree → save metrics/plots/cleaned sample.
- `data/`: raw Lending Club CSVs (accepted + rejected).
- `outputs/`: artifacts from the latest run (plots, metrics, cleaned sample for BI tools).
- `reports/`: project write-up scaffold (`report_outline.md`).
- `notebooks/`: space for exploratory analysis if needed.

## Visualization in Power BI / Looker
- Use `outputs/cleaned_sample.csv` (or the full cleaned DataFrame saved from the script) as the data source.
- Suggested visuals: target balance, grade/sub_grade vs default rate, purpose vs default, employment length vs default, income/dti bins vs default, geographic breakdown by `addr_state`, and time trends using `issue_d` (convert to date in BI tool).

## Report guidance
See `reports/report_outline.md` for a ready-to-fill structure covering EDA insights, cleaning choices, imputation methods, encoding/discretization, model performance, and BI screenshots.

## Notes
- The script avoids removing more than 20% of rows by default; tweak thresholds if needed and document rationale.
- All transformations are logged to stdout so you can explain their effect on model accuracy during evaluation.
