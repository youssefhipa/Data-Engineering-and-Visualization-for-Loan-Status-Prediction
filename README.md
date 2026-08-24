# Data Engineering and Visualization for Loan Status Prediction

An end-to-end data engineering and modeling pipeline for the [Lending Club accepted loans dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club/data): cleans ~150 raw columns down to a leakage-free, model-ready feature set, trains baseline classifiers, and exports BI-ready outputs for Power BI / Looker.

The focus is the data engineering itself — target leakage elimination, missingness policy, type normalization, and preprocessing design — rather than squeezing out state-of-the-art model accuracy.

## What the pipeline does

`src/pipeline.py` is a single, argument-driven CLI script that runs the full workflow:

1. **Load & stratified sample** — reads the raw CSV, optionally takes a stratified sample by `loan_status` for faster iteration
2. **Target mapping** — maps `loan_status` to a binary target (`1` = default/charged-off/late, `0` = fully paid); ambiguous statuses (`Current`, `Issued`) are dropped to avoid leaking post-outcome information
3. **Leakage removal** — explicitly drops post-origination payment columns (`total_pymnt`, `recoveries`, `last_pymnt_d`, etc.) that would trivially predict the target
4. **Missingness policy** — drops columns above a configurable missing-fraction threshold and rows above another, capped so no more than 20% of rows are ever silently removed
5. **Type conversion** — parses percentage strings (`int_rate`, `revol_util`) to floats and dates (`issue_d`, `earliest_cr_line`) into year/month features
6. **Preprocessing** — a `ColumnTransformer` pipeline: median imputation + scaling for numeric features, most-frequent imputation + one-hot encoding for categoricals, and optional quantile-based discretization (`KBinsDiscretizer`) for skewed features like `annual_inc` and `dti`
7. **Modeling** — trains and evaluates `LogisticRegression` and `DecisionTreeClassifier` (both class-weight balanced) on an 80/20 stratified split
8. **Reporting** — saves metrics to JSON, generates distribution/correlation/target-balance plots, and optionally exports a cleaned sample CSV for BI tools

## Results (reference run)

50,000-row stratified sample → 29,471 rows × 100 columns after cleaning (leakage columns and high-missingness fields dropped):

| Model | Accuracy | F1 (default class) | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.906 | 0.803 | 0.954 |
| Decision Tree | 0.870 | 0.752 | 0.935 |

Full metrics in [`outputs/metrics.json`](outputs/metrics.json), including the exact list of columns dropped for leakage and missingness.

**Target balance** (22.4% default rate after cleaning — motivates the class-weight-balanced models above):

![Target balance](outputs/plots/target_balance.png)

**Default rate by loan grade** (lower grades carry a visibly higher share of defaults, as expected):

![Grade vs target](outputs/plots/grade_vs_target.png)

## Tech stack

Python, pandas, scikit-learn (`ColumnTransformer`, `Pipeline`, `KBinsDiscretizer`), matplotlib/seaborn, argparse-driven CLI.

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# download the accepted-loans CSV from Kaggle into data/, then:
python src/pipeline.py --data-path data/accepted_2007_to_2018Q4.csv --sample 50000 --discretize --export-cleaned
```

Key flags: `--max-missing-col` / `--max-missing-row` (missingness thresholds), `--discretize` (quantile binning for skewed numerics), `--export-cleaned` (writes a BI-ready sample to `outputs/cleaned_sample.csv`).

## Outputs

- `outputs/metrics.json` — model metrics and a full log of cleaning decisions
- `outputs/plots/` — target balance, categorical vs. target, numeric distributions, correlation heatmap
- `outputs/cleaned_sample.csv` — cleaned, BI-ready sample (target balance, grade/purpose vs. default, geographic and time-trend breakdowns suggested for Power BI/Looker)

## What this demonstrates

Practical data engineering judgment: recognizing and removing target leakage, making explicit and auditable tradeoffs around missing data, building a reusable `sklearn` preprocessing pipeline instead of ad-hoc transforms, and packaging analysis output for downstream BI consumption rather than leaving it in a notebook.
