# Loan Status Prediction: Data Engineering Report

Use this outline to document the end-to-end workflow and defend model/engineering choices.

## 1. Objective
- Predict `loan_status` (binary default vs fully paid) on Lending Club accepted loans.
- Show how data engineering choices improve Logistic Regression and Decision Tree accuracy.

## 2. Dataset & Sampling
- Source: Lending Club accepted loans (accepted_2007_to_2018Q4.csv, ~2.26M rows, 151 raw columns).
- Sample: stratified sample of 50,000 rows; dropped ambiguous statuses, resulting in 29,471 rows and 100 columns after cleaning.
- Train/validation split: 80/20 stratified by target.

## 3. Exploratory Data Analysis (Python)
- Target balance plot and class distribution numbers.
- Top categorical features vs default rate: `grade`, `sub_grade`, `purpose`, `home_ownership`, `addr_state`.
- Numeric distributions and skew: `annual_inc`, `dti`, `int_rate`, `revol_util`, `installment`, `loan_amnt`.
- Correlation heatmap among numeric features; highlight multicollinearity.
- Outlier notes (e.g., capped income, DTI extremes).

## 4. Data Cleaning
- Rows removed: 19,425 ambiguous `loan_status` values (Current/Issued/etc.) dropped before mapping; 1,104 rows dropped for excessive missingness (<20% of sample).
- Columns removed (leakage): pymnt_plan, out_prncp*, total_pymnt*, total_rec*, recoveries, collection_recovery_fee, last_pymnt_d/_amnt, next_pymnt_d, last_credit_pull_d, payment_plan_start_date, hardship_last_payment_amount.
- Columns removed (missingness >0.8): member_id, desc, mths_since_last_record, *_joint fields, sec_app_* fields, hardship/settlement fields (see cleaning summary above).
- Type fixes: percent strings (int_rate, revol_util) to float; date-like fields parsed to year/month components; duplicates removed (none found).

## 5. Imputation
- Strategy per feature type: median for numeric, most-frequent for categorical, domain-specific (e.g., `emp_length` mapped), forward/backward fill for dates if used.
- Justify each approach and compare any alternatives tried (e.g., constant vs median).

## 6. Encoding & Discretization
- Categorical: One-Hot encoding with `handle_unknown='ignore'`.
- Discretization: quantile bins for skewed numeric features (`annual_inc`, `dti`, `revol_util`, `int_rate`, `installment`) and rationale.

## 7. Modeling & Evaluation
- Models: Logistic Regression (class_weight balanced), Decision Tree (max_depth=12, min_samples_leaf=50, class_weight balanced).
- Metrics (validation on cleaned 50k sample → 29,471 rows):  
  - Logistic Regression: accuracy 0.9062, F1_default 0.8027, ROC-AUC 0.9542.  
  - Decision Tree: accuracy 0.8702, F1_default 0.7519, ROC-AUC 0.9352.
- Validation: 80/20 stratified split; preprocessing includes imputation + scaling + one-hot + optional discretization.
- Discuss how removing leakage and high-missing columns, plus imputation/binning, lifted ROC-AUC into mid-0.95 range for LogReg.

## 8. Visualization in Power BI / Looker
- Screenshots/description of dashboards: target balance, purpose/default rate, grade vs default, geo map by `addr_state`, income/DTI bins vs default.
- Explain how cleaned features make visuals coherent (e.g., binned income, parsed dates).

## 9. Lessons Learned
- Which engineering steps improved performance the most.
- Remaining data quality issues and next experiments (e.g., SMOTE, gradient boosting).

## 10. Repro Steps
- Command used to run pipeline.
- Link to dataset source and any sampling applied.
