Project: Data Engineering and Visualization for Loan Status Prediction  
Deadline: 13 Dec, 11:59 PM

Progress snapshot (estimated): ~70% complete  
- Done: Python pipeline (cleaning, imputation, encoding, discretization option, Logistic Regression & Decision Tree), metrics run on 50k stratified sample, cleaned export + plots generated, README/report outline updated with current results.  
- Remaining: finalize BI dashboards (Power BI + optional Looker), embed visuals/insights into report, polish write-up, record run-through video, package submission zip.

Open tasks split (4 people)
- Desta (BI & visuals)
  - Build Power BI dashboard using `outputs/cleaned_sample.csv`: target balance; grade/sub_grade vs default; purpose vs default; home_ownership vs default; income/DTI/int_rate bins vs default; geo map by `addr_state`; issue date trend.  
  - Export 3–5 key screenshots for report.  
  - Optional: Mirror a pared-down version in Looker Studio for sharing (or document that Power BI is primary).

- Ziad (Report writing)
  - Complete `reports/report_outline.md` with narrative: dataset summary, EDA insights from plots, cleaning decisions (leakage/missing), imputation choices (median numeric, mode categorical), encoding/discretization rationale, and model results table.  
  - Add BI insight blurbs under Visualization section referencing Amr’s screenshots.  
  - Save final as PDF/Word for submission.

- Amr (Model & experiments)
  - Validate pipeline with a second run (optionally larger sample) and note any metric changes; update `README.md` snapshot if improved.  
  - Try one extra variant (e.g., toggle `--discretize` off/on or adjust `--max-missing-row`) and briefly summarize impact for report.  
  - Ensure `outputs/metrics.json` matches the reported numbers.

- Omar (Packaging & video)
  - Record short demo video: activating venv, running `python src/pipeline.py --data-path data/accepted_2007_to_2018Q4.csv --sample 50000 --discretize --export-cleaned`, showing metrics and generated plots/files.  
  - Assemble submission zip: report PDF/Word, video file, `src/pipeline.py` (and any notebooks if used), plus `outputs/metrics.json`/key plots if allowed.  
  - Double-check form link and submission requirements are satisfied.

