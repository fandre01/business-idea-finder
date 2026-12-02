# Demo script (10 minutes) - what to show my teacher

## 1. The problem (30 seconds)
"Many business graduates want to start a business but have no passion area. My app finds a
business IDEA that fits their skills, is safer, has room in the market, and is growing."

## 2. The pipeline (2 minutes) - DATA ENGINEERING
Open PowerShell in the project folder:
```
python src/pipeline.py --skip-ingest
```
Say while it runs:
- "7 public sources go through **bronze -> silver -> gold** layers."
- "The ingest is **incremental**: it reads the SBA page and downloads only a NEW quarterly file.
  Every file has a SHA-256 fingerprint in a **load log**."
- "**pandera quality checks** stop the pipeline if data is bad. On the first run they found
  3 real problems." (show `docs/decisions.md` section 14)
- "Prefect runs it as a **DAG** with retries and one parallel step."
- "The gold layer is a **DuckDB star schema** with foreign keys."

## 3. The app (5 minutes) - LIVE ML
```
shiny run app/app.py
```
1. **Idea Finder:** put "Money and numbers" = 5 and "Computers" = 5, "Fixing" = 1.
   The top 10 changes right away. "Every move runs the XGBoost risk model for 169 ideas."
2. Change the loan from $150,000 to $20,000: the risk goes UP (small loans fail more in the data).
3. Click an idea -> **Idea deep dive**: "SHAP shows what pushes MY risk up or down." Show the
   "what if" curve and the counties where this business is missing.
4. **Models & pipeline** tab: model scores, calibration chart, quality checks, load log, last run.

## 4. The best story: DATA LEAKAGE (1 minute)
"My first risk model had ROC-AUC 0.935. Too good. I found that the SBA changes the loan LENGTH
after a loan fails: paid loans have 60, 84, 120 months; failed loans have 52, 53, 54. I removed it.
The honest score is 0.65. A score that is too good is a warning, not a win."

## 5. Honest limits (30 seconds)
Related, not cause. SBA data only has businesses that got a loan. ROC-AUC 0.65 = useful for
ranking, not a promise. This is a starting point for research, not financial advice.

## Questions the teacher may ask
| Question | Answer |
|---|---|
| Why not a random train/test split? | It mixes years. I test on LATER years (2017-2019) to copy real use. |
| Why Poisson? | Counts of businesses are 0, 1, 2 ... and grow with county size. Poisson is made for counts. |
| Why out-of-fold for the gap? | A model that saw the county would remember its count, and every gap would be 0. |
| Why target encoding? | 300+ industries. One-hot = 300 columns. Target encoding with cross-fitting avoids leakage. |
| Why DuckDB and not Postgres? | One file, no server, very fast for analytics, SQL like a real warehouse. Easy to ship with the app. |
| Is it fair? | No race, sex or age features. State and industry only. |
