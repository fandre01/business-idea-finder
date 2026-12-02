# Decisions (what I chose, and why)

## 1. Unit of analysis
One row = **one county + one industry (NAICS sector)**. Not a state, because 50 states is too few rows
and a business owner picks a county or city, not a state.

## 2. Years
I average **2019-2023**. One year is noisy. These years match the ACS 5-year period (2019-2023).
Risk: 2020 and 2021 were strange years (COVID). Later I can test a different window.

## 3. How I measure success
BDS does **not** give "5-year survival" at county level. It gives yearly rates, so I use:
- `avg_exit_rate` (percent of businesses that closed): **lower is better**
- `avg_net_job_creation_rate` (jobs added minus jobs lost): **higher is better**

`success_score = (z(net jobs) - z(exit rate)) / 2`, with z-scores made **inside each industry**.
Why inside each industry? Agriculture always closes more than Utilities. That is the industry, not the county.

## 4. Reliability filter
Keep a row only if:
- average number of businesses >= 20 (small counties have jumpy rates)
- at least 3 of the 5 years have a real (not hidden) closing rate and job rate

This keeps 23,075 of 60,686 rows. **Warning:** small counties are mostly removed, so the results are
for places with enough businesses. The app must say this.

## 5. Missing values
- `D` (hidden) and `N` (not available) -> null
- Negative ACS codes (like -666666666) -> null
- After the filter, 244 rows still miss a feature (for example no income). I drop them.

## 6. Data leakage
The target uses the closing rate and job growth. So I do **not** use any BDS rate
(entry, exit, job creation, job destruction) as a feature. Features are only size, pay, and county facts.

## 7. How I test the models
Split **by state** (5 folds). The model is tested on states it has never seen.
This is harder than a random split, but more honest.

## 8. Results (first version)
| Model | R2 | RMSE |
|---|---|---|
| Average guess (baseline) | -0.004 | 0.720 |
| Linear regression | 0.049 | 0.701 |
| Random forest | 0.143 | 0.666 |
| XGBoost | 0.151 | 0.663 |

XGBoost beats the baseline, but R2 is only about 0.15. This means county facts explain only a
small part of success. That is believable: business success also depends on things I do not have
(competition, rent, owner skill, luck). I must be honest about this in the app and in class.

## 8b. Race, ethnicity and foreign-born were REMOVED (2026-11-11)
My first idea used race, ethnicity and foreign-born % as features. I removed them because:
- The app could say "% Black hurts this county". That is unfair and could hurt trust.
- Lenders and real estate users could get into legal trouble (fair lending and fair housing laws).
- The model did **not** need them: R2 was 0.152 with them and 0.158 without them.

## 8c. How fresh is the data? (checked 2026-11-11)
- BDS and CBP: newest year is **2023**. The 2024 files do not exist yet.
- ACS 5-year: 2024 exists (covers 2020-2024). I use the 2023 one (2019-2023) so the years match the BDS target.
- BLS QCEW: has **2025** data (quarterly, by county and industry). It has jobs, businesses and wages,
  but NOT closing rates. Good for "recent momentum".

## 9. Ideas to improve (next)
- Add BLS data (unemployment, wages) and religion data
- Add the number of competitors and growth trends
- Try a different year window
- Predict the top third vs the bottom third (classification) instead of an exact score

---

# PART 2 - The upgrade (2026-12-02): business IDEAS, data engineering, live ML

My teacher said the first version was too simple. The new goal: help a person with **no passion
area** find a business **idea** (not only a place), with real data engineering and live ML.

## 10. A "business idea" = a 4-digit NAICS industry
A 2-digit sector ("Retail") is too big to be an idea. A 4-digit industry is a real idea
(7225 Restaurants, 8121 Personal care, 6244 Child care). I keep an industry only if the SBA backed
**300+ loans** for it (so I have small-business data) and it is not utilities, holding companies or
government. Result: **169 ideas**. 23 use an older NAICS code; their name comes from the SBA file.

## 11. Medallion layers + meta database
`raw/interim/processed` became `bronze/silver/gold`. Every download is written in `load_log`
(size, SHA-256, version), every quality check in `dq_results`, every pipeline step in
`pipeline_runs`. Two DuckDB files: the meta file is written DURING the run, the warehouse is built at
the END and swapped in at once, so the app never sees a half-built warehouse.

## 12. Incremental load (SBA)
The SBA posts a new file every quarter (`..._asof_260930.csv`). `ingest.py` reads the SBA page,
finds the newest date, and downloads only if the file is new. It keeps the 2 newest versions.
If the page is down, it uses the newest local file.

## 13. BLS blocked my script -> PUMS instead of OEWS
My plan was BLS OEWS (jobs inside each industry). BLS refuses downloads from scripts. I did NOT
fake a web browser to get around that (it is their rule). I used the Census **ACS PUMS** API
instead (my Census key works there): 1.55 million anonymous workers with their industry and job.

## 14. Data quality checks caught 3 real problems on their FIRST run
| Table | Problem | My fix |
|---|---|---|
| BDS | 6 rows with job rates above 200% (impossible by the Census formula; tiny counties, mostly 1978-1985) | set those values to null |
| SBA | 10 loans "charged off" with no charge-off date | removed (cannot know if inside the 7 years) |
| PUMS | 0.6% of workers have a 1-digit industry code ("4MS" = some retail) | removed (too vague) |

## 15. Risk model target: "charged off within 7 years"
A fixed window is fair: every loan gets the same time to fail. Why 7 and not 5? The SBA writes
"charged off" 1-3 years after the business stops paying (median: 4.7 years after approval).
7 years catches 80% of charge-offs; 5 years only 54%. Loans from 2010-2019 all have 7 full years
in the Sept 2026 file (a check in the code stops the pipeline if not). Failure rate: 5.8%.

## 16. DATA LEAKAGE found: loan length
With `term_months` the XGBoost test ROC-AUC was **0.935**. Too good. Paid loans have standard
lengths (60, 84, 120, 300 months); charged-off loans have odd ones (52, 53, 54, 7). The SBA changes
the length after a loan fails, so the column carries the answer. **Removed.** Honest ROC-AUC: 0.65.
Lesson: a score that is too good is a warning, not a win.

## 17. Risk model: other choices
- **Out-of-time test:** train 2010-2014, early-stop on 2015-2016, test on 2017-2019. A random split
  mixes years and looks better than real life.
- **Target encoding** for industry and state (300+ codes), with cross-fitting (no leakage).
- **No class re-weighting:** I want true probabilities (calibration chart in the app).
- **Not used:** interest rate, SBA program, approval year (the person can't choose them or they move
  with the economy), and nothing about race, sex or age. I tested the SBA program: +0.005 ROC-AUC
  only, not worth one more question in the form.
- The final model is retrained on ALL years with the tree count early stopping found.

## 18. Market gap model
- One row per county x idea (512,146 rows, 62% zeros = real zeros, because CBP lists every business).
- XGBoost with a **Poisson** objective (counts). Feature "other businesses" = county total MINUS this
  idea (the total would hide the answer inside a feature).
- **Out-of-fold by state:** a model that saw the county would just remember its count, and every gap
  would be 0. Baseline = "businesses per person x population". Deviance 4.29 vs 6.01.
- `p_fewer` (Poisson) is optimistic, because real counts vary more than Poisson. I use it to rank.

## 19. Skill match
8 simple skill groups (from 35 O*NET skills). Idea profile = weighted average of its workers' job
profiles (PUMS weight). If the 4-digit code has < 150 workers, I use the 3-digit, then 2-digit group
(84 / 56 / 29 ideas). The person's ratings are centered (minus their own average) so only their
RELATIVE strengths count; idea profiles are z-scores across ideas. Fit = cosine similarity, 0-100.

## 20. County clusters
k-means on 8 standardized county facts. Silhouette is best at k=3 (0.237), but 3 groups are too
broad to help a person, so I take the best k from 4 to 8: k=4 (0.203).

## 21. Final score in the app
Weighted average of 4 ranks (0-100): fit, safety (100 - risk rank), opportunity, growth.
The person chooses the weights. A filter hides ideas whose typical startup loan is 2x+ their loan.

## 22. Two more risk-model fixes (found while testing the app)
- **Monotone constraint on loan size.** The "what if" chart had an odd spike near $150k. The data
  says bigger loans fail LESS (8.2% at ~$18k, 2.4% at ~$1.2M, `src/eda.py`), so XGBoost may only
  lower the risk when the loan grows. Cost: ROC-AUC -0.003. Gain: answers that make sense.
- **Cross-fitting bug in MY code.** The tested XGBoost was trained with `fit()` then `transform()`,
  so each training row saw its own answer inside the industry rate. Now `fit_transform()` is used
  (cross-fitting). Final honest test score: **ROC-AUC 0.647**, PR-AUC 0.101 (coin flip: 0.064).
