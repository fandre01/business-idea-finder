# Business Idea & Location Finder

**Author:** Fabrice Andre | **School:** BYU-Idaho | **Major:** Data Science | **Senior project**

**Try the live app:** https://01a256b1-dcb9-1ca9-8970-c2afd1b7b0ac.share.connect.posit.cloud (free hosting on Posit Connect Cloud; if it was sleeping, wait about 1 minute)

> Many people want to start a business but have **no specific passion**. This project helps them
> find a business idea that **fits their skills**, has a **lower risk of failure**, has **room in the
> market**, and is **growing** — using 7 public data sources, a real data pipeline, and live machine learning.

---

## 1. What the app does

The person answers a short form: **skills** (8 sliders), **state / county**, **loan size**, jobs,
startup or existing, franchise or not. In less than a second, the app scores **169 business ideas**:

| Part of the score | What it means | How it is made |
|---|---|---|
| **Fit** | the idea uses the skills you are good at | O\*NET skills × 1.5 million real workers (Census PUMS), cosine similarity |
| **Safety** | low chance the business loan is not paid back | **live** XGBoost prediction from 479,000 real SBA loans, for *your* numbers |
| **Opportunity** | fewer businesses than expected in your area | XGBoost **Poisson** model: expected vs real number of businesses per county |
| **Growth** | the industry is adding jobs in your state | BLS QCEW, end of 2023 → end of 2025 |

Then the **deep dive** shows, for one idea: *why* your risk is what it is (**SHAP**), a
**"what if I borrow more?"** curve, and the **counties where this business is missing**.

The **Models & pipeline** tab shows the model scores, calibration, data-quality checks, the load
log and the last pipeline run — so anyone can see how much to trust the numbers.

---

## 2. Architecture (data engineering)

```mermaid
flowchart LR
    subgraph Sources["7 public sources"]
        SBA[SBA 7a loans]; CBP[Census CBP]; BDS[Census BDS]; ACS[Census ACS API]
        PUMS[ACS PUMS API]; ONET[O*NET skills]; QCEW[BLS QCEW]
    end
    Sources -->|ingest.py<br/>incremental + load log| B[(BRONZE<br/>raw files)]
    B -->|clean_*.py<br/>types, no private data| S[(SILVER<br/>parquet)]
    S -->|quality.py<br/>pandera checks| S
    S --> M[ML models<br/>risk · gap · skills · clusters · success]
    M --> G[(GOLD<br/>DuckDB star schema)]
    G -->|quality.py| G
    G --> APP[Shiny app<br/>live inference]
    P{{Prefect flow<br/>pipeline.py}} -.runs.-> B & S & M & G
```

| Idea | Where |
|---|---|
| **Medallion layers** (bronze → silver → gold) | `data/bronze`, `data/silver`, `data/gold` |
| **Incremental, idempotent ingest** — reads the SBA page, downloads only a *new* quarterly file; SHA-256 fingerprints; retries | `src/ingest.py` |
| **Load log, quality results, run history** in a meta database | `src/meta_db.py` → `data/meta/pipeline_meta.duckdb` |
| **Data quality gates** — pandera schemas + table rules; the pipeline **stops** on bad data | `src/quality.py` |
| **Privacy** — owner names and addresses never leave bronze | `src/clean_new_sources.py` |
| **Star schema** with primary + foreign keys, and SQL views | `src/warehouse.py` → `data/gold/warehouse.duckdb` |
| **Orchestration** — DAG, retries, a parallel step, step timing | `src/pipeline.py` (Prefect) |
| **Atomic swap** — the warehouse is built in a temp file, then swapped in | `src/warehouse.py` |
| **Containers** — one image; compose runs pipeline, then app | `Dockerfile`, `docker-compose.yml` |
| **CI** — compile + tests on every push | `.github/workflows/ci.yml` |

### The star schema

```
                 dim_state
                     |
 dim_sector --- dim_county --- fact_market --- dim_industry --- fact_sba_loan
      \              |                         (skills + SBA facts)
       \--- fact_county_sector
```

---

## 3. Machine learning (5 models, 4 kinds of ML)

| # | Model | Type | How it is tested | Result |
|---|---|---|---|---|
| 1 | **Loan risk** (SBA loan not paid back within 7 years) | classification, XGBoost + target encoding | **out-of-time**: train 2010-2016, test 2017-2019 | ROC-AUC **0.65** (industry average: 0.59, logistic: 0.64) |
| 2 | **Market gap** (expected number of businesses) | count regression, XGBoost **Poisson** | 5 folds **split by state**, out-of-fold | deviance **4.29** vs 6.01 for the per-person rule |
| 3 | **Skill match** | content-based recommender, cosine similarity | sanity checks on example people | — |
| 4 | **County groups** | unsupervised, k-means | silhouette score for k = 3..8 | 4 groups |
| 5 | **County success** (the first version of the project) | regression, XGBoost + SHAP | 5 folds split by state | R² 0.16 (honest, modest) |

**Leakage I found and fixed:** with the loan *length* as a feature, the risk model scored ROC-AUC
0.935 — too good to be true. Paid loans have standard lengths (60, 84, 120 months); failed loans
have odd ones (52, 53, 54...). The SBA changes the length after a loan fails, so the column
"knew" the answer. I removed it. The honest score is 0.65. Details in `docs/decisions.md`.

---

## 4. Data sources (all public and free)

| Source | What I use | Size |
|---|---|---|
| **SBA 7(a) FOIA** (data.sba.gov) | 479,000 loans 2010-2019: industry, state, size, outcome | 255 MB |
| **Census CBP 2023** | businesses per county, 4-digit industries | 13 MB |
| **Census BDS 2023** | business openings / closings by county and sector | 275 MB |
| **Census ACS 5-year 2023** (API) | population, income, rent, education, poverty | small |
| **Census ACS PUMS 2024** (API, 51 calls) | 1.55 million anonymous workers: industry + job | 66 MB |
| **O\*NET 30.2** | importance of 35 skills for 900 jobs | 6 MB |
| **BLS QCEW** | jobs and wages, 2023 Q4 and 2025 Q4 | 35 MB |
| **Census NAICS 2022** | official industry names | small |

---

## 5. How to run

**Once:** `pip install -r requirements.txt`, and put a free Census key in `.env`
(`CENSUS_API_KEY=...`, from api.census.gov/data/key_signup.html).

```
python src/pipeline.py          # the whole pipeline (about 6 minutes after the first download)
shiny run app/app.py            # the app -> http://127.0.0.1:8000
pytest                          # the tests
```

Options: `python src/pipeline.py --skip-ingest` (no internet), `--deploy` (rebuild `deploy/`).
With Docker: `docker compose up --build`. Prefect dashboard: `prefect server start`.

---

## 6. Folder map

```
SeniorProjectFall2026/
├── src/
│   ├── pipeline.py            <- runs everything (Prefect flow)
│   ├── config.py              <- all settings in one place
│   ├── ingest.py              <- bronze: download, incremental, load log
│   ├── meta_db.py             <- load log, quality results, run history (DuckDB)
│   ├── load_data.py, clean_data.py, clean_new_sources.py   <- silver
│   ├── quality.py             <- data quality checks (pandera)
│   ├── join_data.py, features.py, train_models.py, explain_model.py, predict.py  <- success model
│   ├── build_catalog.py       <- the 169 business ideas
│   ├── train_risk_model.py    <- loan risk (classification)
│   ├── gap_model.py           <- market gap (Poisson)
│   ├── skill_match.py         <- recommender
│   ├── cluster_counties.py    <- k-means
│   ├── warehouse.py           <- gold: DuckDB star schema
│   ├── idea_engine.py         <- live scoring for the app
│   ├── chatbot.py             <- the assistant
│   └── build_deploy.py        <- small copy of the app for hosting
├── app/app.py                 <- the Shiny app (5 tabs)
├── data/bronze | silver | gold | meta
├── models/                    <- saved models + model_metrics.json
├── tests/                     <- pytest (fake data + real-data checks)
├── docs/decisions.md          <- every choice and why
├── docs/data_dictionary.md
├── Dockerfile, docker-compose.yml, .github/workflows/ci.yml
└── deploy/                    <- ready to upload to Hugging Face Spaces
```

---

## 7. Honest limits

1. **Related, not cause.** The data shows what goes *with* success, not what *causes* it.
2. SBA data only has businesses that **got** a loan. "Not paid back" is not exactly "closed".
3. The risk model is useful for **ranking** but far from perfect (ROC-AUC 0.65).
4. The market gap uses county borders; people also shop in the next county.
5. Poisson "shortage" p-values are optimistic (real counts vary more than Poisson assumes).
   I use them to **rank**, not as proof.
6. This is a starting point for research, **not** financial advice.
