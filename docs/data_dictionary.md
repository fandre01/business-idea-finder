# Data Dictionary

Short notes for every column. Fill the `TODO` parts after you load each file.

**Rules:**
- `D` in a Census file means **hidden for privacy**. `N` means **not available**. Change both to null (`null_values=["D", "N"]`). If you forget `N`, the rate columns load as text.
- `st` and `cty` are **text**, not numbers. Join key: `st` + `cty` = county FIPS (5 characters, example `16001`).

---

## 1. BDS: Business Dynamics Statistics (county x sector)

- **File:** `bds2023_st_cty_sec.csv` (about 275 MB)
- **Source:** Census Bureau, https://www2.census.gov/programs-surveys/bds/tables/time-series/2023/
- **One row =** one county, one industry sector, one year
- **Columns checked from the real file header**

### Keys

| Column | Meaning | Type | Example |
|---|---|---|---|
| `year` | Year of the data | int | 1978 |
| `st` | State FIPS code (2 characters) | text | `01` |
| `cty` | County FIPS code (3 characters) | text | `001` |
| `sector` | Industry sector (2-digit NAICS). 19 values: `11 21 22 23 31-33 42 44-45 48-49 51 52 53 54 55 56 61 62 71 72 81`. Some are ranges, so they are text. | text | `11` |

### Size of the county

| Column | Meaning | Type |
|---|---|---|
| `firms` | Number of firms | int |
| `estabs` | Number of establishments (one place of business) | int |
| `emp` | Number of jobs | int |
| `denom` | Average jobs between this year and last year (used to make rates) | int |

### Success measures (my target comes from here)

| Column | Meaning | Good or bad? |
|---|---|---|
| `estabs_entry` | New establishments opened | Growth |
| `estabs_entry_rate` | New establishments, in percent | Higher = growth |
| `estabs_exit` | Establishments that closed | Bad |
| `estabs_exit_rate` | Closed establishments, in percent | **Lower = better survival** |
| `job_creation` | Jobs added | Good |
| `job_creation_births` | Jobs added by new establishments | Good |
| `job_creation_continuers` | Jobs added by old establishments that grew | Good |
| `job_creation_rate_births` | Jobs from new establishments, in percent | |
| `job_creation_rate` | Jobs added, in percent | Higher = better |
| `job_destruction` | Jobs lost | Bad |
| `job_destruction_deaths` | Jobs lost because establishments closed | Bad |
| `job_destruction_continuers` | Jobs lost by old establishments that shrank | Bad |
| `job_destruction_rate_deaths` | Jobs lost from closings, in percent | |
| `job_destruction_rate` | Jobs lost, in percent | Lower = better |
| `net_job_creation` | Jobs added minus jobs lost | Good if positive |
| `net_job_creation_rate` | Net jobs, in percent | **Higher = better growth** |
| `reallocation_rate` | How much jobs move around (churn) | Info only |
| `firmdeath_firms` | Firms that closed | Bad |
| `firmdeath_estabs` | Establishments lost because the firm closed | Bad |
| `firmdeath_emp` | Jobs lost because the firm closed | Bad |

> **Important:** BDS gives **entry and exit rates** each year. It does **not** give the "5-year survival" number at county level. So my success score will use **exit rate (low is good)** and **net job creation rate (high is good)**. Write this in `decisions.md`.

---

## 2. CBP: County Business Patterns

- **File:** `cbp23co.zip` (about 13 MB)
- **Source:** Census Bureau, https://www2.census.gov/programs-surveys/cbp/datasets/2023/
- **One row =** one county, one NAICS industry code, one year
- **Inside the zip:** `cbp23co.txt` (about 108 MB, comma separated)
- **Columns checked from the real file header**

| Column | Meaning | Type | Example |
|---|---|---|---|
| `fipstate` | State FIPS code (2 characters) | text | `01` |
| `fipscty` | County FIPS code (3 characters) | text | `001` |
| `naics` | Industry code. `------` means all industries (total). `11----` means sector 11. | text | `11----` |
| `emp_nf` | Note about `emp`. Letters show a range or noise added for privacy. | text | `G` |
| `emp` | Employees in the week of March 12 | int | 12749 |
| `qp1_nf` | Note about `qp1` | text | `G` |
| `qp1` | First quarter pay, in thousands of dollars | int | 125014 |
| `ap_nf` | Note about `ap` | text | `G` |
| `ap` | Annual pay, in thousands of dollars | int | 527009 |
| `est` | Number of establishments | int | 968 |
| `n<5` ... `n1000` | Number of establishments by size (jobs): under 5, 5-9, 10-19, 20-49, 50-99, 100-249, 250-499, 500-999, 1000 or more | int | 471 |
| `n1000_1` ... `n1000_4` | Establishments with 1000+ jobs, split into more size groups | int | `N` |

> **Important:** In CBP the `naics` code has 6 characters. Sector codes are padded with `-`. To join with BDS, keep only the 2-digit sector rows (example `11----`). BDS also groups some sectors together (like 31-33), so check the BDS `sector` values after you load them.
> Also: `N` and other letters in the size columns mean "not available". Turn them into nulls.

---

## 3. ACS: American Community Survey (county, 5-year estimates)

- **File:** `acs5_2023_county.json` (365 KB, 3,222 counties plus a header row)
- **Source:** Census API, https://api.census.gov/data/2023/acs/acs5
- **One row =** one county. Values are **text** in the JSON, so change them to numbers.
- **Format:** a list of lists. The first row is the column names.

| Raw column | Meaning | My name later |
|---|---|---|
| `NAME` | County and state name | `county_name` |
| `state` | State FIPS (2 characters) | `st` |
| `county` | County FIPS (3 characters) | `cty` |
| `B01003_001E` | Total population | `total_population` |
| `B19013_001E` | Median household income (dollars) | `median_household_income` |
| `B01002_001E` | Median age | `median_age` |
| `B02001_001E` | Total people (race table) | `race_total` |
| `B02001_002E` | White alone | `white` |
| `B02001_003E` | Black alone | `black` |
| `B02001_005E` | Asian alone | `asian` |
| `B03003_003E` | Hispanic or Latino | `hispanic` |
| `B05002_001E` | Total people (birthplace table) | `birth_total` |
| `B05002_013E` | Foreign born | `foreign_born` |

**Percent columns to make yourself in `features.py`:** `pct_white`, `pct_black`, `pct_asian`, `pct_hispanic`, `pct_foreign_born` (each count divided by its total, times 100).

> Small counties can have a bad income value (a negative number like `-666666666`). Change these to null.

---

## 4. My new columns (made in `features.py`)

| Column | Meaning | How |
|---|---|---|
| `county_fips` | 5-character county code | `st` + `cty` |
| `success_score` | My target for ML | TODO: combine low exit rate and high net job creation rate |
| TODO | | |

---

## 5. Later (optional)

- BLS unemployment and wages
- U.S. Religion Census

---

# NEW TABLES (added 2026-12-02)

The data folders now follow the **medallion** layers: `data/bronze` (raw), `data/silver` (clean),
`data/gold` (final + warehouse). Pipeline records live in `data/meta/pipeline_meta.duckdb`.

## SILVER: `sba_loans_clean.parquet` (one row = one SBA 7(a) loan, 2010-2019)

Source: SBA FOIA file `FOIA_7a_FY2010_FY2019_asof_260930.csv`. Owner names, streets and bank
details are **dropped** (privacy). Cancelled loans are removed.

| Column | Meaning | Type |
|---|---|---|
| `loan_id` | my row number (the SBA file has no loan number) | int |
| `approval_date`, `approval_fy` | when the SBA approved the loan; fiscal year | date, int |
| `loan_amount` | gross approved amount ($) | float |
| `term_months` | loan length. **NOT a model feature: it leaks the outcome** | float |
| `naics6`, `naics4`, `naics2`, `naics6_title` | industry codes and name | text |
| `state` | where the business is (project state, else owner state) | text, like `ID` |
| `business_age` | startup / new (under 2 years) / existing / buying a business / unknown | text |
| `business_type` | individual / corporation / partnership | text |
| `is_franchise`, `is_line_of_credit`, `has_collateral` | 0 or 1 | int |
| `loan_program` | SBA program (Express, Preferred Lenders ...) | text |
| `loan_status` | PIF (paid in full), CHGOFF (charged off), EXEMPT (still active) | text |
| `failed` | **TARGET**: 1 = charged off within 84 months (7 years) of approval | int 0/1 |

## SILVER: `cbp_industry_clean.parquet` (one row = county + 4-digit industry)
`county_fips`, `naics4`, `establishments` (businesses), `employees`. CBP 2023.

## SILVER: `onet_skills_clean.parquet` (one row = job + skill)
`soc6` (6-digit job code), `skill` (35 O*NET skills), `importance` (1-5).

## SILVER: `pums_workers_clean.parquet` (one row = one anonymous worker, 1.55 million)
`state_fips`, `weight` (people this record stands for), `naics_prefix` (industry digits),
`soc_prefix` (job digits), `self_employed` (true = owns their business).

## SILVER: `naics_titles_clean.parquet`
`naics` (2-6 digits), `title` (official 2022 name).

## GOLD: `industry_catalog.parquet` (one row = one business idea, 169)
4-digit industries with 300+ SBA loans (not utilities / holding companies / government).
`loans`, `failure_rate`, `median_loan`, `median_startup_loan`, `median_jobs`, `franchise_share`,
`startup_share`, `in_cbp` (has county data), `old_naics_code` (name came from the SBA file).

## GOLD: `industry_skills.parquet` (one row = one idea)
8 skill groups (raw 1-5 and `z_` = z-score across ideas), `match_level` (4/3/2-digit PUMS match),
`workers_in_survey`, `self_employed_share`.

## GOLD: `market_gap.parquet` (one row = county + idea, 512,146)
`actual` (businesses 2023), `expected` (out-of-fold XGBoost Poisson), `baseline_expected`
(per-person rule), `gap` = expected - actual, `actual_vs_expected` = (actual+1)/(expected+1),
`p_fewer` = Poisson chance of this few or fewer, `per_10k_people`.

## GOLD: `county_clusters.parquet`
`county_fips`, `cluster` (0-3), `cluster_name` (like "Small population, older people").

## GOLD: `warehouse.duckdb` (star schema)
Dimensions: `dim_state`, `dim_sector`, `dim_county`, `dim_industry`.
Facts: `fact_sba_loan`, `fact_market`, `fact_county_sector`.
Views: `v_state_idea_market`, `v_state_sector_growth`, `v_state_idea_loans`.
Also: `model_metrics`, `risk_test_predictions`, and copies of `load_log`, `dq_results`, `pipeline_runs`.

## META: `pipeline_meta.duckdb`
- `load_log`: source, file, url, version, bytes, sha256, action (downloaded / already_had / new_version), time
- `dq_results`: layer, table, check, passed, rows checked, failed rows, details, time
- `pipeline_runs`: run id, step, status, seconds, time
