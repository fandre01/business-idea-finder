"""
warehouse.py - STEP 10: build the GOLD warehouse (DuckDB, star schema).

WHAT IS A STAR SCHEMA?
    The classic way to store data for analysis (used in data warehouses like Snowflake).
    In the MIDDLE: FACT tables = things that happened or were measured (a loan, a count).
    AROUND them:   DIMENSION tables = the "who / what / where" that facts point to.

                      dim_state
                          |
        dim_sector -- dim_county -- fact_market -- dim_industry -- fact_sba_loan
             \\            |                           |
              \\-- fact_county_sector                 (skills + SBA facts per idea)

    dim_state          one row per state ("ID", "16", "Idaho")
    dim_county         one row per county (people, income, cluster group)
    dim_sector         one row per 2-digit sector ("72", "Food & Lodging")
    dim_industry       one row per 4-digit industry (name, SBA facts, skill profile, is_idea)
    fact_sba_loan      one row per SBA loan (479,000)             -> dim_industry, dim_state
    fact_market        one row per county x idea (expected vs real) -> dim_county, dim_industry
    fact_county_sector one row per county x sector (success score)  -> dim_county, dim_sector

    PRIMARY KEY = a column that is unique for each row (like county_fips in dim_county).
    FOREIGN KEY = a column that MUST exist in a dimension. If a fact points to a county that is
                  not in dim_county, DuckDB REFUSES the row. So the database itself checks the joins.

The warehouse also has VIEWS (saved SQL queries) that the app uses, and copies of the
pipeline records (load log, quality checks, runs), so the app can show the pipeline health.

How to run:
    python src/warehouse.py
"""
import json
import os

import duckdb
import polars as pl

from config import (
    ACS_CLEAN, COUNTY_CLUSTERS, INDUSTRY_CATALOG, INDUSTRY_SKILLS, MARKET_GAP, META_DB,
    MODEL_METRICS, MODELS_DIR, NAICS_TITLES_CLEAN, PREDICTIONS_FILE, SBA_CLEAN, SBA_TEST_PREDICTIONS,
    SECTOR_NAMES, STATES, WAREHOUSE_DB, sector_of,
)
from skill_match import GROUPS

DDL = """
CREATE TABLE dim_state (
    state_code  VARCHAR PRIMARY KEY,          -- postal code, like 'ID'
    state_fips  VARCHAR UNIQUE NOT NULL,      -- Census code, like '16'
    state_name  VARCHAR NOT NULL
);
CREATE TABLE dim_sector (
    sector      VARCHAR PRIMARY KEY,          -- like '72' or '44-45'
    sector_name VARCHAR NOT NULL
);
CREATE TABLE dim_county (
    county_fips        VARCHAR PRIMARY KEY,
    county_name        VARCHAR,
    state_code         VARCHAR REFERENCES dim_state (state_code),
    population         DOUBLE,
    median_income      DOUBLE,
    median_age         DOUBLE,
    median_rent        DOUBLE,
    cluster            INTEGER,
    cluster_name       VARCHAR
);
CREATE TABLE dim_industry (
    naics4             VARCHAR PRIMARY KEY,
    title              VARCHAR,
    sector             VARCHAR REFERENCES dim_sector (sector),
    is_idea            BOOLEAN NOT NULL,      -- TRUE = shown as a business idea in the app
    loans              INTEGER,
    failure_rate       DOUBLE,
    median_loan        DOUBLE,
    median_startup_loan DOUBLE,
    median_jobs        DOUBLE,
    franchise_share    DOUBLE,
    startup_share      DOUBLE,
    in_cbp             BOOLEAN,
    match_level        VARCHAR,
    self_employed_share DOUBLE,
    {skill_columns}
);
CREATE TABLE fact_sba_loan (
    loan_id            BIGINT PRIMARY KEY,
    naics4             VARCHAR NOT NULL REFERENCES dim_industry (naics4),
    state_code         VARCHAR REFERENCES dim_state (state_code),
    approval_fy        INTEGER NOT NULL,
    loan_amount        DOUBLE NOT NULL,
    jobs               DOUBLE,
    is_franchise       TINYINT,
    business_age       VARCHAR,
    business_type      VARCHAR,
    is_line_of_credit  TINYINT,
    has_collateral     TINYINT,
    loan_program       VARCHAR,
    failed             TINYINT NOT NULL CHECK (failed IN (0, 1))
);
CREATE TABLE fact_market (
    county_fips        VARCHAR NOT NULL REFERENCES dim_county (county_fips),
    naics4             VARCHAR NOT NULL REFERENCES dim_industry (naics4),
    actual             INTEGER NOT NULL CHECK (actual >= 0),
    expected           DOUBLE NOT NULL CHECK (expected >= 0),
    baseline_expected  DOUBLE,
    gap                DOUBLE,
    actual_vs_expected DOUBLE,
    p_fewer            DOUBLE,
    per_10k_people     DOUBLE,
    PRIMARY KEY (county_fips, naics4)
);
CREATE TABLE fact_county_sector (
    county_fips        VARCHAR NOT NULL REFERENCES dim_county (county_fips),
    sector             VARCHAR NOT NULL REFERENCES dim_sector (sector),
    actual_score       DOUBLE,
    predicted_score    DOUBLE,
    actual_percentile  INTEGER,
    predicted_percentile INTEGER,
    avg_exit_rate      DOUBLE,
    avg_net_job_creation_rate DOUBLE,
    avg_estabs         DOUBLE,
    recent_job_growth_pct DOUBLE,
    recent_business_growth_pct DOUBLE,
    helps              VARCHAR,
    hurts              VARCHAR,
    PRIMARY KEY (county_fips, sector)
);
"""

VIEWS = """
-- One row per state x idea: how many businesses exist vs how many the model expects.
CREATE VIEW v_state_idea_market AS
SELECT c.state_code, m.naics4,
       COUNT(*)                                   AS counties,
       SUM(m.actual)                              AS actual,
       ROUND(SUM(m.expected), 1)                  AS expected,
       ROUND(SUM(m.expected) - SUM(m.actual), 1)  AS gap,
       ROUND((SUM(m.actual) + 1) / (SUM(m.expected) + 1), 3) AS actual_vs_expected,
       SUM(CASE WHEN m.p_fewer < 0.05 AND m.gap >= 2 THEN 1 ELSE 0 END) AS shortage_counties
FROM fact_market m JOIN dim_county c USING (county_fips)
GROUP BY c.state_code, m.naics4;

-- One row per state x sector: is the sector growing right now? (median county, BLS 2023-2025)
CREATE VIEW v_state_sector_growth AS
SELECT c.state_code, f.sector,
       MEDIAN(f.recent_job_growth_pct) AS job_growth_pct,
       COUNT(*)                        AS counties
FROM fact_county_sector f JOIN dim_county c USING (county_fips)
GROUP BY c.state_code, f.sector;

-- SBA facts per state x idea (real loans, real outcomes)
CREATE VIEW v_state_idea_loans AS
SELECT state_code, naics4, COUNT(*) AS loans, AVG(failed) AS failure_rate,
       MEDIAN(loan_amount) AS median_loan
FROM fact_sba_loan GROUP BY state_code, naics4;
"""


def state_tables():
    rows = [{"state_code": k, "state_fips": v[0], "state_name": v[1]} for k, v in STATES.items()]
    return pl.DataFrame(rows)


def sector_table():
    extra = {"92": "Public Administration", "99": "Not classified"}
    return pl.DataFrame({"sector": list({**SECTOR_NAMES, **extra}),
                         "sector_name": list({**SECTOR_NAMES, **extra}.values())})


def county_dimension(states):
    fips_to_code = dict(zip(states["state_fips"], states["state_code"]))
    acs = pl.read_parquet(ACS_CLEAN)
    clusters = pl.read_parquet(COUNTY_CLUSTERS).select("county_fips", "cluster", "cluster_name")
    return acs.join(clusters, on="county_fips", how="left").select(
        "county_fips", "county_name",
        pl.col("state_fips").replace_strict(fips_to_code, default=None).alias("state_code"),
        pl.col("total_population").alias("population"),
        "median_income", "median_age", "median_rent", "cluster", "cluster_name",
    )


def industry_dimension(loans):
    """Every 4-digit code that appears in the loans or the catalog (ideas get is_idea = TRUE)."""
    titles = pl.read_parquet(NAICS_TITLES_CLEAN).rename({"naics": "naics4"})
    catalog = pl.read_parquet(INDUSTRY_CATALOG)
    skills = pl.read_parquet(INDUSTRY_SKILLS).drop(GROUPS + ["workers_in_survey"])
    skills = skills.rename({f"z_{g}": skill_column(g) for g in GROUPS})

    all_codes = loans.group_by("naics4").agg(pl.col("naics6_title").mode().first().alias("loan_title"))
    table = (
        all_codes.join(titles, on="naics4", how="left")
        .join(catalog.drop("title", "naics2", "sector", "sector_name", "old_naics_code"), on="naics4", how="left")
        .join(skills, on="naics4", how="left")
        .with_columns(
            pl.coalesce("title", "loan_title").alias("title"),
            pl.col("naics4").str.slice(0, 2).map_elements(sector_of, return_dtype=pl.Utf8).alias("sector"),
            pl.col("naics4").is_in(catalog["naics4"].implode()).alias("is_idea"),
        )
    )
    return table.select("naics4", "title", "sector", "is_idea", "loans", "failure_rate", "median_loan",
                        "median_startup_loan", "median_jobs", "franchise_share", "startup_share", "in_cbp",
                        "match_level", "self_employed_share", *[skill_column(g) for g in GROUPS])


def skill_column(group):
    """'Money and numbers' -> 'skill_money_and_numbers' (a safe SQL column name)."""
    clean = "".join(ch if ch.isalnum() else "_" for ch in group.lower())
    return "skill_" + "_".join(part for part in clean.split("_") if part)


def build(path):
    """Build the whole warehouse in a NEW file at `path`."""
    con = duckdb.connect(str(path))
    con.execute(DDL.replace("{skill_columns}", ",\n    ".join(f"{skill_column(g)} DOUBLE" for g in GROUPS)))

    states = state_tables()
    loans = pl.read_parquet(SBA_CLEAN)
    tables = {
        "dim_state": states,
        "dim_sector": sector_table(),
        "dim_county": county_dimension(states),
        "dim_industry": industry_dimension(loans),
        "fact_sba_loan": loans.select(
            "loan_id", "naics4",
            pl.when(pl.col("state").is_in(states["state_code"].implode())).then(pl.col("state"))
            .alias("state_code"),
            "approval_fy", "loan_amount", "jobs", "is_franchise", "business_age", "business_type",
            "is_line_of_credit", "has_collateral", "loan_program", "failed"),
        "fact_market": pl.read_parquet(MARKET_GAP).select(
            "county_fips", "naics4", "actual", "expected", "baseline_expected", "gap",
            "actual_vs_expected", "p_fewer", "per_10k_people"),
        "fact_county_sector": pl.read_parquet(PREDICTIONS_FILE).select(
            "county_fips", "sector", "actual_score", "predicted_score", "actual_percentile",
            "predicted_percentile", "avg_exit_rate", "avg_net_job_creation_rate", "avg_estabs",
            "recent_job_growth_pct", "recent_business_growth_pct", "helps", "hurts"),
    }
    # Load dimensions FIRST, then facts (a fact can only point to a row that already exists)
    for name, frame in tables.items():
        con.register("incoming", frame.to_arrow())
        con.execute(f"INSERT INTO {name} SELECT * FROM incoming")
        con.unregister("incoming")
        print(f"  {name:<20} {frame.height:>10,} rows")

    con.execute(VIEWS)

    # Model scores and test predictions (the app draws charts from them)
    metrics = json.loads(MODEL_METRICS.read_text()) if MODEL_METRICS.exists() else {}
    success_scores = MODELS_DIR / "model_scores.csv"   # made by train_models.py (county success)
    if success_scores.exists():
        metrics["success_model"] = {row["model"]: row for row in pl.read_csv(success_scores).to_dicts()}
    con.execute("CREATE TABLE model_metrics (model VARCHAR PRIMARY KEY, metrics JSON)")
    for key, value in metrics.items():
        con.execute("INSERT INTO model_metrics VALUES (?, ?)", [key, json.dumps(value, default=str)])
    con.execute(f"CREATE TABLE risk_test_predictions AS SELECT * FROM read_parquet('{SBA_TEST_PREDICTIONS.as_posix()}')")

    # Copies of the pipeline records (load log, quality checks, run history)
    con.execute(f"ATTACH '{META_DB.as_posix()}' AS meta (READ_ONLY)")
    for table in ("load_log", "dq_results", "pipeline_runs"):
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM meta.{table}")
    con.execute("DETACH meta")
    con.close()


def main():
    print("STEP 10: Building the DuckDB warehouse (star schema)")
    temporary = WAREHOUSE_DB.with_suffix(".building.duckdb")
    temporary.unlink(missing_ok=True)
    build(temporary)
    # Build in a temporary file, then SWAP it in at the end. If anything fails in the middle,
    # the app keeps using the old (good) warehouse. Nobody ever sees a half-built warehouse.
    try:
        os.replace(temporary, WAREHOUSE_DB)
    except PermissionError:
        raise SystemExit("The warehouse file is in use. Stop the app (shiny), then run this again.")
    size = WAREHOUSE_DB.stat().st_size / 1e6
    print(f"  Saved {WAREHOUSE_DB.name} ({size:.1f} MB)")
    print("Done.")


if __name__ == "__main__":
    main()
