"""
quality.py - DATA QUALITY CHECKS. The pipeline STOPS if the data is bad.

Why? "Garbage in, garbage out." If one source changes its format (a column is renamed,
a code becomes a number, rates jump to 9999), the model would learn wrong things and nobody
would notice. These checks catch it BEFORE the bad data reaches the model or the app.

Two kinds of checks:
    1. SCHEMA checks (with the pandera library): is each column the right TYPE, inside the
       right RANGE, never empty when it must not be? Example: county_fips is text of 5 characters.
    2. RULE checks (my own): table-level rules. Example: "no duplicate county + industry",
       "at least 3,000 counties", "the failure rate is between 1% and 20%".

Every result is written to the dq_results table (data/meta/pipeline_meta.duckdb).
The app shows them in the "Data pipeline" tab.

How to run (checks every silver and gold table that exists):
    python src/quality.py
"""
import polars as pl
import pandera.polars as pa
from pandera.errors import SchemaErrors

from config import (
    ACS_CLEAN, BDS_CLEAN, CBP_CLEAN, CBP_INDUSTRY_CLEAN, COUNTY_CLUSTERS, INDUSTRY_CATALOG,
    INDUSTRY_SKILLS, MARKET_GAP, MODEL_TABLE, ONET_CLEAN, PREDICTIONS_FILE, PUMS_CLEAN, QCEW_CLEAN,
    SBA_CLEAN,
)
from meta_db import log_check


class DataQualityError(Exception):
    """Raised when an important check fails. It stops the pipeline."""


# ---------------------------------------------------------------------------
# 1. SCHEMAS (pandera). One class = the rules for one table.
# ---------------------------------------------------------------------------
FIPS = pa.Field(str_matches=r"^\d{5}$")          # county code: exactly 5 digits, as TEXT


class BdsSchema(pa.DataFrameModel):
    county_fips: str = FIPS
    sector: str = pa.Field(isin=["11", "21", "22", "23", "31-33", "42", "44-45", "48-49", "51", "52",
                                 "53", "54", "55", "56", "61", "62", "71", "72", "81"])
    year: int = pa.Field(ge=1978, le=2030)
    estabs: int = pa.Field(ge=0, nullable=True)
    estabs_exit_rate: float = pa.Field(ge=0, le=200, nullable=True)       # a rate in percent
    net_job_creation_rate: float = pa.Field(ge=-200, le=200, nullable=True)


class CbpSchema(pa.DataFrameModel):
    county_fips: str = FIPS
    cbp_est: int = pa.Field(ge=0)
    sector_share_of_jobs: float = pa.Field(ge=0, le=1, nullable=True)


class AcsSchema(pa.DataFrameModel):
    county_fips: str = pa.Field(str_matches=r"^\d{5}$", unique=True)
    total_population: float = pa.Field(ge=0, nullable=True)
    median_income: float = pa.Field(ge=1_000, le=500_000, nullable=True)
    median_age: float = pa.Field(ge=10, le=90, nullable=True)


class QcewSchema(pa.DataFrameModel):
    county_fips: str = FIPS
    recent_job_growth_pct: float = pa.Field(ge=-100, le=10_000, nullable=True)


class SbaSchema(pa.DataFrameModel):
    loan_id: int = pa.Field(unique=True)
    approval_fy: pl.Int32 = pa.Field(ge=2010, le=2019)
    loan_amount: float = pa.Field(gt=0, le=10_000_000)        # 7(a) loans are $5 million max
    term_months: float = pa.Field(ge=0, le=500, nullable=True)
    naics4: str = pa.Field(str_matches=r"^\d{4}$")
    state: str = pa.Field(str_matches=r"^[A-Z]{2}$", nullable=True)
    failed: pl.Int8 = pa.Field(isin=[0, 1])
    jobs: float = pa.Field(ge=0, nullable=True)
    business_age: str = pa.Field(isin=["startup", "new (under 2 years)", "existing",
                                       "buying a business", "unknown"])


class CbpIndustrySchema(pa.DataFrameModel):
    county_fips: str = FIPS
    naics4: str = pa.Field(str_matches=r"^\d{4}$")
    establishments: int = pa.Field(ge=1)    # CBP only has rows for counties with 1+ business


class OnetSchema(pa.DataFrameModel):
    soc6: str = pa.Field(str_matches=r"^\d{6}$")
    importance: float = pa.Field(ge=1, le=5)


class PumsSchema(pa.DataFrameModel):
    state_fips: str = pa.Field(str_matches=r"^\d{2}$")
    weight: pl.Int32 = pa.Field(ge=0)
    naics_prefix: str = pa.Field(str_matches=r"^\d{2,6}$")
    soc_prefix: str = pa.Field(str_matches=r"^\d{2,6}$")


class ModelTableSchema(pa.DataFrameModel):
    county_fips: str = FIPS
    success_score: float = pa.Field(ge=-10, le=10)


class PredictionsSchema(pa.DataFrameModel):
    county_fips: str = FIPS
    actual_percentile: int = pa.Field(ge=0, le=100)
    predicted_percentile: int = pa.Field(ge=0, le=100)


class CatalogSchema(pa.DataFrameModel):
    naics4: str = pa.Field(str_matches=r"^\d{4}$", unique=True)
    title: str
    loans: int = pa.Field(ge=1)
    failure_rate: float = pa.Field(ge=0, le=1)


class MarketGapSchema(pa.DataFrameModel):
    county_fips: str = FIPS
    naics4: str = pa.Field(str_matches=r"^\d{4}$")
    actual: int = pa.Field(ge=0)
    expected: float = pa.Field(ge=0)


class SkillsSchema(pa.DataFrameModel):
    naics4: str = pa.Field(str_matches=r"^\d{4}$", unique=True)


class ClustersSchema(pa.DataFrameModel):
    county_fips: str = pa.Field(str_matches=r"^\d{5}$", unique=True)
    cluster: int = pa.Field(ge=0, le=20)


# ---------------------------------------------------------------------------
# 2. RULES (my own table-level checks). Each rule: (name, function(table) -> (ok, details))
# ---------------------------------------------------------------------------
def no_duplicates(*keys):
    def rule(table):
        dups = table.select(keys).is_duplicated().sum()
        return dups == 0, f"{dups} duplicate rows on {keys}"
    return (f"no duplicate {' + '.join(keys)}", rule)


def at_least_rows(n):
    return (f"at least {n:,} rows", lambda t: (t.height >= n, f"{t.height:,} rows"))


def n_unique_at_least(column, n):
    def rule(table):
        count = table[column].n_unique()
        return count >= n, f"{count:,} unique {column}"
    return (f"at least {n:,} unique {column}", rule)


def mean_between(column, low, high):
    def rule(table):
        value = table[column].mean()
        return low <= value <= high, f"mean {column} = {value:.4f}"
    return (f"mean {column} between {low} and {high}", rule)


def max_null_share(column, share):
    def rule(table):
        value = table[column].null_count() / max(table.height, 1)
        return value <= share, f"{value:.1%} empty"
    return (f"{column} at most {share:.0%} empty", rule)


# Which schema and rules go with which table.  (layer, name, file, schema, rules)
TABLES = [
    ("silver", "bds_clean", BDS_CLEAN, BdsSchema,
     [at_least_rows(1_000_000), no_duplicates("county_fips", "sector", "year"),
      n_unique_at_least("county_fips", 3_000)]),
    ("silver", "cbp_clean", CBP_CLEAN, CbpSchema, [no_duplicates("county_fips", "sector")]),
    ("silver", "acs_clean", ACS_CLEAN, AcsSchema,
     [n_unique_at_least("county_fips", 3_100), max_null_share("median_income", 0.01)]),
    ("silver", "qcew_clean", QCEW_CLEAN, QcewSchema, [no_duplicates("county_fips", "sector")]),
    ("silver", "sba_loans_clean", SBA_CLEAN, SbaSchema,
     [at_least_rows(400_000), mean_between("failed", 0.01, 0.20),
      max_null_share("state", 0.01), n_unique_at_least("naics4", 250)]),
    ("silver", "cbp_industry_clean", CBP_INDUSTRY_CLEAN, CbpIndustrySchema,
     [no_duplicates("county_fips", "naics4"), n_unique_at_least("naics4", 250)]),
    ("silver", "onet_skills_clean", ONET_CLEAN, OnetSchema,
     [no_duplicates("soc6", "skill"), n_unique_at_least("skill", 35)]),
    ("silver", "pums_workers_clean", PUMS_CLEAN, PumsSchema,
     [at_least_rows(1_000_000), n_unique_at_least("state_fips", 51)]),
    ("gold", "model_table", MODEL_TABLE, ModelTableSchema,
     [no_duplicates("county_fips", "sector"), mean_between("success_score", -0.15, 0.15)]),
    ("gold", "predictions", PREDICTIONS_FILE, PredictionsSchema, [no_duplicates("county_fips", "sector")]),
    ("gold", "industry_catalog", INDUSTRY_CATALOG, CatalogSchema, [at_least_rows(100)]),
    ("gold", "market_gap", MARKET_GAP, MarketGapSchema, [no_duplicates("county_fips", "naics4")]),
    ("gold", "industry_skills", INDUSTRY_SKILLS, SkillsSchema, [at_least_rows(100)]),
    ("gold", "county_clusters", COUNTY_CLUSTERS, ClustersSchema, [n_unique_at_least("cluster", 3)]),
]


# ---------------------------------------------------------------------------
# 3. RUN THE CHECKS
# ---------------------------------------------------------------------------
def check_table(layer, name, table, schema, rules, raise_on_fail=True):
    """
    Check one table. Write one result line per COLUMN (schema) and per RULE.
    Returns the number of failed checks. Raises DataQualityError if something failed.
    """
    failed = 0

    # --- 1. schema checks (pandera). lazy=True = find ALL problems, not only the first one.
    try:
        schema.validate(table, lazy=True)
        problems = None
    except SchemaErrors as errors:
        problems = errors.failure_cases
    for column in schema.to_schema().columns:
        bad = None if problems is None else problems.filter(pl.col("column") == column)
        ok = bad is None or bad.height == 0
        details = "" if ok else "; ".join(sorted(set(bad["check"].cast(pl.Utf8).to_list())))[:500]
        log_check(layer, name, f"column {column}: type and rules", ok, table.height,
                  0 if ok else bad.height, details)
        failed += 0 if ok else 1
    if problems is not None:   # problems not tied to one column (like a missing column)
        other = problems.filter(pl.col("column").is_null() | ~pl.col("column").is_in(
            list(schema.to_schema().columns)))
        if other.height:
            log_check(layer, name, "table structure", False, table.height, other.height,
                      "; ".join(other["check"].cast(pl.Utf8).to_list())[:500])
            failed += 1

    # --- 2. rule checks
    for rule_name, rule in rules:
        ok, details = rule(table)
        log_check(layer, name, rule_name, ok, table.height, 0 if ok else 1, details)
        failed += 0 if ok else 1

    status = "OK" if failed == 0 else f"{failed} FAILED"
    print(f"  [{layer}] {name:<22} {table.height:>10,} rows  ->  {status}")
    if failed and raise_on_fail:
        raise DataQualityError(f"{name}: {failed} checks failed. See dq_results in the meta database.")
    return failed


def check_files(names=None, raise_on_fail=True):
    """Check the tables in TABLES (all of them, or only the names given) that exist on disk."""
    total_failed = 0
    for layer, name, path, schema, rules in TABLES:
        if names is not None and name not in names:
            continue
        if not path.exists():
            continue
        total_failed += check_table(layer, name, pl.read_parquet(path), schema, rules, raise_on_fail)
    return total_failed


def main():
    print("DATA QUALITY: checking every silver and gold table")
    failed = check_files(raise_on_fail=False)
    print("All checks passed." if failed == 0 else f"{failed} checks FAILED.")


if __name__ == "__main__":
    main()
