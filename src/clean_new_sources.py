"""
clean_new_sources.py - STEP 3b: clean the NEW sources (bronze -> silver).

    SBA loans  -> sba_loans_clean.parquet      one row = one loan (546,000 loans)
    CBP detail -> cbp_industry_clean.parquet   one row = one county + one 4-digit industry
    O*NET      -> onet_skills_clean.parquet    one row = one job + one skill (importance 1-5)
    PUMS       -> pums_workers_clean.parquet   one row = one real worker (1.5 million, no names)

PRIVACY (an important data engineering rule)
    The SBA file has the owner's NAME and STREET ADDRESS (sometimes a person, like "Maria Lopez").
    I do not need them, so they NEVER leave the bronze layer. The silver table has no names.

How to run:
    python src/clean_new_sources.py
"""
import io
import json
import zipfile

import polars as pl

from config import (
    CBP_FILE, CBP_INDUSTRY_CLEAN, CENSUS_NULL_CODES, NAICS_TITLES_CLEAN, NAICS_TITLES_FILE,
    ONET_CLEAN, ONET_SKILLS_FILE,
    PUMS_CLEAN, PUMS_DIR, SBA_CLEAN, SBA_DIR, SBA_FAIL_WINDOW_MONTHS, SBA_YEARS,
)

# ---------------------------------------------------------------------------
# SBA 7(a) loans
# ---------------------------------------------------------------------------
# Only these columns go to silver. (No name, no street, no bank: not needed, and private.)
SBA_KEEP = [
    "ApprovalDate", "ApprovalFY", "GrossApproval", "TermInMonths", "NaicsCode", "NaicsDescription",
    "FranchiseCode", "ProjectState", "BorrState", "BusinessType", "BusinessAge", "LoanStatus",
    "ChargeOffDate", "RevolverStatus", "JobsSupported", "CollateralInd", "ProcessingMethod",
]

# The SBA writes the age of the business in many ways. I make 4 simple groups.
BUSINESS_AGE_GROUPS = {
    "Startup, Loan Funds will Open Business": "startup",
    "New, Less than 1 Year old": "new (under 2 years)",
    "Less than 2 years old but at least 1": "new (under 2 years)",
    "Less than 3 years old but at least 2": "existing",
    "Less than 4 years old but at least 3": "existing",
    "Less than 5 years old but at least 4": "existing",
    "Existing or more than 2 years old": "existing",
    "Existing, 5 or more years": "existing",
    "Change of Ownership": "buying a business",
}


def newest_sba_file():
    """The newest SBA file in bronze (the file name has the date, so sorting works)."""
    files = sorted(SBA_DIR.glob("FOIA_7a_*.csv"))
    if not files:
        raise FileNotFoundError("No SBA file in data/bronze/sba/. Run src/ingest.py first.")
    return files[-1]


def label_failed(loans):
    """
    THE TARGET for the risk model: did the loan FAIL within 7 years?
        failed = 1 if the loan was "charged off" (never paid back) within 84 months
        failed = 0 otherwise (paid in full, still paying, or failed AFTER 7 years)

    Why a fixed window and not just "ever charged off"? Fairness in time: a loan from 2010 had
    16 years to fail, a loan from 2019 only 7 years. With a fixed 7-year window, every loan gets
    the SAME amount of time. (See config.py for why 7 years.)
    """
    days_to_chargeoff = (pl.col("chargeoff_date") - pl.col("approval_date")).dt.total_days()
    return loans.with_columns(
        (
            (pl.col("loan_status") == "CHGOFF")
            & (days_to_chargeoff <= SBA_FAIL_WINDOW_MONTHS * 30.44)   # 30.44 days = 1 month
        ).cast(pl.Int8).alias("failed")
    )


def clean_sba(path=None):
    """SBA loans: bronze CSV -> silver parquet."""
    path = path or newest_sba_file()
    raw = pl.read_csv(path, columns=SBA_KEEP, infer_schema_length=0, encoding="utf8-lossy")
    version = path.stem.split("asof_")[-1]

    loans = raw.select(
        pl.col("ApprovalDate").str.to_date("%Y-%m-%d", strict=False).alias("approval_date"),
        pl.col("ApprovalFY").cast(pl.Int32).alias("approval_fy"),
        pl.col("GrossApproval").cast(pl.Float64).alias("loan_amount"),
        pl.col("TermInMonths").cast(pl.Float64).alias("term_months"),
        pl.col("NaicsCode").str.strip_chars().alias("naics6"),
        pl.col("NaicsDescription").str.strip_chars().alias("naics6_title"),
        # A franchise (like a Subway or a UPS Store) has a franchise code
        pl.col("FranchiseCode").is_not_null().cast(pl.Int8).alias("is_franchise"),
        # Where the business IS (project state). If empty, use the owner's state.
        pl.coalesce("ProjectState", "BorrState").alias("state"),
        pl.col("BusinessType").fill_null("UNKNOWN").str.to_lowercase().alias("business_type"),
        pl.col("BusinessAge").replace_strict(BUSINESS_AGE_GROUPS, default="unknown").alias("business_age"),
        pl.col("LoanStatus").str.replace_all(" ", "").alias("loan_status"),   # "P I F" -> "PIF"
        pl.col("ChargeOffDate").str.to_date("%Y-%m-%d", strict=False).alias("chargeoff_date"),
        (pl.col("RevolverStatus") == "Y").cast(pl.Int8).alias("is_line_of_credit"),
        pl.col("JobsSupported").cast(pl.Float64).alias("jobs"),
        (pl.col("CollateralInd") == "Y").cast(pl.Int8).alias("has_collateral"),
        pl.col("ProcessingMethod").alias("loan_program"),
    )

    start = loans.height
    loans = loans.filter(
        pl.col("approval_fy").is_between(*SBA_YEARS)
        # CANCLD = the loan was cancelled before the money was given. COMMIT = not started yet.
        # These loans never had a chance to succeed or fail, so they are not useful.
        & pl.col("loan_status").is_in(["PIF", "CHGOFF", "EXEMPT"])
        & pl.col("naics6").str.contains(r"^\d{6}$")
        & (pl.col("loan_amount") > 0)
        & pl.col("approval_date").is_not_null()
    )
    # SAFETY CHECK: every loan must have its FULL window before the date of the file.
    # If not, recent loans would look "safe" only because they had less time to fail.
    file_date = pl.Series([version]).str.to_date("%y%m%d")[0]
    last_approval = loans["approval_date"].max()
    months_seen = (file_date - last_approval).days / 30.44
    assert months_seen >= SBA_FAIL_WINDOW_MONTHS - 1, (
        f"The newest loans had only {months_seen:.0f} months to fail. Change SBA_YEARS in config.py.")

    # QUALITY FIX (found by quality.py): 10 loans are "charged off" but have NO charge-off date.
    # I cannot know if they failed inside the 7 years, so I remove them.
    loans = loans.filter(~((pl.col("loan_status") == "CHGOFF") & pl.col("chargeoff_date").is_null()))

    loans = label_failed(loans).with_columns(
        pl.col("naics6").str.slice(0, 4).alias("naics4"),
        pl.col("naics6").str.slice(0, 2).alias("naics2"),
        pl.lit(version).alias("sba_file_version"),
    )
    # A simple ID for each loan (row number). The SBA file has no loan number.
    loans = loans.with_row_index("loan_id", offset=1).with_columns(pl.col("loan_id").cast(pl.Int64))
    print(f"  SBA: kept {loans.height:,} of {start:,} loans (2010-2019, real outcome). "
          f"Failed within 7 years: {loans['failed'].mean():.1%}")
    return loans.drop("chargeoff_date")   # not needed after the label (and it would LEAK the answer)


# ---------------------------------------------------------------------------
# CBP: number of businesses per county, for each 4-digit industry
# ---------------------------------------------------------------------------
def clean_cbp_industries():
    """
    CBP writes industry codes with slashes: "7225//" = 4-digit industry 7225 (restaurants).
    One row = one county + one 4-digit industry + the number of businesses.
    (If a county has NO business in an industry, CBP has no row. I add those zeros later.)
    """
    with zipfile.ZipFile(CBP_FILE) as zip_file:
        name = [n for n in zip_file.namelist() if n.endswith(".txt")][0]
        data = zip_file.read(name)
    cbp = pl.read_csv(
        io.BytesIO(data), columns=["fipstate", "fipscty", "naics", "est", "emp"],
        schema_overrides={"fipstate": pl.Utf8, "fipscty": pl.Utf8, "naics": pl.Utf8},
        null_values=CENSUS_NULL_CODES,
    )
    return cbp.filter(
        pl.col("naics").str.contains(r"^\d{4}//$")
        & (pl.col("fipscty") != "999")   # 999 = "county not known" rows. Not a real county.
    ).select(
        (pl.col("fipstate") + pl.col("fipscty")).alias("county_fips"),
        pl.col("naics").str.slice(0, 4).alias("naics4"),
        pl.col("est").cast(pl.Int64).alias("establishments"),
        pl.col("emp").cast(pl.Int64).alias("employees"),
    )


# ---------------------------------------------------------------------------
# O*NET: skill importance for each job
# ---------------------------------------------------------------------------
def clean_onet():
    """
    O*NET gives 35 skills for about 900 jobs. "IM" = importance from 1 (not important) to 5.
    The job code "11-1011.00" -> I keep the 6-digit SOC code "111011" (to match PUMS).
    """
    onet = pl.read_csv(ONET_SKILLS_FILE, separator="\t", quote_char=None,
                       schema_overrides={"O*NET-SOC Code": pl.Utf8, "Data Value": pl.Float64})
    return (
        onet.filter(pl.col("Scale ID") == "IM")
        .with_columns(pl.col("O*NET-SOC Code").str.slice(0, 7).str.replace("-", "").alias("soc6"))
        .group_by("soc6", pl.col("Element Name").alias("skill"))
        .agg(pl.col("Data Value").mean().alias("importance"))   # a few jobs have 2+ versions
        .sort("soc6", "skill")
    )


# ---------------------------------------------------------------------------
# PUMS: real workers (anonymous)
# ---------------------------------------------------------------------------
def clean_pums():
    """
    Stack the 51 state files. Then make simple codes:
        "8121M"  -> naics_prefix "8121"   (the letters mean a group of codes; I keep the digits)
        "15124X" -> soc_prefix  "15124"
    COW (class of worker): 6 and 7 = SELF-EMPLOYED (people who own their business).
    """
    tables = []
    for path in sorted(PUMS_DIR.glob("pums_*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        tables.append(pl.DataFrame(rows[1:], schema=rows[0], orient="row"))
    pums = pl.concat(tables)
    return pums.select(
        pl.col("state").alias("state_fips"),
        pl.col("PWGTP").cast(pl.Int32).alias("weight"),
        pl.col("NAICSP").str.extract(r"^(\d+)").alias("naics_prefix"),
        pl.col("SOCP").str.extract(r"^(\d+)").alias("soc_prefix"),
        pl.col("COW").is_in(["6", "7"]).alias("self_employed"),
    ).drop_nulls(["naics_prefix", "soc_prefix"]).filter(
        # QUALITY FIX (found by quality.py): some codes have only 1 digit, like "4MS" (= "some kind
        # of retail"). That is too vague to match a business idea, so I drop those workers (0.6%).
        (pl.col("naics_prefix").str.len_chars() >= 2) & (pl.col("soc_prefix").str.len_chars() >= 2)
    )


# ---------------------------------------------------------------------------
# NAICS names
# ---------------------------------------------------------------------------
def clean_naics_titles():
    """One row = one industry code (2 to 6 digits) and its official name."""
    raw = pl.read_excel(NAICS_TITLES_FILE, engine="openpyxl")
    code, title = raw.columns[1], raw.columns[2]
    return raw.select(
        pl.col(code).cast(pl.Utf8).str.strip_chars().alias("naics"),
        # Some names end with a "T" (a footnote mark in the Census file). I remove it.
        pl.col(title).cast(pl.Utf8).str.strip_chars().str.replace(r"T$", "").str.strip_chars().alias("title"),
    ).filter(pl.col("naics").str.contains(r"^\d{2,6}$")).unique("naics").sort("naics")


def main():
    print("STEP 3b: Cleaning the new sources (bronze -> silver)")
    for name, function, target in [
        ("SBA", clean_sba, SBA_CLEAN),
        ("CBP industries", clean_cbp_industries, CBP_INDUSTRY_CLEAN),
        ("O*NET", clean_onet, ONET_CLEAN),
        ("PUMS", clean_pums, PUMS_CLEAN),
        ("NAICS names", clean_naics_titles, NAICS_TITLES_CLEAN),
    ]:
        table = function()
        table.write_parquet(target)
        print(f"  {name}: {table.height:,} rows saved to {target.name}")
    print("Done.")


if __name__ == "__main__":
    main()
