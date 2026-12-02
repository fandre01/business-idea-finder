"""
clean_data.py - STEP 3: clean each table, one by one.

Input : the raw tables from load_data.py
Output: 3 clean files in data/silver/ (saved as parquet, a fast file format)
            bds_clean.parquet
            cbp_clean.parquet
            acs_clean.parquet

What "clean" means here:
    - Same name for the same thing in every table (county_fips, sector)
    - Numbers are real numbers (not text)
    - Bad codes (like -666666666) become null (empty)
    - Only the rows and columns I need

How to run:
    python src/clean_data.py
"""
import polars as pl

from config import (
    ACS_CLEAN,
    ACS_VARIABLES,
    BDS_CLEAN,
    CBP_CLEAN,
    CBP_TO_BDS_SECTOR,
    QCEW_CLEAN,
    QCEW_END,
    QCEW_START,
    SECTOR_NAMES,
)
from load_data import load_acs, load_bds, load_cbp, load_qcew


# ---------------------------------------------------------------------------
# BDS: business openings, closings and jobs
# ---------------------------------------------------------------------------
def clean_bds(bds):
    """BDS: one row = one county + one industry + one year."""
    bds = bds.with_columns(
        # County code = state code (2 characters) + county code (3 characters)
        (pl.col("st") + pl.col("cty")).alias("county_fips"),
        # A readable industry name, like "Retail"
        pl.col("sector").replace_strict(SECTOR_NAMES, default=None).alias("sector_name"),
    )

    # QUALITY FIX (found by quality.py on 2026-12-02): by the Census formula, a rate can never be
    # above 200% or below -200%. 6 rows break this (tiny counties with 0-7 jobs, mostly 1978-1985).
    # It is probably privacy "noise". I make those impossible values empty (null).
    rate_columns = ["estabs_entry_rate", "estabs_exit_rate", "job_creation_rate",
                    "job_destruction_rate", "net_job_creation_rate"]
    bds = bds.with_columns(
        [pl.when(pl.col(c).abs() <= 200).then(pl.col(c)).otherwise(None).alias(c) for c in rate_columns]
    )

    # Keep only the columns I need
    return bds.select(
        "county_fips", "sector", "sector_name", "year",
        "firms", "estabs", "emp",                      # SIZE
        "estabs_entry", "estabs_exit",                 # how many opened / closed
        "estabs_entry_rate", "estabs_exit_rate",       # the same, in percent
        "job_creation_rate", "job_destruction_rate", "net_job_creation_rate",
    )


# ---------------------------------------------------------------------------
# CBP: businesses, employees and pay
# ---------------------------------------------------------------------------
def clean_cbp(cbp):
    """CBP: one row = one county + one industry code. I keep only 2-digit sector rows."""
    cbp = cbp.with_columns(
        (pl.col("fipstate") + pl.col("fipscty")).alias("county_fips"),
    )

    # CBP has a "total of all industries" row for each county. Its code is "------".
    # I use it to know how big each county is.
    county_totals = cbp.filter(pl.col("naics") == "------").select(
        "county_fips",
        pl.col("est").alias("county_total_est"),
        pl.col("emp").alias("county_total_emp"),
    )

    # Sector rows look like "11----" (2 numbers, then 4 dashes).
    sectors = cbp.filter(
        pl.col("naics").str.ends_with("----") & (pl.col("naics") != "------")
    ).with_columns(
        # Change CBP code (31) to the BDS code (31-33). Sector 99 becomes null.
        pl.col("naics").str.slice(0, 2).replace_strict(CBP_TO_BDS_SECTOR, default=None).alias("sector")
    ).drop_nulls("sector")

    sectors = sectors.select(
        "county_fips", "sector",
        pl.col("est").alias("cbp_est"),                  # number of businesses
        pl.col("emp").alias("cbp_emp"),                  # number of employees
        pl.col("ap").alias("cbp_annual_pay_thousands"),  # total yearly pay, in $ thousands
    ).with_columns(
        # Average yearly pay for one employee, in dollars.
        # (pay is in $ thousands, so multiply by 1000). Only when there are employees.
        pl.when(pl.col("cbp_emp") > 0)
        .then(pl.col("cbp_annual_pay_thousands") * 1000 / pl.col("cbp_emp"))
        .otherwise(None)
        .alias("avg_pay_per_employee")
    )

    # Add the county totals to every sector row, and a "share" column:
    # what part of the county's jobs is in this industry?
    return sectors.join(county_totals, on="county_fips", how="left").with_columns(
        pl.when(pl.col("county_total_emp") > 0)
        .then(pl.col("cbp_emp") / pl.col("county_total_emp"))
        .otherwise(None)
        .alias("sector_share_of_jobs")
    )


# ---------------------------------------------------------------------------
# ACS: income, population, age, race, foreign-born
# ---------------------------------------------------------------------------
def clean_acs(acs):
    """ACS: one row = one county."""
    # Give the Census codes (B01003_001E ...) easy names (total_population ...)
    acs = acs.rename(ACS_VARIABLES)
    number_columns = list(ACS_VARIABLES.values())

    acs = acs.with_columns(
        (pl.col("state") + pl.col("county")).alias("county_fips"),
        pl.col("state").alias("state_fips"),
        pl.col("NAME").alias("county_name"),
        # "Autauga County, Alabama" -> take the part after ", " -> "Alabama"
        pl.col("NAME").str.split(", ").list.last().alias("state_name"),
        # Text -> decimal numbers
        *[pl.col(c).cast(pl.Float64) for c in number_columns],
    )

    # The Census uses big negative numbers (like -666666666) to mean "no data".
    # No real value here can be negative, so negative -> null.
    acs = acs.with_columns(
        [pl.when(pl.col(c) < 0).then(None).otherwise(pl.col(c)).alias(c) for c in number_columns]
    )

    return acs.select("county_fips", "state_fips", "state_name", "county_name", *number_columns)


# ---------------------------------------------------------------------------
# QCEW: newest jobs, businesses and wages -> "recent momentum"
# ---------------------------------------------------------------------------
def clean_qcew(qcew):
    """
    QCEW comes with many levels (county, state, all owners...). I keep ONE level:
        agglvl_code "74" = county, one industry (NAICS sector)
        own_code    "5"  = private businesses
    Then I compare the end quarter with the start quarter, for each county + industry.
    Result: one row = one county + one industry, with the % change in jobs, businesses, wages.
    """
    start_year, end_year = QCEW_START[0], QCEW_END[0]

    rows = qcew.filter(
        (pl.col("agglvl_code") == "74")
        & (pl.col("own_code") == "5")
        # disclosure_code is empty when the numbers are real. If it has a letter, the
        # numbers were hidden (they show as 0), so I skip those rows.
        & (pl.col("disclosure_code").is_null() | (pl.col("disclosure_code") == ""))
    ).select(
        pl.col("area_fips").alias("county_fips"),
        pl.col("industry_code").alias("sector"),
        "year",
        pl.col("qtrly_estabs").alias("estabs"),
        pl.col("month3_emplvl").alias("jobs"),            # jobs in the last month of the quarter
        pl.col("avg_wkly_wage").alias("weekly_wage"),
    )

    def one_period(year, suffix):
        """Take one year and add a suffix to the names, so the two years can sit side by side."""
        return rows.filter(pl.col("year") == year).drop("year").rename(
            {"estabs": f"estabs_{suffix}", "jobs": f"jobs_{suffix}", "weekly_wage": f"wage_{suffix}"}
        )

    both = one_period(start_year, "start").join(
        one_period(end_year, "end"), on=["county_fips", "sector"], how="inner"
    )

    def pct_change(new, old, minimum_old):
        """% change from old to new. Null when the old number is too small (tiny numbers jump a lot)."""
        return (
            pl.when(pl.col(old) >= minimum_old)
            .then((pl.col(new) / pl.col(old) - 1) * 100)
            .otherwise(None)
        )

    return both.with_columns(
        pct_change("jobs_end", "jobs_start", 20).alias("recent_job_growth_pct"),
        pct_change("estabs_end", "estabs_start", 5).alias("recent_business_growth_pct"),
        pct_change("wage_end", "wage_start", 1).alias("recent_wage_growth_pct"),
    ).select(
        "county_fips", "sector",
        "recent_job_growth_pct", "recent_business_growth_pct", "recent_wage_growth_pct",
    )


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def main():
    print("STEP 3: Cleaning the data")

    bds = clean_bds(load_bds())
    bds.write_parquet(BDS_CLEAN)
    print(f"  BDS: {bds.height:,} rows saved to {BDS_CLEAN.name}")

    cbp = clean_cbp(load_cbp())
    cbp.write_parquet(CBP_CLEAN)
    print(f"  CBP: {cbp.height:,} rows saved to {CBP_CLEAN.name}")

    acs = clean_acs(load_acs())
    acs.write_parquet(ACS_CLEAN)
    print(f"  ACS: {acs.height:,} rows saved to {ACS_CLEAN.name}")

    qcew = clean_qcew(load_qcew())
    qcew.write_parquet(QCEW_CLEAN)
    print(f"  QCEW: {qcew.height:,} rows saved to {QCEW_CLEAN.name}")

    print("Done.")


if __name__ == "__main__":
    main()
