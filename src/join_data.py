"""
join_data.py - STEP 4: put the 3 clean tables together into ONE master table.

Input : bds_clean.parquet, cbp_clean.parquet, acs_clean.parquet  (data/silver/)
Output: master.parquet                                           (data/gold/)

The final table has ONE ROW = one county + one industry.

How the tables are joined:
    BDS  --(county_fips + sector)-->  CBP
    BDS  --(county_fips)---------->  ACS

Before joining, BDS has one row per YEAR. One year is noisy, so I take the
AVERAGE of the years in TARGET_YEARS (2019-2023). This gives one row per
county + industry.

How to run:
    python src/join_data.py
"""
import polars as pl

from config import ACS_CLEAN, BDS_CLEAN, CBP_CLEAN, MASTER_FILE, QCEW_CLEAN, TARGET_YEARS


def average_bds_over_years(bds):
    """Change BDS from 'one row per year' to 'one row per county + industry'."""
    recent = bds.filter(pl.col("year").is_in(TARGET_YEARS))

    return recent.group_by("county_fips", "sector", "sector_name").agg(
        # SIZE: average number of firms, businesses and jobs
        pl.col("firms").mean().alias("avg_firms"),
        pl.col("estabs").mean().alias("avg_estabs"),
        pl.col("emp").mean().alias("avg_emp"),
        # SUCCESS measures: average rates. Polars skips empty (null) values when it averages.
        pl.col("estabs_entry_rate").mean().alias("avg_entry_rate"),
        pl.col("estabs_exit_rate").mean().alias("avg_exit_rate"),
        pl.col("job_creation_rate").mean().alias("avg_job_creation_rate"),
        pl.col("job_destruction_rate").mean().alias("avg_job_destruction_rate"),
        pl.col("net_job_creation_rate").mean().alias("avg_net_job_creation_rate"),
        # How many of the 5 years had a real closing rate? (not hidden)
        # I use this later to remove rows with too little data.
        pl.col("estabs_exit_rate").count().alias("years_with_exit_rate"),
        pl.col("net_job_creation_rate").count().alias("years_with_net_jobs"),
    )


def main():
    print("STEP 4: Joining the tables")

    bds = pl.read_parquet(BDS_CLEAN)
    cbp = pl.read_parquet(CBP_CLEAN)
    acs = pl.read_parquet(ACS_CLEAN)
    qcew = pl.read_parquet(QCEW_CLEAN)

    bds_avg = average_bds_over_years(bds)
    print(f"  BDS after averaging: {bds_avg.height:,} rows (county x industry)")

    # LEFT join: keep every BDS row, even if CBP has no match.
    # I use left joins so I never lose rows without knowing it.
    master = bds_avg.join(cbp, on=["county_fips", "sector"], how="left")
    print(f"  After joining CBP:   {master.height:,} rows")

    # ACS is county-level only, so I join on county_fips.
    master = master.join(acs, on="county_fips", how="left")
    print(f"  After joining ACS:   {master.height:,} rows")

    # QCEW = newest data (to 2025). It gives "recent momentum": did jobs, businesses and
    # wages grow from the end of 2023 to the end of 2025?
    # These columns are for the APP to show. They are NOT used by the model (see features.py).
    master = master.join(qcew, on=["county_fips", "sector"], how="left")
    print(f"  After joining QCEW:  {master.height:,} rows")

    # CHECK 1: joins must NOT add rows. If they do, a key has duplicates.
    assert master.height == bds_avg.height, "A join added rows! Check for duplicate keys."

    # CHECK 2: every county + industry must appear only once
    assert master.select("county_fips", "sector").is_duplicated().sum() == 0, "Duplicate rows found!"

    # How many rows found a match? (this shows if the join worked well)
    with_acs = master.filter(pl.col("county_name").is_not_null()).height
    with_cbp = master.filter(pl.col("cbp_est").is_not_null()).height
    print(f"  Rows with ACS data:  {with_acs:,} ({with_acs / master.height:.1%})")
    print(f"  Rows with CBP data:  {with_cbp:,} ({with_cbp / master.height:.1%})")

    master.write_parquet(MASTER_FILE)
    print(f"  Saved {MASTER_FILE.name}")
    print("Done.")


if __name__ == "__main__":
    main()
