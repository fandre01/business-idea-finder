"""
build_catalog.py - STEP 9a: make the list of BUSINESS IDEAS (gold/industry_catalog.parquet).

One idea = one 4-digit NAICS industry, like:
    7225 Restaurants      8121 Personal care (hair, nails)      6244 Child care
    8111 Car repair       2382 Building equipment contractors (plumbers, electricians)

An industry becomes an idea only if:
    - the SBA backed at least 300 loans for it in 2010-2019 (so I have real small-business data)
    - it is not a sector for big companies or the government (utilities, holding companies ...)

For each idea I also save simple FACTS from the real SBA loans:
    how many loans, % that failed within 7 years, typical loan size, typical jobs,
    % franchises, % startups.

How to run:
    python src/build_catalog.py
"""
import polars as pl

from config import (
    CBP_INDUSTRY_CLEAN, EXCLUDED_IDEA_SECTORS, INDUSTRY_CATALOG, MIN_LOANS_PER_IDEA,
    NAICS_TITLES_CLEAN, SBA_CLEAN, SECTOR_NAMES, sector_of,
)


def build_catalog():
    loans = pl.read_parquet(SBA_CLEAN)
    titles = pl.read_parquet(NAICS_TITLES_CLEAN)

    facts = loans.group_by("naics4").agg(
        # pl.len() gives an unsigned 32-bit number. The quality check (data contract) wants a
        # normal 64-bit integer, so I cast it. (The gold check caught this on 2026-12-02.)
        pl.len().cast(pl.Int64).alias("loans"),
        pl.col("failed").mean().alias("failure_rate"),
        pl.col("loan_amount").median().alias("median_loan"),
        # What does a NEW business borrow? (startups and businesses under 2 years old)
        pl.col("loan_amount").filter(pl.col("business_age").is_in(["startup", "new (under 2 years)"]))
        .median().alias("median_startup_loan"),
        pl.col("jobs").median().alias("median_jobs"),
        pl.col("term_months").median().alias("median_term_months"),
        pl.col("is_franchise").mean().alias("franchise_share"),
        (pl.col("business_age") == "startup").mean().alias("startup_share"),
        # The most common 6-digit name (a backup, when the 4-digit code has no 2022 name)
        pl.col("naics6_title").mode().first().alias("common_6digit_title"),
    )

    catalog = (
        facts.filter(pl.col("loans") >= MIN_LOANS_PER_IDEA)
        .with_columns(pl.col("naics4").str.slice(0, 2).alias("naics2"))
        .filter(~pl.col("naics2").is_in(EXCLUDED_IDEA_SECTORS))
        .join(titles.rename({"naics": "naics4"}), on="naics4", how="left")
    )

    # NAICS codes change a little every 5 years. A few old SBA codes (like 4541 "Electronic
    # shopping") do not exist in the 2022 list. For them I use the most common 6-digit name.
    catalog = catalog.with_columns(
        pl.col("title").is_null().alias("old_naics_code"),
        pl.coalesce("title", "common_6digit_title").alias("title"),
        pl.col("naics2").map_elements(sector_of, return_dtype=pl.Utf8).alias("sector"),
    ).with_columns(
        pl.col("sector").replace_strict(SECTOR_NAMES, default="Other").alias("sector_name"),
        # Is this code in the 2023 County Business Patterns? (needed for the market-gap model)
        pl.col("naics4").is_in(pl.read_parquet(CBP_INDUSTRY_CLEAN)["naics4"].unique().implode())
        .alias("in_cbp"),
        # If the startup median is missing (very few startups), use the median of all loans
        pl.coalesce("median_startup_loan", "median_loan").alias("median_startup_loan"),
    )
    return catalog.drop("common_6digit_title").sort("naics4")


def main():
    print("STEP 9a: Building the catalog of business ideas")
    catalog = build_catalog()
    catalog.write_parquet(INDUSTRY_CATALOG)
    print(f"  {catalog.height} ideas saved to {INDUSTRY_CATALOG.name}")
    print(f"  {catalog.filter(pl.col('in_cbp')).height} of them also have county data (CBP)")
    print(f"  {catalog.filter(pl.col('old_naics_code')).height} use an older NAICS code (name from SBA)")
    print("  Lowest and highest failure rates:")
    ordered = catalog.sort("failure_rate")
    for row in [*ordered.head(3).iter_rows(named=True), *ordered.tail(3).iter_rows(named=True)]:
        print(f"     {row['naics4']} {row['title'][:45]:<45} {row['failure_rate']:.1%} of {row['loans']:,} loans")
    print("Done.")


if __name__ == "__main__":
    main()
