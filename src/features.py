"""
features.py - STEP 5: make the TARGET (what I predict) and the FEATURES (what I use to predict).

Input : master.parquet       (data/gold/)
Output: model_table.parquet  (data/gold/)  <- ready for machine learning

Words to remember:
    TARGET   = the answer I want the model to predict. Here: success_score.
    FEATURES = the clues the model uses. Here: income, age, race %, pay, size, industry.

THE SUCCESS SCORE (my target)
    A good place for a business has:
        - a LOW closing rate        (businesses stay open)
        - a HIGH net job growth     (jobs are growing)
    I turn both into z-scores and average them.
    (z-score = how many "steps" a number is above or below the average.)

    IMPORTANT: I calculate z-scores INSIDE each industry.
    Why? Agriculture always closes more than Utilities. That is the industry, not the county.
    Inside one industry, I can fairly ask: "Is THIS county better than other counties?"

    success_score = ( z(net job growth) - z(closing rate) ) / 2
        above 0  = better than the average county for this industry
        below 0  = worse than the average county for this industry

AVOIDING DATA LEAKAGE (a very important idea)
    Leakage = using the answer to predict the answer. The model looks great but is useless.
    The score uses closing rate and job growth, so I do NOT use ANY of the BDS
    rates (entry, exit, job creation, job destruction) as features.

How to run:
    python src/features.py
"""
import polars as pl

from config import MASTER_FILE, MIN_ESTABS, MIN_YEARS_WITH_DATA, MODEL_TABLE

# The columns the model is allowed to use as clues.
FEATURE_COLUMNS = [
    # --- the industry (text; ML code changes it to numbers later) ---
    "sector",
    # --- size of the industry in this county ---
    "avg_estabs", "avg_emp", "avg_firms",
    "sector_share_of_jobs",        # how much of the county's jobs are in this industry
    "avg_pay_per_employee",        # average yearly pay in this industry
    # --- size of the county ---
    "county_total_est", "county_total_emp",
    "log_population",
    # --- people in the county ---
    "log_median_income", "median_age",
    # (Race, ethnicity and foreign-born % were REMOVED on purpose. Using them could be unfair
    #  and a legal risk if lenders use this app. Removing them did not hurt the model.)
    # --- cost of living, education, jobs, poverty ---
    "log_median_rent", "log_median_home_value",
    "pct_bachelors_plus",          # adults with a bachelor's degree or more
    "pct_below_poverty",
    "unemployment_rate",
    # --- competition ---
    "businesses_per_1000_people",          # all businesses in the county
    "sector_businesses_per_1000_people",   # businesses in THIS industry
]


def percent(part, total):
    """part / total * 100, but only when total is above 0 (avoids dividing by zero)."""
    return pl.when(pl.col(total) > 0).then(pl.col(part) / pl.col(total) * 100).otherwise(None)


def filter_reliable_rows(master):
    """Keep only rows where the closing rate and job growth can be trusted."""
    start = master.height
    reliable = master.filter(
        # Big enough: small counties have jumpy rates
        (pl.col("avg_estabs") >= MIN_ESTABS)
        # Enough years with a real number (not hidden by the Census)
        & (pl.col("years_with_exit_rate") >= MIN_YEARS_WITH_DATA)
        & (pl.col("years_with_net_jobs") >= MIN_YEARS_WITH_DATA)
        # Must have the two numbers that make the target
        & pl.col("avg_exit_rate").is_not_null()
        & pl.col("avg_net_job_creation_rate").is_not_null()
    )
    print(f"  Kept {reliable.height:,} of {start:,} rows after the reliability filter")
    return reliable


def add_target(table):
    """Make success_score. The z-scores are calculated inside each sector (.over('sector'))."""
    def zscore(column):
        return (pl.col(column) - pl.col(column).mean().over("sector")) / pl.col(column).std().over("sector")

    return table.with_columns(
        ((zscore("avg_net_job_creation_rate") - zscore("avg_exit_rate")) / 2).alias("success_score")
    )


def add_features(table):
    """Make the new columns (features)."""
    return table.with_columns(
        # Log of big numbers: population goes from 100 to 10,000,000, so the log makes
        # the scale fair. (Models learn better from it.)
        pl.col("total_population").log().alias("log_population"),
        pl.col("median_income").log().alias("log_median_income"),
        pl.col("median_rent").log().alias("log_median_rent"),
        pl.col("median_home_value").log().alias("log_median_home_value"),
        # Education: bachelor's + master's + professional + doctorate, as percent of adults 25+
        (
            (pl.col("bachelors") + pl.col("masters") + pl.col("professional_degree") + pl.col("doctorate"))
            / pl.col("education_total") * 100
        ).alias("pct_bachelors_plus"),
        percent("below_poverty", "poverty_total").alias("pct_below_poverty"),
        percent("unemployed", "labor_force").alias("unemployment_rate"),
        # Competition: how many businesses for each 1,000 people
        (pl.col("county_total_est") / pl.col("total_population") * 1000).alias("businesses_per_1000_people"),
        (pl.col("avg_estabs") / pl.col("total_population") * 1000).alias("sector_businesses_per_1000_people"),
    )


def main():
    print("STEP 5: Making the target and the features")
    master = pl.read_parquet(MASTER_FILE)

    table = filter_reliable_rows(master)
    table = add_target(table)
    table = add_features(table)

    # Drop rows that miss any feature (for example: a county with no income data).
    before = table.height
    table = table.drop_nulls(FEATURE_COLUMNS)
    print(f"  Dropped {before - table.height:,} rows with a missing feature. Left: {table.height:,}")

    # Keep the labels (county name, state, industry name) so the app can show them later.
    keep = [
        "county_fips", "county_name", "state_name", "sector", "sector_name",
        "avg_exit_rate", "avg_net_job_creation_rate",
        "median_income", "total_population",   # normal numbers, for the app to show (not features)
        # Newest data (2023 -> 2025). For the app only. NOT features: these years come AFTER
        # the years in the target, so using them to predict the target would be unfair.
        "recent_job_growth_pct", "recent_business_growth_pct", "recent_wage_growth_pct",
        "success_score",
        *[c for c in FEATURE_COLUMNS if c != "sector"],
    ]
    table = table.select(keep)
    table.write_parquet(MODEL_TABLE)

    # Summary to read in the terminal
    print(f"  Saved {MODEL_TABLE.name}: {table.height:,} rows, {table['county_fips'].n_unique():,} counties")
    print("  success_score: mean {:.3f}, std {:.3f}, min {:.2f}, max {:.2f}".format(
        table["success_score"].mean(), table["success_score"].std(),
        table["success_score"].min(), table["success_score"].max()))
    print("  Rows per industry:")
    counts = table.group_by("sector_name").len().sort("len", descending=True)
    for row in counts.iter_rows():
        print(f"     {row[0]:<22} {row[1]:>6,}")
    print("Done.")


if __name__ == "__main__":
    main()
