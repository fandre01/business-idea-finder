"""
gap_model.py - STEP 9c: the MARKET GAP model (count regression).

THE QUESTION
    "How many businesses of type Y SHOULD this county have, for its people and economy?"
    Then:  gap = expected - actual.
        Big positive gap = FEWER businesses than similar counties have -> maybe an OPPORTUNITY
        Negative gap     = MORE businesses than expected               -> maybe crowded

THE DATA: every county x every business idea (about 3,100 x 160 = 500,000 rows)
    actual   = number of businesses in 2023 (Census CBP). No CBP row = 0 businesses.
    features = the county's people and economy (population, income, age, rent, education,
               poverty, unemployment, and how many OTHER businesses it has) + the idea itself.

THE MODEL: XGBoost with a POISSON objective
    A count (0, 1, 2, 57 ...) is not a normal number: it can not be negative, and big counties
    have much bigger counts. Poisson regression is made for counts. It predicts the
    log of the count, so "twice the people" can mean "about twice the businesses".

WHY "OUT-OF-FOLD" (very important here)
    If the model saw a county while learning, it would just REMEMBER its real count, and every
    gap would be about 0. So each county's expected count comes from a model that NEVER saw
    that county's STATE (5 folds, split by state).

THE BASELINE (the score to beat)
    "Per person" rule: expected = (national businesses per person for this idea) x population.
    This is what a simple spreadsheet would do.

STATISTICS: how surprising is the gap?
    p_fewer = the chance of seeing this FEW businesses (or fewer) if the county were normal
    (Poisson probability). A small p_fewer (like 0.01) = a real shortage, not luck.

How to run:
    python src/gap_model.py
"""
import joblib
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import poisson
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from config import (
    ACS_CLEAN, CBP_CLEAN, CBP_INDUSTRY_CLEAN, GAP_MODEL, INDUSTRY_CATALOG, MARKET_GAP, RANDOM_SEED,
)
from train_risk_model import save_metrics

COUNTY_FEATURES = [
    "log_population", "log_median_income", "median_age", "log_median_rent", "log_median_home_value",
    "pct_bachelors_plus", "pct_below_poverty", "unemployment_rate", "log_other_businesses",
]
FEATURES = ["naics4"] + COUNTY_FEATURES


def county_table():
    """One row per county, with its features (from ACS and the CBP county totals)."""
    acs = pl.read_parquet(ACS_CLEAN)
    totals = pl.read_parquet(CBP_CLEAN).select("county_fips", "county_total_est").unique("county_fips")
    return acs.join(totals, on="county_fips", how="left").with_columns(
        pl.col("total_population").log().alias("log_population"),
        pl.col("median_income").log().alias("log_median_income"),
        pl.col("median_rent").log().alias("log_median_rent"),
        pl.col("median_home_value").log().alias("log_median_home_value"),
        ((pl.col("bachelors") + pl.col("masters") + pl.col("professional_degree") + pl.col("doctorate"))
         / pl.col("education_total") * 100).alias("pct_bachelors_plus"),
        (pl.col("below_poverty") / pl.col("poverty_total") * 100).alias("pct_below_poverty"),
        (pl.col("unemployed") / pl.col("labor_force") * 100).alias("unemployment_rate"),
        pl.col("county_total_est").fill_null(0),
    ).filter(
        (pl.col("total_population") > 0)
        & ~pl.col("state_fips").is_in(["72"])   # Puerto Rico: CBP and ACS differ a lot there
    ).drop_nulls(["log_median_income", "median_age", "pct_bachelors_plus"])


def build_grid():
    """Every county x every idea, with the REAL number of businesses (0 if CBP has no row)."""
    counties = county_table()
    ideas = pl.read_parquet(INDUSTRY_CATALOG).filter(pl.col("in_cbp")).select("naics4")
    counts = pl.read_parquet(CBP_INDUSTRY_CLEAN).select("county_fips", "naics4", "establishments")

    grid = counties.join(ideas, how="cross").join(counts, on=["county_fips", "naics4"], how="left")
    return grid.with_columns(
        pl.col("establishments").fill_null(0).alias("actual"),
    ).with_columns(
        # OTHER businesses = all businesses in the county MINUS this idea's businesses.
        # (If I used the total, the answer would be hidden inside a feature = leakage.)
        (pl.col("county_total_est") - pl.col("actual")).clip(lower_bound=0).log1p()
        .alias("log_other_businesses"),
    )


def to_model_input(grid_pd):
    """XGBoost can learn categories itself if the column has the pandas 'category' type."""
    X = grid_pd[FEATURES].copy()
    X["naics4"] = X["naics4"].astype("category")
    return X


def make_model():
    return XGBRegressor(
        objective="count:poisson",
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.9,
        enable_categorical=True,
        tree_method="hist",
        max_cat_to_onehot=1,     # use XGBoost's smart category splits (not one-hot)
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )


def per_person_baseline(train, test):
    """The simple spreadsheet rule: businesses per person (from TRAIN states) x population."""
    rate = train.groupby("naics4", observed=True).apply(
        lambda g: g["actual"].sum() / g["total_population"].sum(), include_groups=False)
    return test["naics4"].map(rate).astype(float).fillna(0).to_numpy() * test["total_population"].to_numpy()


def main():
    print("STEP 9c: Training the MARKET GAP model (expected vs real businesses)")
    grid = build_grid()
    pdf = grid.to_pandas()
    pdf["naics4"] = pdf["naics4"].astype("category")
    X, y, groups = to_model_input(pdf), pdf["actual"].to_numpy(), pdf["state_fips"].to_numpy()
    print(f"  {len(pdf):,} rows = {pdf['county_fips'].nunique():,} counties x {pdf['naics4'].nunique()} ideas")
    print(f"  {np.mean(y == 0):.1%} of the rows are 0 businesses (real zeros)")

    expected = np.zeros(len(pdf))
    baseline = np.zeros(len(pdf))
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), 1):
        model = make_model().fit(X.iloc[train_idx], y[train_idx])
        expected[test_idx] = model.predict(X.iloc[test_idx])
        baseline[test_idx] = per_person_baseline(pdf.iloc[train_idx], pdf.iloc[test_idx])
        print(f"    fold {fold}/5 done")

    # Compare with the baseline. Poisson deviance: smaller is better.
    # (A tiny number is added so log(0) never happens.)
    eps = 1e-6
    dev_model = mean_poisson_deviance(y, expected + eps)
    dev_base = mean_poisson_deviance(y, baseline + eps)
    dev_null = mean_poisson_deviance(y, np.full(len(y), y.mean()))
    explained = 1 - dev_model / dev_null          # like R2, but for counts
    explained_base = 1 - dev_base / dev_null
    log_corr = np.corrcoef(np.log1p(y), np.log1p(expected))[0, 1]
    print(f"  Poisson deviance: model {dev_model:.3f} | per-person baseline {dev_base:.3f} | "
          f"average guess {dev_null:.3f}")
    print(f"  Deviance explained: model {explained:.1%} vs baseline {explained_base:.1%}")
    print(f"  Correlation (log scale) between real and expected: {log_corr:.3f}")

    result = grid.select("county_fips", "state_fips", "county_name", "state_name", "naics4",
                         "total_population", "actual").with_columns(
        pl.Series("expected", expected).round(2),
        pl.Series("baseline_expected", baseline).round(2),
    ).with_columns(
        (pl.col("expected") - pl.col("actual")).round(2).alias("gap"),
        # +1 on top and bottom: so 0 businesses vs 0.3 expected is not a giant ratio
        ((pl.col("actual") + 1) / (pl.col("expected") + 1)).round(3).alias("actual_vs_expected"),
        pl.Series("p_fewer", poisson.cdf(y, np.maximum(expected, eps))).round(4),
        # Businesses per 10,000 people (easy to read)
        (pl.col("actual") / pl.col("total_population") * 10_000).round(2).alias("per_10k_people"),
    )
    result.write_parquet(MARKET_GAP)
    print(f"  Saved {MARKET_GAP.name}: {result.height:,} rows")

    shortages = result.filter((pl.col("p_fewer") < 0.05) & (pl.col("gap") >= 2)).height
    print(f"  {shortages:,} county x idea pairs have a clear shortage (p_fewer < 0.05 and 2+ missing)")

    # Save a final model trained on ALL rows (for later use; the app reads the table above)
    joblib.dump(make_model().fit(X, y), GAP_MODEL)
    save_metrics("gap_model", {
        "question": "expected number of businesses per county and idea",
        "rows": len(pdf), "counties": int(pdf["county_fips"].nunique()), "ideas": int(pdf["naics4"].nunique()),
        "validation": "5 folds split by state (out-of-fold)",
        "poisson_deviance": {"xgboost": round(dev_model, 4), "per_person_baseline": round(dev_base, 4),
                             "average_guess": round(dev_null, 4)},
        "deviance_explained": {"xgboost": round(explained, 4), "per_person_baseline": round(explained_base, 4)},
        "log_scale_correlation": round(float(log_corr), 4),
    })
    print("Done.")


if __name__ == "__main__":
    main()
