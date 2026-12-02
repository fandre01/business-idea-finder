"""
explain_model.py - STEP 7: explain WHY the model gives each score.

People trust a score more when they can see the reasons.
I use SHAP for this. SHAP gives each feature a number for each row:
    positive number = this feature PUSHED THE SCORE UP for this county
    negative number = this feature PUSHED THE SCORE DOWN for this county

Example for one county:  "Helps: Education level, Rent.  Hurts: Poverty rate."

This file has helper functions. predict.py uses them.
(Run it alone to see the most important features overall.)

How to run:
    python src/explain_model.py
"""
import joblib
import numpy as np
import polars as pl
import xgboost

# NOTE (2026-12-02): I do not import the "shap" library at the top any more. On my laptop,
# Windows Smart App Control blocks its compiled file (_cext). For XGBoost, the library is not
# even needed: XGBoost computes the exact same TreeSHAP values itself (pred_contribs=True).

from config import MODEL_TABLE, MODELS_DIR, SECTOR_NAMES
from features import FEATURE_COLUMNS

# Easy names for the app. (The code names are not nice to read.)
FRIENDLY_NAMES = {
    "avg_estabs": "Number of businesses in this industry",
    "avg_emp": "Number of jobs in this industry",
    "avg_firms": "Number of firms in this industry",
    "sector_share_of_jobs": "Share of county jobs in this industry",
    "avg_pay_per_employee": "Average pay in this industry",
    "county_total_est": "Total businesses in the county",
    "county_total_emp": "Total jobs in the county",
    "log_population": "Population",
    "log_median_income": "Median income",
    "median_age": "Median age",
    "log_median_rent": "Rent cost",
    "log_median_home_value": "Home value",
    "pct_bachelors_plus": "Education level",
    "pct_below_poverty": "Poverty rate",
    "unemployment_rate": "Unemployment rate",
    "businesses_per_1000_people": "Businesses per 1,000 people (competition)",
    "sector_businesses_per_1000_people": "Industry businesses per 1,000 people (competition)",
}


def clean_feature_name(raw_name):
    """
    The pipeline gives names like 'numbers__median_age' or 'sector__sector_72'.
    Turn them into easy names like 'Median age' or 'Industry: Food & Lodging'.
    """
    if raw_name.startswith("sector__sector_"):
        code = raw_name.replace("sector__sector_", "")
        return f"Industry: {SECTOR_NAMES.get(code, code)}"
    name = raw_name.replace("numbers__", "")
    return FRIENDLY_NAMES.get(name, name)


def shap_values_for(model, X):
    """Return (SHAP number table, list of easy feature names) for a trained pipeline."""
    prepare = model.named_steps["prepare"]
    tree_model = model.named_steps["model"]

    # Change the rows into the same numbers the model saw (one-hot, etc.)
    matrix = prepare.transform(X)
    if hasattr(matrix, "toarray"):   # sparse -> normal array
        matrix = matrix.toarray()

    if isinstance(tree_model, (xgboost.XGBRegressor, xgboost.XGBClassifier)):
        # Exact TreeSHAP, computed by XGBoost. The last column is the "bias" (the average), so drop it.
        dmatrix = xgboost.DMatrix(np.asarray(matrix, dtype=float))
        values = tree_model.get_booster().predict(dmatrix, pred_contribs=True)[:, :-1]
    else:
        import shap   # only for other models (like random forest)
        values = shap.TreeExplainer(tree_model).shap_values(matrix)
    names = [clean_feature_name(n) for n in prepare.get_feature_names_out()]
    return np.asarray(values), names


def top_reasons(shap_values, names, how_many=2):
    """
    For each row, make two short texts:
        helps = the features that pushed the score UP the most
        hurts = the features that pushed the score DOWN the most
    """
    helps, hurts = [], []
    # The industry itself is not a useful reason ("Food & Lodging hurts" says nothing about
    # the COUNTY), because the score is already compared inside each industry. Skip it.
    usable = [i for i, name in enumerate(names) if not name.startswith("Industry:")]
    for row in shap_values:
        order = [i for i in np.argsort(row) if i in usable]       # smallest -> biggest
        up = [names[i] for i in order[::-1][:how_many] if row[i] > 0]
        down = [names[i] for i in order[:how_many] if row[i] < 0]
        helps.append(", ".join(up) if up else "-")
        hurts.append(", ".join(down) if down else "-")
    return helps, hurts


def main():
    print("STEP 7: Which features matter most?")
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    X = pl.read_parquet(MODEL_TABLE).select(FEATURE_COLUMNS).to_pandas()

    values, names = shap_values_for(model, X)
    # Average size of the push, ignoring up or down (so I use the absolute value)
    importance = np.abs(values).mean(axis=0)

    print("  Top 10 features (average push on the score):")
    for i in np.argsort(importance)[::-1][:10]:
        print(f"     {names[i]:<55} {importance[i]:.3f}")


if __name__ == "__main__":
    main()
