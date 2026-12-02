"""
predict.py - STEP 8: make the final table that the web app reads.

Input : model_table.parquet, best_model.joblib
Output: predictions.parquet (data/gold/)

For every county + industry, the table has:
    actual_score     = what REALLY happened in 2019-2023 (from the data)
    predicted_score  = what my model expects, using only the county's profile
    helps / hurts    = the main reasons (from SHAP)

WHY THE PREDICTED SCORE IS "OUT-OF-FOLD" (very important and honest)
    If a model predicts rows it already learned from, it looks too good (it "remembers").
    So here every row is predicted by a model that NEVER saw that row's STATE.
    This is the same fair test I used in train_models.py.

HOW THE APP SHOULD USE THEM
    - actual_score is a FACT about the past.
    - predicted_score is a GUIDE: "counties with this profile tend to do like this."

How to run:
    python src/predict.py
"""
import joblib
import polars as pl
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, cross_val_predict

from config import MODEL_TABLE, PREDICTIONS_FILE, SUCCESS_MODEL
from explain_model import shap_values_for, top_reasons
from features import FEATURE_COLUMNS




def main():
    print("STEP 8: Making predictions for the app")
    table = pl.read_parquet(MODEL_TABLE)
    pdf = table.to_pandas()
    X = pdf[FEATURE_COLUMNS]
    y = pdf["success_score"]

    model = joblib.load(SUCCESS_MODEL)

    # Out-of-fold predictions: each state is predicted by a model that did not see it.
    # clone() makes a fresh, untrained copy of the model for each fold.
    predicted = cross_val_predict(
        clone(model), X, y, groups=pdf["state_name"], cv=GroupKFold(n_splits=5)
    )

    # The reasons (SHAP) come from the final model trained on all the data.
    values, names = shap_values_for(model, X)
    helps, hurts = top_reasons(values, names)

    result = table.select(
        "county_fips", "county_name", "state_name", "sector", "sector_name",
        pl.col("success_score").alias("actual_score"),
        "avg_exit_rate", "avg_net_job_creation_rate",
        "avg_estabs", "median_income", "total_population",
        "recent_job_growth_pct", "recent_business_growth_pct", "recent_wage_growth_pct",
    ).with_columns(
        pl.Series("predicted_score", predicted),
        pl.Series("helps", helps),
        pl.Series("hurts", hurts),
    ).with_columns(
        # Easy-to-read score from 0 to 100: "better than X% of U.S. counties in this industry".
        # rank() gives 1 to the smallest value, so rank / count is a fraction between 0 and 1.
        # The app AND the chatbot both read these two columns, so the numbers always match.
        (pl.col("actual_score").rank().over("sector") / pl.len().over("sector") * 100)
        .round(0).cast(pl.Int64).alias("actual_percentile"),
        (pl.col("predicted_score").rank().over("sector") / pl.len().over("sector") * 100)
        .round(0).cast(pl.Int64).alias("predicted_percentile"),
    )

    result.write_parquet(PREDICTIONS_FILE)
    print(f"  Saved {PREDICTIONS_FILE.name}: {result.height:,} rows")

    # Quick honest check: how close are predicted and actual?
    corr = result.select(pl.corr("actual_score", "predicted_score")).item()
    print(f"  Correlation between predicted and actual score: {corr:.2f}")
    print("Done.")


if __name__ == "__main__":
    main()
