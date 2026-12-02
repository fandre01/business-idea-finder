"""
train_models.py - STEP 6: train machine learning models and compare them.

Input : model_table.parquet (data/gold/)
Output: models/best_model.joblib   (the best model, saved)
        models/model_scores.csv    (the scores of every model)

THE QUESTION
    Can I predict a county's success_score for an industry, using only
    the clues (features): income, age, race %, pay, size, industry?

THE 4 MODELS (from simple to strong)
    1. Average guess   - always guesses the average. The score to beat. (baseline)
    2. Linear regression - draws a straight-line formula. Simple and easy to explain.
    3. Random forest   - many decision trees vote together.
    4. XGBoost         - trees that fix the mistakes of the trees before them.

HOW I TEST THEM (very important)
    I split the data BY STATE. The model learns from some states and is tested
    on states it has NEVER seen. This is a hard and honest test: it shows if the
    model works in a NEW place, not only on places it already knows.
    I do this 5 times (5 "folds"), so every state is used as a test once.

THE SCORES
    R2   : 1.0 = perfect. 0.0 = same as guessing the average. Below 0 = worse than guessing.
    RMSE : the typical size of the error (smaller is better).
    MAE  : the average size of the error (smaller is better).

How to run:
    python src/train_models.py
"""
import joblib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from config import MODEL_TABLE, MODELS_DIR, RANDOM_SEED
from features import FEATURE_COLUMNS

TARGET = "success_score"
CATEGORY_COLUMNS = ["sector"]                                        # text -> needs one-hot
NUMBER_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORY_COLUMNS]


def load_data():
    """Read the model table. ML libraries like pandas, so I convert Polars -> pandas here."""
    table = pl.read_parquet(MODEL_TABLE).to_pandas()
    X = table[FEATURE_COLUMNS]          # the clues
    y = table[TARGET]                   # the answer
    groups = table["state_name"]        # used to split by state
    return table, X, y, groups


def make_model(estimator, scale_numbers=False):
    """
    Build a pipeline: prepare the columns, then run the model.
    - sector (text) -> one-hot: one 0/1 column for each industry
    - numbers       -> kept as they are (linear regression also needs them scaled)
    """
    number_step = StandardScaler() if scale_numbers else "passthrough"
    prepare = ColumnTransformer([
        ("sector", OneHotEncoder(handle_unknown="ignore"), CATEGORY_COLUMNS),
        ("numbers", number_step, NUMBER_COLUMNS),
    ])
    return Pipeline([("prepare", prepare), ("model", estimator)])


def get_models():
    """The 4 models I compare."""
    return {
        "1. Average guess (baseline)": make_model(DummyRegressor(strategy="mean")),
        "2. Linear regression": make_model(LinearRegression(), scale_numbers=True),
        "3. Random forest": make_model(RandomForestRegressor(
            n_estimators=300,        # 300 trees
            min_samples_leaf=5,      # each leaf needs 5+ rows (stops memorizing)
            n_jobs=-1,               # use all CPU cores
            random_state=RANDOM_SEED,
        )),
        "4. XGBoost": make_model(XGBRegressor(
            n_estimators=400,
            learning_rate=0.03,      # small steps = more careful learning
            max_depth=4,             # shallow trees (stops memorizing)
            subsample=0.8,           # each tree sees 80% of the rows
            colsample_bytree=0.8,    # each tree sees 80% of the columns
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )),
    }


def main():
    print("STEP 6: Training and comparing models")
    table, X, y, groups = load_data()
    print(f"  {len(X):,} rows, {len(FEATURE_COLUMNS)} features, {groups.nunique()} states")

    # Split by state: 5 folds. In each fold, some states are hidden for testing.
    folds = GroupKFold(n_splits=5)

    results = []
    for name, model in get_models().items():
        scores = cross_validate(
            model, X, y, groups=groups, cv=folds,
            scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
        )
        row = {
            "model": name,
            "r2": scores["test_r2"].mean(),
            "r2_std": scores["test_r2"].std(),       # how much the score changes between folds
            "rmse": -scores["test_rmse"].mean(),     # sklearn gives errors as negative, so flip
            "mae": -scores["test_mae"].mean(),
        }
        results.append(row)
        print(f"  {name:<30} R2 {row['r2']:>6.3f} (+/- {row['r2_std']:.3f})   RMSE {row['rmse']:.3f}   MAE {row['mae']:.3f}")

    results = pd.DataFrame(results)
    results.to_csv(MODELS_DIR / "model_scores.csv", index=False)

    # Pick the best model by R2 and train it again on ALL the data, then save it.
    best_name = results.sort_values("r2", ascending=False).iloc[0]["model"]
    best_model = get_models()[best_name]
    best_model.fit(X, y)
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    print(f"  Best model: {best_name}. Saved to models/best_model.joblib")
    print("Done.")


if __name__ == "__main__":
    main()
