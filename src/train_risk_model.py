"""
train_risk_model.py - STEP 9b: the LOAN RISK model (classification).

THE QUESTION
    "If I borrow $X for a business of type Y in state Z, what is the chance it fails
     (the SBA loan is charged off) within 7 years?"

    Each row is ONE REAL LOAN (479,000 loans from 2010-2019), not an average.
    So the model can answer for ONE person, with THEIR numbers. This is live ML inference
    in the app: the person changes the loan size, and the risk changes.

THE FEATURES (only things a new owner KNOWS before borrowing - nothing from the future)
    industry (4-digit), sector, state, loan size, jobs, franchise or not,
    business age (startup / new / existing / buying), owner type, line of credit, collateral.
    NOT used: interest rate, SBA program, approval year (they change with the economy and
    the person cannot choose them), and nothing about race, sex or age of the owner.
    NOT used: loan LENGTH, because it LEAKS the answer (see the note at NUMBERS below).

TARGET ENCODING (a key idea)
    There are 300+ industries. One-hot would make 300+ columns. Instead, TargetEncoder
    replaces each industry with its past failure rate, made with CROSS-FITTING (the rate for a
    row is computed WITHOUT that row), so the model does not "see its own answer" (no leakage).

HOW I TEST IT (honest and hard): A TEST IN THE FUTURE ("out-of-time")
    train      = loans from 2010-2014
    validation = loans from 2015-2016  (used to choose when to stop adding trees)
    test       = loans from 2017-2019  (NEVER seen, and LATER in time)
    A random split would mix years and look better than real life. A time split copies the
    real use: learn from the past, predict the future.

THE SCORES
    ROC-AUC : 0.5 = coin flip, 1.0 = perfect ranking of risky vs safe loans
    PR-AUC  : useful because failures are rare (about 6%). Compare it with the base rate.
    Brier   : the average squared error of the probability (smaller is better)
    Calibration: when the model says 10%, do about 10% really fail?

THE MODELS (from simple to strong)
    1. Base rate         - every loan gets the same average risk (the score to beat)
    2. Industry average  - risk = the industry's past failure rate (what most people do)
    3. Logistic regression
    4. XGBoost           - the final model

How to run:
    python src/train_risk_model.py
"""
import json
import threading

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from xgboost import XGBClassifier

from config import (
    FIGURES_DIR, MODEL_METRICS, RANDOM_SEED, RISK_MODEL, SBA_CLEAN, SBA_TEST_PREDICTIONS,
    SBA_TRAIN_LAST_YEAR, sector_of,
)

TARGET = "failed"
TARGET_ENCODED = ["naics4", "state"]                                  # many categories
ONE_HOT = ["sector", "business_age", "business_type"]                # few categories
NUMBERS = ["log_loan_amount", "jobs", "is_franchise", "is_line_of_credit", "has_collateral"]
# "term_years" (loan length) is NOT a feature, on purpose. DATA LEAKAGE found on 2026-12-02:
# paid loans have standard lengths (60, 84, 120, 300 months), but FAILED loans have odd lengths
# (52, 53, 54, 7 months ...). The SBA seems to CHANGE the length after a loan fails. With it, the
# model looked amazing (ROC-AUC 0.935) only because the column "knew" the answer.
FEATURES = TARGET_ENCODED + ONE_HOT + NUMBERS

# Easy names, for the "why" explanations in the app
FRIENDLY = {
    "naics4": "Industry (its past failure rate)", "state": "State", "log_loan_amount": "Loan size",
    "term_years": "Loan length", "jobs": "Number of jobs", "is_franchise": "Franchise",
    "is_line_of_credit": "Line of credit", "has_collateral": "Collateral",
    "sector": "Sector", "business_age": "Business age", "business_type": "Owner type",
}


def make_features(loans):
    """Turn the clean loan table into the model's input columns (works for 1 row or 500,000)."""
    return loans.with_columns(
        pl.col("loan_amount").log().alias("log_loan_amount"),
        (pl.col("term_months") / 12).alias("term_years"),
        pl.col("naics4").str.slice(0, 2).map_elements(sector_of, return_dtype=pl.Utf8).alias("sector"),
        pl.col("state").fill_null("unknown"),
    )


def load_loans():
    loans = make_features(pl.read_parquet(SBA_CLEAN))
    return loans.to_pandas()


def make_prepare(scale=False):
    """Prepare the columns. (Same steps for every model, so the comparison is fair.)"""
    return ColumnTransformer([
        ("target", TargetEncoder(target_type="binary", random_state=RANDOM_SEED), TARGET_ENCODED),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=50), ONE_HOT),
        ("numbers", StandardScaler() if scale else "passthrough", NUMBERS),
    ])


def xgb(n_estimators=2000, early_stopping=True):
    return XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=20,      # each leaf needs real weight (stops memorizing rare cases)
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=100 if early_stopping else None,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        # NO "scale_pos_weight": I want TRUE probabilities (a 6% risk must mean about 6%).
        # Re-weighting would make the ranking a bit different but the % would be wrong.
    )


def fit_xgb(X, y, n_estimators=2000, eval_rows=None):
    """
    Prepare the columns, then train XGBoost. Returns a Pipeline (prepare + model) for predict.

    Two important details:
    1. fit_transform (not fit, then transform): for the TRAINING rows, TargetEncoder then uses
       CROSS-FITTING (each row's industry rate is computed without that row). With
       fit-then-transform, each row would see its own answer inside the industry rate = leakage.
    2. MONOTONE CONSTRAINT on loan size: in the real data, bigger loans fail LESS
       (8.2% for ~$18k loans, 2.4% for ~$1.2M loans; see src/eda.py). I tell XGBoost the risk may
       only go DOWN (or stay) when the loan gets bigger. Without it, the "what if" chart had an
       odd spike near $150k. Cost: ROC-AUC 0.649 -> 0.646 (I tested it). Worth it: logical answers.
    """
    prepare = make_prepare()
    X_ready = prepare.fit_transform(X, y)
    names = list(prepare.get_feature_names_out())
    model = xgb(n_estimators, early_stopping=eval_rows is not None)
    model.set_params(monotone_constraints=tuple(-1 if n == "numbers__log_loan_amount" else 0 for n in names))
    extra = {}
    if eval_rows is not None:
        extra = {"eval_set": [(prepare.transform(eval_rows[0]), eval_rows[1])], "verbose": False}
    model.fit(X_ready, y, **extra)
    return Pipeline([("prepare", prepare), ("model", model)])


def scores(y, p):
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "brier": round(brier_score_loss(y, p), 5),
        "log_loss": round(log_loss(y, p), 5),
    }


def top_decile_lift(y, p):
    """How many times more failures are in the 10% riskiest loans than on average."""
    cut = np.quantile(p, 0.9)
    return round(float(y[p >= cut].mean() / y.mean()), 2)


def main():
    print("STEP 9b: Training the LOAN RISK model (SBA 7(a) loans)")
    loans = load_loans()
    year = loans["approval_fy"]
    train = loans[year <= SBA_TRAIN_LAST_YEAR - 2]
    valid = loans[(year > SBA_TRAIN_LAST_YEAR - 2) & (year <= SBA_TRAIN_LAST_YEAR)]
    test = loans[year > SBA_TRAIN_LAST_YEAR]
    print(f"  train {len(train):,} loans (2010-{SBA_TRAIN_LAST_YEAR - 2}) | "
          f"validation {len(valid):,} | test {len(test):,} ({SBA_TRAIN_LAST_YEAR + 1}-2019)")
    print(f"  failure rate: train {train[TARGET].mean():.2%}, test {test[TARGET].mean():.2%}")

    y_test = test[TARGET].to_numpy()
    results, test_probs = {}, {}

    # 1. Base rate: everybody gets the training average
    p = np.full(len(test), train[TARGET].mean())
    results["1. Base rate (baseline)"] = scores(y_test, p)
    # 2. Industry average: the past failure rate of the industry (smoothed by TargetEncoder)
    enc = TargetEncoder(target_type="binary", random_state=RANDOM_SEED).fit(train[["naics4"]], train[TARGET])
    p = enc.transform(test[["naics4"]]).ravel()
    results["2. Industry average"] = scores(y_test, p)
    # 3. Logistic regression (train + validation)
    fit_rows = pd.concat([train, valid])
    logit = Pipeline([("prepare", make_prepare(scale=True)),
                      ("model", LogisticRegression(max_iter=2000))])
    logit.fit(fit_rows[FEATURES], fit_rows[TARGET])
    p = logit.predict_proba(test[FEATURES])[:, 1]
    results["3. Logistic regression"] = scores(y_test, p)
    test_probs["logistic"] = p

    # 4. XGBoost with EARLY STOPPING: add trees until the VALIDATION score stops improving
    tested = fit_xgb(train[FEATURES], train[TARGET], eval_rows=(valid[FEATURES], valid[TARGET]))
    best_trees = tested.named_steps["model"].best_iteration + 1
    p = tested.predict_proba(test[FEATURES])[:, 1]
    results["4. XGBoost"] = scores(y_test, p)
    results["4. XGBoost"]["top_10pct_lift"] = top_decile_lift(y_test, p)
    test_probs["xgboost"] = p
    print(f"  XGBoost stopped at {best_trees} trees (early stopping on 2015-2016 loans)")

    print(f"\n  {'model':<26}{'ROC-AUC':>9}{'PR-AUC':>9}{'Brier':>10}")
    for name, s in results.items():
        print(f"  {name:<26}{s['roc_auc']:>9.3f}{s['pr_auc']:>9.3f}{s['brier']:>10.4f}")
    print(f"  (PR-AUC of a coin flip = the failure rate = {y_test.mean():.3f})")
    print(f"  The 10% riskiest loans fail {results['4. XGBoost']['top_10pct_lift']}x more than average")

    # Save the test predictions (the app draws the calibration and ROC charts from them)
    pl.DataFrame({
        "approval_fy": test["approval_fy"].to_numpy(), "naics4": test["naics4"].to_numpy(),
        "failed": y_test, "p_xgboost": test_probs["xgboost"], "p_logistic": test_probs["logistic"],
    }).write_parquet(SBA_TEST_PREDICTIONS)
    plot_calibration(y_test, test_probs)

    # FINAL MODEL for the app: train on ALL years (2010-2019), with the number of trees
    # that early stopping found. Newer years help the app, and the test above stays honest.
    final = fit_xgb(loans[FEATURES], loans[TARGET], n_estimators=best_trees)
    joblib.dump(final, RISK_MODEL)
    print(f"\n  Final model trained on all {len(loans):,} loans. Saved to models/{RISK_MODEL.name}")

    save_metrics("risk_model", {
        "question": "chance an SBA 7(a) loan is charged off within 7 years",
        "rows": len(loans), "train_years": f"2010-{SBA_TRAIN_LAST_YEAR}",
        "test_years": f"{SBA_TRAIN_LAST_YEAR + 1}-2019", "test_rows": len(test),
        "test_failure_rate": round(float(y_test.mean()), 4), "trees": best_trees,
        "leakage_note": "loan length removed: with it XGBoost ROC-AUC was 0.935 (too good, leaked)",
        "monotone_constraint": "risk can only go down as the loan gets bigger (matches the data)",
        "results": results,
    })
    print("Done.")


def plot_calibration(y, probs):
    """Calibration chart: when the model says X%, how many REALLY failed?"""
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, p in probs.items():
        real, said = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(said * 100, real * 100, marker="o", label=name)
    top = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, top], [0, top], "--", color="grey", label="perfect")
    ax.set_xlabel("Model says (% fail)")
    ax.set_ylabel("Really failed (%)")
    ax.set_title("Calibration on 2017-2019 loans (never seen)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "risk_calibration.png", dpi=120)
    plt.close(fig)


_METRICS_LOCK = threading.Lock()


def save_metrics(key, value):
    """Add one model's scores to models/model_metrics.json (keeps the other models' scores)."""
    # The pipeline can train 2 models AT THE SAME TIME (in parallel). Without a lock, both could
    # read the file, and the second write would delete the first model's scores.
    with _METRICS_LOCK:
        data = json.loads(MODEL_METRICS.read_text()) if MODEL_METRICS.exists() else {}
        data[key] = value
        MODEL_METRICS.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
