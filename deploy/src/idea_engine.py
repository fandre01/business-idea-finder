"""
idea_engine.py - the BRAIN of the "Idea Finder" in the app (LIVE ML inference).

When a person fills in the form (skills, state, loan size ...), this file scores EVERY
business idea (169 ideas) in a fraction of a second, with 4 parts:

    1. FIT          skill match (cosine similarity, skill_match.py)             0-100
    2. SAFETY       100 - risk. Risk = the loan risk model's % for THIS person's numbers
                    (XGBoost, train_risk_model.py), turned into a 0-100 rank
    3. OPPORTUNITY  fewer businesses than expected in their state or county (gap_model.py)
    4. GROWTH       jobs growth of the sector in their state, 2023-2025 (BLS QCEW)

    FINAL SCORE = weighted average of the 4 parts. The person chooses the weights.

It also EXPLAINS the risk for one idea (SHAP values = how much each answer pushed the risk
up or down) and makes a "what if" curve (risk for different loan sizes).

The app uses it like this:
    engine = IdeaEngine(warehouse_path, risk_model_path)
    table = engine.score_ideas(profile)
"""
import duckdb
import joblib
import numpy as np
import pandas as pd
import polars as pl
import xgboost

from skill_match import GROUPS, fit_scores
from train_risk_model import FEATURES, FRIENDLY, make_features

# Default answers (used when the person leaves something empty)
DEFAULT_PROFILE = {
    "state_code": "ID",
    "county_fips": None,             # None = the whole state
    "skills": {g: 3 for g in GROUPS},
    "loan_amount": 150_000,
    "jobs": 3,
    "business_age": "startup",
    "business_type": "individual",
    "is_franchise": 0,
    "is_line_of_credit": 0,
    "has_collateral": 1,
    "weights": {"fit": 35, "safety": 30, "opportunity": 20, "growth": 15},
}


def percentile_rank(values, higher_is_better=True):
    """Turn numbers into 0-100 ranks (100 = best of all the ideas). Empty values get 50."""
    series = pd.Series(values, dtype=float)
    ranks = series.rank(pct=True, ascending=higher_is_better) * 100
    return ranks.fillna(50).round(1).to_numpy()


class IdeaEngine:
    def __init__(self, warehouse_path, risk_model_path):
        self.warehouse_path = str(warehouse_path)
        self.risk_model = joblib.load(risk_model_path)
        # The ideas, with their skill profile and SBA facts (loaded once, kept in memory)
        self.ideas = self.sql("""
            SELECT i.*, s.sector_name
            FROM dim_industry i JOIN dim_sector s USING (sector)
            WHERE i.is_idea ORDER BY i.naics4
        """)
        # Skill columns in the warehouse are named skill_xxx. skill_match wants z_<group>.
        skill_cols = [c for c in self.ideas.columns if c.startswith("skill_")]
        self.skills_table = self.ideas.select(
            [pl.col(c).alias(f"z_{g}") for c, g in zip(skill_cols, GROUPS)])
        self.base_rate = float(self.sql("SELECT AVG(failed) AS r FROM fact_sba_loan")["r"][0])

    # ------------------------------------------------------------------
    def sql(self, query, params=None):
        """Run one SQL query on the warehouse (read-only) and return a Polars table."""
        with duckdb.connect(self.warehouse_path, read_only=True) as con:
            # The "?" in the SQL are filled with params. (Never paste user text into SQL directly:
            # that is how "SQL injection" attacks happen.)
            return con.sql(query, params=params or None).pl()

    # ------------------------------------------------------------------
    def model_rows(self, profile, naics4_list):
        """One model input row per idea, with the person's own numbers."""
        rows = pl.DataFrame({
            "naics4": naics4_list,
            "state": [profile["state_code"]] * len(naics4_list),
            "loan_amount": [float(profile["loan_amount"])] * len(naics4_list),
            "term_months": [120.0] * len(naics4_list),   # not a feature; make_features needs it
            "jobs": [float(profile["jobs"])] * len(naics4_list),
            "is_franchise": [int(profile["is_franchise"])] * len(naics4_list),
            "is_line_of_credit": [int(profile["is_line_of_credit"])] * len(naics4_list),
            "has_collateral": [int(profile["has_collateral"])] * len(naics4_list),
            "business_age": [profile["business_age"]] * len(naics4_list),
            "business_type": [profile["business_type"]] * len(naics4_list),
        })
        return make_features(rows).to_pandas()[FEATURES]

    def predict_risk(self, profile, naics4_list):
        """The % chance of failure (loan charged off within 7 years), for each idea."""
        return self.risk_model.predict_proba(self.model_rows(profile, naics4_list))[:, 1]

    # ------------------------------------------------------------------
    def market(self, profile):
        """Market numbers for every idea: in the chosen county, or in the whole state."""
        if profile.get("county_fips"):
            return self.sql("""
                SELECT naics4, actual, expected, gap, actual_vs_expected, p_fewer
                FROM fact_market WHERE county_fips = ?""", [profile["county_fips"]])
        return self.sql("""
            SELECT naics4, actual, expected, gap, actual_vs_expected, shortage_counties
            FROM v_state_idea_market WHERE state_code = ?""", [profile["state_code"]])

    def growth(self, profile):
        return self.sql("""SELECT sector, job_growth_pct FROM v_state_sector_growth
                           WHERE state_code = ?""", [profile["state_code"]])

    # ------------------------------------------------------------------
    def score_ideas(self, profile):
        """Score all ideas for one person. Returns a table sorted by the final score."""
        profile = {**DEFAULT_PROFILE, **profile}
        ideas = self.ideas
        # XGBoost gives float32 numbers; float64 avoids ugly rounding like 1.8999999761
        risk = self.predict_risk(profile, ideas["naics4"].to_list()).astype(np.float64)

        table = ideas.select(
            "naics4", "title", "sector", "sector_name", "loans", "failure_rate",
            "median_startup_loan", "median_jobs", "franchise_share", "self_employed_share", "in_cbp",
        ).with_columns(
            pl.Series("fit", fit_scores(profile["skills"], self.skills_table)),
            pl.Series("risk", np.round(risk * 100, 2)),                     # in %
            pl.Series("risk_vs_average", np.round(risk / self.base_rate, 2)),
        )
        table = table.join(self.market(profile), on="naics4", how="left")
        table = table.join(self.growth(profile), on="sector", how="left")

        weights = profile["weights"]
        table = table.with_columns(
            pl.Series("safety", percentile_rank(table["risk"].to_numpy(), higher_is_better=False)),
            # Opportunity: the LOWER real/expected is, the bigger the opportunity
            pl.Series("opportunity", percentile_rank(table["actual_vs_expected"].to_numpy(), higher_is_better=False)),
            pl.Series("growth", percentile_rank(table["job_growth_pct"].to_numpy())),
            # Can the person's loan pay for a typical start? (median loan of new businesses)
            (pl.lit(float(profile["loan_amount"])) >= 0.5 * pl.col("median_startup_loan")).alias("budget_ok"),
        )
        total_weight = sum(weights.values()) or 1
        table = table.with_columns(
            ((pl.col("fit") * weights["fit"] + pl.col("safety") * weights["safety"]
              + pl.col("opportunity") * weights["opportunity"] + pl.col("growth") * weights["growth"])
             / total_weight).round(1).alias("score")
        )
        return table.sort("score", descending=True)

    # ------------------------------------------------------------------
    def explain_risk(self, profile, naics4):
        """
        SHAP for ONE idea: how much each answer pushed the risk up (+) or down (-).
        XGBoost computes exact SHAP values for trees itself (pred_contribs=True).
        The values are in "log-odds" (the model's inner scale); bigger = stronger push.
        """
        profile = {**DEFAULT_PROFILE, **profile}
        prepare = self.risk_model.named_steps["prepare"]
        booster = self.risk_model.named_steps["model"].get_booster()
        matrix = prepare.transform(self.model_rows(profile, [naics4]))
        if hasattr(matrix, "toarray"):          # one-hot can give a "sparse" matrix -> normal array
            matrix = matrix.toarray()
        contributions = booster.predict(xgboost.DMatrix(np.asarray(matrix, dtype=float)), pred_contribs=True)[0]
        names = prepare.get_feature_names_out()

        # One-hot makes several columns per answer (business_age_startup, business_age_new ...).
        # Add them back together, so each ANSWER gets one number.
        totals = {}
        for name, value in zip(names, contributions[:-1]):        # the last one is the bias
            original = next(f for f in FEATURES if name.split("__", 1)[1].startswith(f))
            totals[FRIENDLY[original]] = totals.get(FRIENDLY[original], 0.0) + float(value)
        out = pl.DataFrame({"factor": list(totals), "push": list(totals.values())})
        return out.filter(pl.col("push").abs() > 1e-4).sort(pl.col("push").abs(), descending=True)

    def what_if_loan(self, profile, naics4, amounts=None):
        """Risk for many loan sizes (everything else stays the same). For the 'what if' chart."""
        profile = {**DEFAULT_PROFILE, **profile}
        amounts = amounts if amounts is not None else np.geomspace(10_000, 2_000_000, 40)
        rows = pd.concat([self.model_rows({**profile, "loan_amount": a}, [naics4]) for a in amounts])
        return amounts, self.risk_model.predict_proba(rows)[:, 1] * 100

    def best_counties(self, state_code, naics4, limit=15):
        """Counties in a state with the biggest SHORTAGE of this kind of business."""
        return self.sql("""
            SELECT c.county_name, c.population, m.actual, ROUND(m.expected, 1) AS expected,
                   ROUND(m.gap, 1) AS gap, m.p_fewer, m.per_10k_people, c.cluster_name
            FROM fact_market m JOIN dim_county c USING (county_fips)
            WHERE c.state_code = ? AND m.naics4 = ?
            ORDER BY m.gap DESC LIMIT ?""", [state_code, naics4, limit])
