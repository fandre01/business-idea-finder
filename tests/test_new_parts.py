"""
test_new_parts.py - tests for the data engineering and ML parts added in December 2026.

Most tests use SMALL FAKE data, so they run anywhere in a second (also on GitHub Actions,
where the 600 MB of real data does not exist). The last tests use the real warehouse and are
SKIPPED when it is not there.

Run:  pytest
"""
from datetime import date

import numpy as np
import polars as pl
import pytest

import ingest
import quality
from clean_new_sources import SBA_KEEP, label_failed
from config import RISK_MODEL, SBA_FAIL_WINDOW_MONTHS, WAREHOUSE_DB, sector_of
from idea_engine import percentile_rank
from meta_db import file_sha256
from skill_match import GROUPS, fit_scores
from train_risk_model import FEATURES
from warehouse import skill_column


# ---------------------------------------------------------------------------
# Ingest (bronze)
# ---------------------------------------------------------------------------
def test_sha256_fingerprint_is_stable_and_changes_with_content(tmp_path):
    a = tmp_path / "a.txt"
    a.write_text("hello")
    first = file_sha256(a)
    assert first == file_sha256(a)            # same file -> same fingerprint
    a.write_text("hello!")
    assert first != file_sha256(a)            # one character changed -> different fingerprint


def test_finds_the_newest_sba_file(monkeypatch):
    """The SBA page lists several versions. The incremental loader must pick the NEWEST."""
    page = """
      <a href="https://data.sba.gov/files/FOIA_7a_FY2010_FY2019_asof_260331.csv">March</a>
      <a href="https://data.sba.gov/files/FOIA_7a_FY2010_FY2019_asof_260930.csv">September</a>
      <a href="https://data.sba.gov/files/FOIA_7a_FY2020_Present_asof_261231.csv">other file</a>
    """

    class FakeResponse:
        text = page

    monkeypatch.setattr(ingest, "get_with_retry", lambda url, **kw: FakeResponse())
    link, version = ingest.find_newest_sba_link()
    assert link.endswith("FOIA_7a_FY2010_FY2019_asof_260930.csv")
    assert version == "2026-09-30"


# ---------------------------------------------------------------------------
# Clean (silver)
# ---------------------------------------------------------------------------
def test_private_sba_columns_never_reach_silver():
    """Owner names and street addresses must stay in bronze only."""
    for private in ("BorrName", "BorrStreet", "BorrZip", "BankName"):
        assert private not in SBA_KEEP


def test_failure_label_uses_the_7_year_window():
    window_days = SBA_FAIL_WINDOW_MONTHS * 30.44
    loans = pl.DataFrame({
        "loan_status": ["CHGOFF", "CHGOFF", "PIF", "EXEMPT"],
        "approval_date": [date(2012, 1, 1)] * 4,
        "chargeoff_date": [date(2014, 6, 1), date(2021, 6, 1), None, None],   # 2.4 years, 9.4 years
    })
    labels = label_failed(loans)["failed"].to_list()
    assert window_days > 2.4 * 365
    assert labels == [1, 0, 0, 0]   # failed early = 1; failed after 7 years, paid, or active = 0


def test_sector_codes():
    assert sector_of("72") == "72"
    assert sector_of("32") == "31-33"
    assert sector_of("45") == "44-45"
    assert sector_of("49") == "48-49"


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
@pytest.fixture
def no_logging(monkeypatch):
    """Do not write test results into the real meta database."""
    monkeypatch.setattr(quality, "log_check", lambda *args, **kwargs: None)


def test_quality_accepts_good_data(no_logging):
    good = pl.DataFrame({"county_fips": ["16001", "16003"], "naics4": ["7225", "7225"],
                         "establishments": [10, 3], "employees": [100, 20]})
    assert quality.check_table("silver", "test", good, quality.CbpIndustrySchema,
                               [quality.no_duplicates("county_fips", "naics4")]) == 0


def test_quality_stops_bad_data(no_logging):
    """A county code that lost its zero (1001 instead of 01001) must STOP the pipeline."""
    bad = pl.DataFrame({"county_fips": ["1001", "16003"], "naics4": ["7225", "7225"],
                        "establishments": [10, 3], "employees": [100, 20]})
    with pytest.raises(quality.DataQualityError):
        quality.check_table("silver", "test", bad, quality.CbpIndustrySchema, [])


def test_quality_finds_duplicates(no_logging):
    dup = pl.DataFrame({"county_fips": ["16001", "16001"], "naics4": ["7225", "7225"],
                        "establishments": [10, 3], "employees": [100, 20]})
    with pytest.raises(quality.DataQualityError):
        quality.check_table("silver", "test", dup, quality.CbpIndustrySchema,
                            [quality.no_duplicates("county_fips", "naics4")])


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def test_risk_model_has_no_leaky_features():
    """Loan length leaks the answer (the SBA changes it after a loan fails). It must stay out."""
    for leaky in ("term_years", "term_months", "chargeoff_date", "loan_status", "approval_fy"):
        assert leaky not in FEATURES


def test_skill_match_prefers_the_matching_idea():
    # Two fake ideas: idea A needs "Money and numbers", idea B needs "Fixing and building"
    z = {f"z_{g}": [0.0, 0.0] for g in GROUPS}
    z["z_Money and numbers"] = [2.0, -1.0]
    z["z_Fixing and building (hands-on)"] = [-1.0, 2.0]
    ideas = pl.DataFrame(z)
    numbers_person = {g: 3 for g in GROUPS} | {"Money and numbers": 5, "Fixing and building (hands-on)": 1}
    scores = fit_scores(numbers_person, ideas)
    assert scores[0] > scores[1]
    assert all(0 <= s <= 100 for s in scores)


def test_skill_match_is_neutral_when_all_ratings_are_equal():
    ideas = pl.DataFrame({f"z_{g}": [1.0, -1.0] for g in GROUPS})
    assert list(fit_scores({g: 4 for g in GROUPS}, ideas)) == [50.0, 50.0]


def test_percentile_rank_direction():
    assert list(percentile_rank([1, 2, 3])) == [pytest.approx(33.3, abs=0.1), pytest.approx(66.7, abs=0.1), 100.0]
    assert percentile_rank([1, 2, 3], higher_is_better=False)[0] == 100.0
    assert percentile_rank([np.nan, 1.0])[0] == 50.0           # empty -> neutral


def test_skill_column_names_are_safe_sql():
    assert skill_column("Fixing and building (hands-on)") == "skill_fixing_and_building_hands_on"


# ---------------------------------------------------------------------------
# Real warehouse (skipped if the pipeline has not run)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def engine():
    if not WAREHOUSE_DB.exists() or not RISK_MODEL.exists():
        pytest.skip("Warehouse or risk model not found. Run src/pipeline.py first.")
    from idea_engine import IdeaEngine
    return IdeaEngine(WAREHOUSE_DB, RISK_MODEL)


def test_engine_scores_every_idea(engine):
    table = engine.score_ideas({"state_code": "ID"})
    assert table.height == engine.ideas.height
    assert table["risk"].min() > 0 and table["risk"].max() < 100
    assert table["score"].is_between(0, 100).all()
    assert table["score"].is_sorted(descending=True)


def test_bigger_risk_for_worse_plan(engine):
    """Sanity check of live inference: the answers must change the prediction."""
    safe = engine.predict_risk({"state_code": "ID", "loan_amount": 150_000, "jobs": 3,
                                "business_age": "existing", "business_type": "corporation",
                                "is_franchise": 0, "is_line_of_credit": 0, "has_collateral": 1}, ["7225"])[0]
    other = engine.predict_risk({"state_code": "ID", "loan_amount": 150_000, "jobs": 3,
                                 "business_age": "startup", "business_type": "individual",
                                 "is_franchise": 0, "is_line_of_credit": 0, "has_collateral": 0}, ["7225"])[0]
    assert safe != other


def test_shap_explanation_has_factors(engine):
    shap = engine.explain_risk({"state_code": "ID"}, "7225")
    assert shap.height >= 3
    assert "Loan size" in shap["factor"].to_list()


def test_warehouse_foreign_keys_hold(engine):
    """Every fact row must point to a real dimension row (no orphans)."""
    orphans = engine.sql("""
        SELECT (SELECT COUNT(*) FROM fact_market m LEFT JOIN dim_county c USING (county_fips)
                WHERE c.county_fips IS NULL)
             + (SELECT COUNT(*) FROM fact_sba_loan f LEFT JOIN dim_industry i USING (naics4)
                WHERE i.naics4 IS NULL) AS n""")["n"][0]
    assert orphans == 0
