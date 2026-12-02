"""
test_clean_data.py - small tests that check my data is correct.

Why tests? If I change the code later and break something, a test tells me
right away. Run them with:
    pytest
(They need the data files made by the pipeline. If a file is missing, the test is skipped.)
"""
import polars as pl
import pytest

from clean_data import clean_acs
from config import ACS_VARIABLES, BDS_CLEAN, MASTER_FILE, MODEL_TABLE


def read_or_skip(path):
    """Read a parquet file, or skip the test if the pipeline has not made it yet."""
    if not path.exists():
        pytest.skip(f"{path.name} not found. Run the pipeline first.")
    return pl.read_parquet(path)


def test_county_fips_has_5_characters():
    """A county code must be 5 TEXT characters, like '01001' (not the number 1001)."""
    bds = read_or_skip(BDS_CLEAN)
    assert bds["county_fips"].str.len_chars().unique().to_list() == [5]


def test_master_has_no_duplicate_county_and_industry():
    """Each county + industry must appear only once in the master table."""
    master = read_or_skip(MASTER_FILE)
    assert master.select("county_fips", "sector").is_duplicated().sum() == 0


def test_model_table_has_no_empty_target():
    """The target (success_score) must never be empty."""
    table = read_or_skip(MODEL_TABLE)
    assert table["success_score"].null_count() == 0


def test_success_score_is_centered_inside_each_industry():
    """z-scores are made inside each industry, so the average per industry must be about 0."""
    table = read_or_skip(MODEL_TABLE)
    means = table.group_by("sector").agg(pl.col("success_score").mean().alias("m"))["m"]
    # Not exactly 0: after the z-scores, a few rows with missing features were dropped.
    assert means.abs().max() < 0.15


def test_acs_negative_codes_become_null():
    """The Census code -666666666 means 'no data'. It must become null."""
    # One fake county. Every ACS column gets the text "1000", except income (the bad code).
    # (Built from ACS_VARIABLES, so the test keeps working when I add new ACS columns.)
    fake = {code: ["1000"] for code in ACS_VARIABLES}
    fake["B19013_001E"] = ["-666666666"]   # median income = "no data" code
    raw = pl.DataFrame({"NAME": ["Test County, Idaho"], "state": ["16"], "county": ["001"], **fake})
    clean = clean_acs(raw)
    assert clean["median_income"][0] is None
    assert clean["county_fips"][0] == "16001"
    assert clean["state_name"][0] == "Idaho"
