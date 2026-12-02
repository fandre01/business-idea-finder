"""
config.py - ALL project settings in ONE place.

Why this file exists:
    If I want to change something (a year, a folder, a minimum size),
    I change it here, and every other file uses the new value.

Other files use it like this:
    from config import DATA_RAW, TARGET_YEARS
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. FOLDERS
# ---------------------------------------------------------------------------
# PROJECT_ROOT is the main folder (SeniorProjectFall2026).
# This file is in src/, so the main folder is one level up (parents[1]).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The data folders follow the "MEDALLION" design (used by Databricks and many data teams):
#   BRONZE = files exactly as downloaded. Never edited by hand.
#   SILVER = clean tables, one per source (right types, no bad codes, no private columns)
#   GOLD   = final tables for ML and the app, and the DuckDB warehouse (star schema)
DATA_BRONZE = PROJECT_ROOT / "data" / "bronze"
DATA_SILVER = PROJECT_ROOT / "data" / "silver"
DATA_GOLD = PROJECT_ROOT / "data" / "gold"
DATA_META = PROJECT_ROOT / "data" / "meta"            # pipeline records: load log, quality checks, runs
MODELS_DIR = PROJECT_ROOT / "models"                  # saved models
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"    # saved plots

# Make sure the folders exist, so saving files never fails.
# (On some web servers the disk is read-only. Then I skip this step. The app only READS files.)
for _folder in (DATA_BRONZE, DATA_SILVER, DATA_GOLD, DATA_META, MODELS_DIR, FIGURES_DIR):
    try:
        _folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

# Two DuckDB database files (DuckDB = a small, fast SQL database that lives in ONE file):
#   META_DB      = written WHILE the pipeline runs (load log, quality checks, run history)
#   WAREHOUSE_DB = built at the END of the pipeline. The app reads it. (star schema + copies of meta)
# Two files, so the app never blocks the pipeline (and the pipeline never blocks the app).
META_DB = DATA_META / "pipeline_meta.duckdb"
WAREHOUSE_DB = DATA_GOLD / "warehouse.duckdb"

# ---------------------------------------------------------------------------
# 2. BRONZE FILE NAMES AND WHERE TO DOWNLOAD THEM
# ---------------------------------------------------------------------------
BDS_FILE = DATA_BRONZE / "bds2023_st_cty_sec.csv"
BDS_URL = (
    "https://www2.census.gov/programs-surveys/bds/tables/time-series/2023/"
    "bds2023_st_cty_sec.csv"
)

CBP_FILE = DATA_BRONZE / "cbp23co.zip"
CBP_URL = "https://www2.census.gov/programs-surveys/cbp/datasets/2023/cbp23co.zip"

ACS_FILE = DATA_BRONZE / "acs5_2023_county.json"
ACS_YEAR = 2023  # ACS 5-year data for 2023 covers the years 2019 to 2023
ACS_API_URL = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"

# ACS variables: Census code -> my easy column name
ACS_VARIABLES = {
    "B01003_001E": "total_population",
    "B19013_001E": "median_income",
    "B01002_001E": "median_age",
    # (Race, ethnicity and foreign-born variables were removed on purpose. See docs/decisions.md.)
    # --- added later: cost of living, education, jobs, poverty ---
    "B25064_001E": "median_rent",           # typical monthly rent, in dollars
    "B25077_001E": "median_home_value",     # typical home value, in dollars
    "B17001_001E": "poverty_total",         # people counted for the poverty question
    "B17001_002E": "below_poverty",         # people below the poverty line
    "B15003_001E": "education_total",       # people age 25 and older
    "B15003_022E": "bachelors",             # have a bachelor's degree
    "B15003_023E": "masters",               # have a master's degree
    "B15003_024E": "professional_degree",   # have a professional degree
    "B15003_025E": "doctorate",             # have a doctorate
    "B23025_003E": "labor_force",           # people who work or look for work
    "B23025_005E": "unemployed",            # people looking for work, with no job
}

# BLS QCEW: jobs, businesses and wages by county and industry, every quarter.
# It is NEWER than BDS/CBP (2026 exists), so I use it for "recent momentum".
# BLS gives one small file per industry and quarter (about 0.75 MB each).
QCEW_DIR = DATA_BRONZE / "qcew"
QCEW_URL = "https://data.bls.gov/cew/data/api/{year}/{quarter}/industry/{code}.csv"
# I compare the 4th quarter of 2023 (the last BDS year) with the 4th quarter of 2025.
# Same quarter in both years, so the seasons do not change the result.
QCEW_START = (2023, 4)
QCEW_END = (2025, 4)
# An honest name for my downloads (no fake browser). Some sites ask scripts to say who they are.
USER_AGENT = "Mozilla/5.0 (BYU-Idaho senior project)"
QCEW_USER_AGENT = USER_AGENT

# --- NEW SOURCE: SBA 7(a) loans (U.S. Small Business Administration) ---
# Every 7(a) loan the SBA backed, one row per loan: industry, state, loan size, jobs, and
# what happened (paid in full or "charged off" = never paid back). About 546,000 loans.
# The SBA puts a NEW version every 3 months. The file name has the date: ..._asof_260930.csv
# = "data as of 2026-09-30". My ingest code reads the SBA web page, finds the NEWEST link,
# and downloads it only if I do not have it yet (this is an "incremental load").
SBA_DIR = DATA_BRONZE / "sba"
SBA_PAGE_URL = "https://data.sba.gov/dataset/7a-504-foia"
SBA_FILE_PATTERN = r"https://data\.sba\.gov/[^\"'<> ]*FOIA_7a_FY2010_FY2019_asof_(\d{6})\.csv"
# I use loans approved 2010-2019 only. Why? I need to WAIT 7 years to know if a loan failed.
# A loan from Sept 2019 has its 7 years done in Sept 2026 (= the date of the SBA file).
# Why 7 years and not 5? The SBA writes "charged off" about 1 to 3 years AFTER the business
# stops paying (the median is 4.7 years after the loan). A 7-year window catches 80% of all
# charge-offs; a 5-year window catches only 54%. (I checked this in the data on 2026-12-02.)
SBA_YEARS = (2010, 2019)
SBA_FAIL_WINDOW_MONTHS = 84            # "failed" = charged off within 7 years (84 months)
SBA_TRAIN_LAST_YEAR = 2016             # train on 2010-2016, test on 2017-2019 (a test in the FUTURE)

# --- NEW SOURCE: official NAICS industry names (Census), to name each business idea ---
NAICS_TITLES_URL = "https://www.census.gov/naics/2022NAICS/2-6%20digit_2022_Codes.xlsx"
NAICS_TITLES_FILE = DATA_BRONZE / "naics_2022_codes.xlsx"

# --- NEW SOURCE: O*NET (skills each job needs, from the U.S. Department of Labor) ---
ONET_VERSION = "30_2"
ONET_DIR = DATA_BRONZE / "onet"
ONET_SKILLS_URL = f"https://www.onetcenter.org/dl_files/database/db_{ONET_VERSION}_text/Skills.txt"
ONET_SKILLS_FILE = ONET_DIR / f"Skills_{ONET_VERSION}.txt"

# --- NEW SOURCE: ACS PUMS (Census microdata: one row = one real worker, no names) ---
# It tells me WHICH JOBS people do inside each industry. Example: in restaurants, many cooks
# and servers; in accounting, many accountants. With O*NET I turn that into a SKILL profile.
# I download it state by state (51 small files). Only missing states are downloaded.
PUMS_YEAR = 2024
PUMS_DIR = DATA_BRONZE / "pums"
PUMS_API_URL = f"https://api.census.gov/data/{PUMS_YEAR}/acs/acs1/pums"
# 50 states + DC (Census state codes). Puerto Rico is not in this survey.
STATE_CODES = [
    "01", "02", "04", "05", "06", "08", "09", "10", "11", "12", "13", "15", "16", "17", "18",
    "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "33",
    "34", "35", "36", "37", "38", "39", "40", "41", "42", "44", "45", "46", "47", "48", "49",
    "50", "51", "53", "54", "55", "56",
]

# ---------------------------------------------------------------------------
# 3. SILVER FILE NAMES (made by clean_data.py and clean_new_sources.py)
# ---------------------------------------------------------------------------
QCEW_CLEAN = DATA_SILVER / "qcew_clean.parquet"
BDS_CLEAN = DATA_SILVER / "bds_clean.parquet"
CBP_CLEAN = DATA_SILVER / "cbp_clean.parquet"
ACS_CLEAN = DATA_SILVER / "acs_clean.parquet"
CBP_INDUSTRY_CLEAN = DATA_SILVER / "cbp_industry_clean.parquet"   # 4-digit industries by county
SBA_CLEAN = DATA_SILVER / "sba_loans_clean.parquet"
ONET_CLEAN = DATA_SILVER / "onet_skills_clean.parquet"
PUMS_CLEAN = DATA_SILVER / "pums_workers_clean.parquet"
NAICS_TITLES_CLEAN = DATA_SILVER / "naics_titles_clean.parquet"

# ---------------------------------------------------------------------------
# 3b. GOLD FILE NAMES (final tables)
# ---------------------------------------------------------------------------
MASTER_FILE = DATA_GOLD / "master.parquet"            # all sources joined (made by join_data.py)
MODEL_TABLE = DATA_GOLD / "model_table.parquet"       # ready for ML (made by features.py)
PREDICTIONS_FILE = DATA_GOLD / "predictions.parquet"  # county success scores (made by predict.py)
INDUSTRY_CATALOG = DATA_GOLD / "industry_catalog.parquet"   # the "business ideas" (4-digit industries)
INDUSTRY_SKILLS = DATA_GOLD / "industry_skills.parquet"     # skill profile of each idea
MARKET_GAP = DATA_GOLD / "market_gap.parquet"               # expected vs real businesses, per county
COUNTY_CLUSTERS = DATA_GOLD / "county_clusters.parquet"     # groups of similar counties
SBA_TEST_PREDICTIONS = DATA_GOLD / "sba_test_predictions.parquet"  # risk model on the test years

# Saved models
SUCCESS_MODEL = MODELS_DIR / "best_model.joblib"      # county success (XGBoost regression)
RISK_MODEL = MODELS_DIR / "sba_risk_model.joblib"     # loan failure risk (XGBoost classifier)
GAP_MODEL = MODELS_DIR / "market_gap_model.joblib"    # expected number of businesses (XGBoost Poisson)
MODEL_METRICS = MODELS_DIR / "model_metrics.json"     # the test scores of the new models

# ---------------------------------------------------------------------------
# 3c. BUSINESS IDEAS = 4-digit NAICS industries
# ---------------------------------------------------------------------------
# A 2-digit sector ("Retail") is too big to be a business idea.
# A 4-digit industry is a real idea: 7225 = Restaurants, 8121 = Personal care (hair, nails),
# 6244 = Child day care, 8111 = Car repair. I keep an industry as an "idea" only if the SBA
# backed enough loans for it (so I have real data about small businesses in it).
MIN_LOANS_PER_IDEA = 300
# Sectors that are not good for a first small business (big companies or the government).
EXCLUDED_IDEA_SECTORS = ["22", "55", "92", "99"]   # utilities, holding companies, government, unknown

# ---------------------------------------------------------------------------
# 4. MISSING-VALUE CODES
# ---------------------------------------------------------------------------
# The Census writes "D" when a number is hidden for privacy,
# and "N" when a number is not available. We read both as null (empty).
CENSUS_NULL_CODES = ["D", "N"]

# ---------------------------------------------------------------------------
# 5. MODEL SETTINGS
# ---------------------------------------------------------------------------
# A single year of business data is noisy, so I average these years.
# 2019 to 2023 matches the ACS 5-year period (2019-2023).
TARGET_YEARS = [2019, 2020, 2021, 2022, 2023]

# A county needs at least this many businesses (average) in an industry.
# Small counties have jumpy rates (1 closing out of 5 businesses = 20%).
MIN_ESTABS = 20

# A county needs at least this many years with a real closing rate.
MIN_YEARS_WITH_DATA = 3

# Random seed: gives the same ML results every time I run the code
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# 5b. CHATBOT SETTINGS
# ---------------------------------------------------------------------------
# Which Claude model answers the questions.
# claude-opus-5-5   = strongest (default). About $4 / $20 per 1 million tokens (input / output).
# claude-sonnet-5-5 = cheaper, about half the price. Good for a public app.
# claude-haiku-5-5  = cheapest, about 1/40 of the price. Fast, fine for simple lookups.
# To change it, only change the text below. (Test the answers again after a change.)
CHAT_MODEL = "claude-opus-5-5"

# If the model refuses a question for safety reasons, the API can retry it on a backup model.
# (Keep True for Opus 5.5. If you change CHAT_MODEL to Haiku, set it to False.)
CHAT_USE_FALLBACKS = True

# Protection for my wallet: every question costs money, so I limit the chat.
CHAT_MAX_QUESTION_CHARS = 500      # longest question allowed
CHAT_MAX_QUESTIONS_PER_SESSION = 25  # most questions one visitor can ask
CHAT_MAX_TOOL_ROUNDS = 6           # most data lookups for one question (stops endless loops)

# ---------------------------------------------------------------------------
# 6. INDUSTRY NAMES (NAICS sectors used by BDS)
# ---------------------------------------------------------------------------
SECTOR_NAMES = {
    "11": "Agriculture",
    "21": "Mining",
    "22": "Utilities",
    "23": "Construction",
    "31-33": "Manufacturing",
    "42": "Wholesale",
    "44-45": "Retail",
    "48-49": "Transportation",
    "51": "Information",
    "52": "Finance/Insurance",
    "53": "Real Estate",
    "54": "Professional Services",
    "55": "Mgmt of Companies",
    "56": "Admin/Support",
    "61": "Education",
    "62": "Health Care",
    "71": "Arts/Entertainment",
    "72": "Food & Lodging",
    "81": "Other Services",
}

# CBP writes only the FIRST number of a sector range (31----, 44----, 48----).
# BDS writes the full range (31-33, 44-45, 48-49). This maps CBP -> BDS.
# Sector 99 in CBP means "not classified", so we skip it.
CBP_TO_BDS_SECTOR = {
    "11": "11", "21": "21", "22": "22", "23": "23", "31": "31-33",
    "42": "42", "44": "44-45", "48": "48-49", "51": "51", "52": "52",
    "53": "53", "54": "54", "55": "55", "56": "56", "61": "61",
    "62": "62", "71": "71", "72": "72", "81": "81",
}

# ---------------------------------------------------------------------------
# 7. STATES: postal code <-> Census code <-> name  (SBA uses "ID", the Census uses "16")
# ---------------------------------------------------------------------------
STATES = {
    "AL": ("01", "Alabama"), "AK": ("02", "Alaska"), "AZ": ("04", "Arizona"), "AR": ("05", "Arkansas"),
    "CA": ("06", "California"), "CO": ("08", "Colorado"), "CT": ("09", "Connecticut"),
    "DE": ("10", "Delaware"), "DC": ("11", "District of Columbia"), "FL": ("12", "Florida"),
    "GA": ("13", "Georgia"), "HI": ("15", "Hawaii"), "ID": ("16", "Idaho"), "IL": ("17", "Illinois"),
    "IN": ("18", "Indiana"), "IA": ("19", "Iowa"), "KS": ("20", "Kansas"), "KY": ("21", "Kentucky"),
    "LA": ("22", "Louisiana"), "ME": ("23", "Maine"), "MD": ("24", "Maryland"),
    "MA": ("25", "Massachusetts"), "MI": ("26", "Michigan"), "MN": ("27", "Minnesota"),
    "MS": ("28", "Mississippi"), "MO": ("29", "Missouri"), "MT": ("30", "Montana"),
    "NE": ("31", "Nebraska"), "NV": ("32", "Nevada"), "NH": ("33", "New Hampshire"),
    "NJ": ("34", "New Jersey"), "NM": ("35", "New Mexico"), "NY": ("36", "New York"),
    "NC": ("37", "North Carolina"), "ND": ("38", "North Dakota"), "OH": ("39", "Ohio"),
    "OK": ("40", "Oklahoma"), "OR": ("41", "Oregon"), "PA": ("42", "Pennsylvania"),
    "RI": ("44", "Rhode Island"), "SC": ("45", "South Carolina"), "SD": ("46", "South Dakota"),
    "TN": ("47", "Tennessee"), "TX": ("48", "Texas"), "UT": ("49", "Utah"), "VT": ("50", "Vermont"),
    "VA": ("51", "Virginia"), "WA": ("53", "Washington"), "WV": ("54", "West Virginia"),
    "WI": ("55", "Wisconsin"), "WY": ("56", "Wyoming"), "PR": ("72", "Puerto Rico"),
    "GU": ("66", "Guam"), "VI": ("78", "U.S. Virgin Islands"), "AS": ("60", "American Samoa"),
    "MP": ("69", "Northern Mariana Islands"),
}


def sector_of(naics2):
    """2-digit NAICS -> my sector code. 31, 32, 33 -> '31-33'; 44, 45 -> '44-45'; 48, 49 -> '48-49'."""
    for joined in ("31-33", "44-45", "48-49"):
        low, high = joined.split("-")
        if low <= naics2 <= high:
            return joined
    return naics2
