# %% [markdown]
# # Senior Project demo: Where should I open my business?
# Click **Run Cell** above each `# %%` line (or Shift+Enter). Run from top to bottom.
# Each plot is also saved in `reports/figures/`.

# %% Cell 1: Load BDS (business data) for the latest year
import json
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

# Resolve paths from the project root so this works whether it is run from
# the project folder or directly from an IDE.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "bronze"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(200)
pl.Config.set_tbl_formatting("ASCII_FULL")

YEAR = 2023  # latest year in BDS

# "D" = hidden for privacy, "N" = not available -> null
bds = pl.read_csv(
    DATA_DIR / "bds2023_st_cty_sec.csv",
    schema_overrides={"st": pl.Utf8, "cty": pl.Utf8, "sector": pl.Utf8},
    null_values=["D", "N"],
)
bds = bds.with_columns((pl.col("st") + pl.col("cty")).alias("county_fips"))
bds_year = bds.filter(pl.col("year") == YEAR)

# Names for the 19 industry sectors
sector_names = {
    "11": "Agriculture", "21": "Mining", "22": "Utilities", "23": "Construction",
    "31-33": "Manufacturing", "42": "Wholesale", "44-45": "Retail",
    "48-49": "Transportation", "51": "Information", "52": "Finance/Insurance",
    "53": "Real Estate", "54": "Professional Services", "55": "Mgmt of Companies",
    "56": "Admin/Support", "61": "Education", "62": "Health Care",
    "71": "Arts/Entertainment", "72": "Food & Lodging", "81": "Other Services",
}
bds_year = bds_year.with_columns(
    pl.col("sector").replace_strict(sector_names, default=None).alias("sector_name")
)
print(f"Year {YEAR}: {bds_year.height:,} rows (county x sector)")

# %% Cell 2: Load ACS (income, population) and join it to BDS
with open(DATA_DIR / "acs5_2023_county.json", encoding="utf-8") as f:
    raw = json.load(f)

acs = pl.DataFrame(raw[1:], schema=raw[0], orient="row")
acs = acs.with_columns(
    (pl.col("state") + pl.col("county")).alias("county_fips"),
    pl.col("B19013_001E").cast(pl.Float64).alias("median_income"),
    pl.col("B01003_001E").cast(pl.Float64).alias("population"),
).select("county_fips", "NAME", "median_income", "population")

# Negative codes like -666666666 mean "no data" -> null
acs = acs.with_columns(
    pl.when(pl.col("median_income") < 0).then(None).otherwise(pl.col("median_income")).alias("median_income")
)

joined = bds_year.join(acs, on="county_fips", how="inner")
print(f"After join: {joined.height:,} rows, {joined['county_fips'].n_unique():,} counties")
print(joined.select("county_fips", "NAME", "sector_name", "estabs", "estabs_exit_rate",
                    "net_job_creation_rate", "median_income", "population").head(6))

# %% Cell 3: PLOT 1 - Data cleaning story: how much data is hidden?
cols = ["firms", "estabs", "emp", "estabs_entry_rate", "estabs_exit_rate",
        "job_creation_rate", "net_job_creation_rate"]
missing = [round(bds_year[c].null_count() / bds_year.height * 100, 1) for c in cols]

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(cols[::-1], missing[::-1], color="#c0392b")
ax.set_xlabel("Percent missing (%)")
ax.set_title(f"Plot 1: Census hides small numbers for privacy (BDS, {YEAR})")
for i, v in enumerate(missing[::-1]):
    ax.text(v + 0.3, i, f"{v}%", va="center")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "01_missing_values.png", dpi=150)
plt.show(block=False)
plt.close(fig)

# %% Cell 4: PLOT 2 - Which industries close the most?
# Use counties with at least 20 establishments so the rates are not noisy
big = joined.filter(pl.col("estabs") >= 20).drop_nulls("estabs_exit_rate")
by_sector = (
    big.group_by("sector_name")
    .agg(pl.col("estabs_exit_rate").median().alias("median_exit_rate"),
         pl.col("net_job_creation_rate").median().alias("median_net_jobs"),
         pl.len().alias("n_counties"))
    .sort("median_exit_rate")
)

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(by_sector["sector_name"], by_sector["median_exit_rate"], color="#2874a6")
ax.set_xlabel("Median % of businesses that closed in the year (lower is better)")
ax.set_title(f"Plot 2: Closing rate by industry (counties with 20+ businesses, {YEAR})")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "02_exit_rate_by_sector.png", dpi=150)
plt.show(block=False)
plt.close(fig)

# %% Cell 5: PLOT 3 - Growth vs closing, by industry
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(by_sector["median_exit_rate"], by_sector["median_net_jobs"], s=70, color="#117a65")
for row in by_sector.iter_rows(named=True):
    ax.annotate(row["sector_name"], (row["median_exit_rate"], row["median_net_jobs"]),
                fontsize=8, xytext=(4, 3), textcoords="offset points")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("Median closing rate (%)  <- lower is better")
ax.set_ylabel("Median net job growth (%)  <- higher is better")
ax.set_title(f"Plot 3: Best industries are top-left ({YEAR})")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "03_growth_vs_exit.png", dpi=150)
plt.show(block=False)
plt.close(fig)

# %% Cell 6: PLOT 4 - Does county income relate to closing? (Food & Lodging)
food = (
    joined.filter((pl.col("sector") == "72") & (pl.col("estabs") >= 20))
    .drop_nulls(["estabs_exit_rate", "median_income"])
)

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(food["median_income"] / 1000, food["estabs_exit_rate"], s=12, alpha=0.4, color="#7d3c98")
ax.set_xlabel("Median household income ($ thousands)")
ax.set_ylabel("Closing rate (%)")
ax.set_title(f"Plot 4: Income vs closing rate, Food & Lodging ({len(food):,} counties, {YEAR})")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "04_income_vs_exit_food.png", dpi=150)
plt.show(block=False)
plt.close(fig)

corr = food.select(pl.corr("median_income", "estabs_exit_rate")).item()
print(f"Correlation (income vs closing rate): {corr:.2f}")
print("Remember: this shows a relation, not a cause.")

# %%
