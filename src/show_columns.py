# %% [markdown]
# # BDS columns for my project
# In VS Code, click **Run Cell** above each `# %%` line (or press Shift+Enter).
# Run the cells in order, from top to bottom.
# You can also run the whole file: `python src/show_columns.py`

# %% Cell 1: Load the data
import polars as pl

# Plain borders so tables print well on Windows
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(200)
pl.Config.set_tbl_rows(25)
pl.Config.set_tbl_formatting("ASCII_FULL")

# "D" = hidden for privacy, "N" = not available. Read both as null.
# Keep the codes as text so 01001 does not become 1001.
bds = pl.read_csv(
    "data/raw/bds2023_st_cty_sec.csv",
    schema_overrides={"st": pl.Utf8, "cty": pl.Utf8, "sector": pl.Utf8},
    null_values=["D", "N"],
)

# Make the 5-character county code
bds = bds.with_columns((pl.col("st") + pl.col("cty")).alias("county_fips"))

# The columns I need, in groups
keys = ["county_fips", "st", "cty", "sector", "year"]
size = ["firms", "estabs", "emp"]
success = [
    "estabs_entry_rate",
    "estabs_exit_rate",
    "job_creation_rate",
    "job_destruction_rate",
    "net_job_creation_rate",
]


def describe(cols):
    """Table with column name, type and percent missing."""
    return pl.DataFrame(
        {
            "column": cols,
            "type": [str(bds.schema[c]) for c in cols],
            "pct_missing": [round(bds[c].null_count() / bds.height * 100, 1) for c in cols],
        }
    )


print("Loaded.")

# %% Cell 2: How big is the table?
print(f"Rows: {bds.height:,}")
print(f"Columns in the file: {bds.width}")
print(f"Years: {bds['year'].min()} to {bds['year'].max()}")
print(f"Counties: {bds['county_fips'].n_unique():,}")
print(f"Sectors: {bds['sector'].n_unique()}")

# %% Cell 3: KEYS (to find and join rows)
print(describe(keys))

# %% Cell 4: SIZE (how big is the industry in the county)
print(describe(size))

# %% Cell 5: SUCCESS (what I want to predict)
print(describe(success))

# %% Cell 6: A few real rows (year 2022)
print(bds.filter(pl.col("year") == 2022).select(keys + size + success).head(8))
