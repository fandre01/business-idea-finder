"""
load_data.py - STEP 2: read each raw file into a Polars table.

This file ONLY reads. It does not clean anything.
(Cleaning is done in clean_data.py.)

Two important rules when reading:
    1. FIPS codes and sector codes are read as TEXT. If they become numbers,
       "01001" turns into 1001 and the joins break.
    2. The Census codes "D" and "N" are read as null (empty).

How to use it from another file:
    from load_data import load_bds
    bds = load_bds()
"""
import io
import json
import zipfile

import polars as pl

from config import ACS_FILE, BDS_FILE, CBP_FILE, CENSUS_NULL_CODES, QCEW_DIR


def load_bds():
    """Read the BDS file: one row = one county + one industry + one year."""
    return pl.read_csv(
        BDS_FILE,
        schema_overrides={"st": pl.Utf8, "cty": pl.Utf8, "sector": pl.Utf8},
        null_values=CENSUS_NULL_CODES,
    )


def load_cbp():
    """Read the CBP file. It is a .txt file inside a zip file."""
    with zipfile.ZipFile(CBP_FILE) as zip_file:
        # Find the one data file inside the zip, and read its bytes
        data_name = [name for name in zip_file.namelist() if name.endswith(".txt")][0]
        data_bytes = zip_file.read(data_name)

    return pl.read_csv(
        io.BytesIO(data_bytes),
        # Only the columns I need (the file has 23 columns)
        columns=["fipstate", "fipscty", "naics", "emp", "ap", "est"],
        schema_overrides={"fipstate": pl.Utf8, "fipscty": pl.Utf8, "naics": pl.Utf8},
        null_values=CENSUS_NULL_CODES,
    )


def load_acs():
    """Read the ACS file. The JSON is a list of rows; the first row has the column names."""
    with open(ACS_FILE, encoding="utf-8") as file:
        rows = json.load(file)

    header, data = rows[0], rows[1:]
    # All values arrive as text, so we read everything as text for now.
    # clean_data.py changes the numbers to real numbers.
    return pl.DataFrame(data, schema=header, orient="row")


def load_qcew():
    """Read all the QCEW files (one per industry and quarter) and stack them into one table."""
    files = sorted(QCEW_DIR.glob("*.csv"))
    tables = [
        pl.read_csv(
            file,
            # Only the columns I need. Codes are TEXT (area_fips "01001" must keep its zero).
            columns=["area_fips", "own_code", "industry_code", "agglvl_code", "year", "qtr",
                     "disclosure_code", "qtrly_estabs", "month3_emplvl", "avg_wkly_wage"],
            schema_overrides={"area_fips": pl.Utf8, "own_code": pl.Utf8,
                              "industry_code": pl.Utf8, "agglvl_code": pl.Utf8,
                              "disclosure_code": pl.Utf8},
        )
        for file in files
    ]
    return pl.concat(tables)


if __name__ == "__main__":
    # Quick check: print the size of each table
    for name, loader in [("BDS", load_bds), ("CBP", load_cbp), ("ACS", load_acs), ("QCEW", load_qcew)]:
        table = loader()
        print(f"{name}: {table.height:,} rows x {table.width} columns")
