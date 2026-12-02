"""
eda.py - EXPLORATORY DATA ANALYSIS of the new sources (SBA loans, market counts, skills).

(The first EDA plots, for BDS, are made by demo_plots.py: figures 01 to 04.)

This file saves 4 more figures in reports/figures/:
    05_failure_by_business_age.png   are startups riskier than existing businesses?
    06_failure_by_loan_size.png      do bigger loans fail more or less?
    07_failure_by_year.png           does the year (the economy) change the failure rate?
    08_ideas_risk_vs_owners.png      each idea: failure rate vs % of self-employed owners

How to run (after the pipeline):
    python src/eda.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from config import FIGURES_DIR, INDUSTRY_CATALOG, INDUSTRY_SKILLS, SBA_CLEAN

BLUE = "#2874a6"


def bar(table, x, y, title, xlabel, file_name, rotate=0):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(table[x].cast(pl.Utf8).to_list(), (table[y] * 100).to_list(), color=BLUE)
    ax.set_ylabel("% not paid back within 7 years")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=rotate, labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / file_name, dpi=120)
    plt.close(fig)
    print(f"  saved {file_name}")


def main():
    print("EDA: new sources")
    loans = pl.read_parquet(SBA_CLEAN)

    by_age = loans.group_by("business_age").agg(pl.col("failed").mean(), pl.len()).sort("failed")
    print(by_age)
    bar(by_age, "business_age", "failed", "Failure rate by business age", "", "05_failure_by_business_age.png", 15)

    # Loan size in 6 groups (quantiles), so each group has about the same number of loans
    sized = loans.with_columns(pl.col("loan_amount").qcut(6, labels=[
        "smallest", "small", "medium-", "medium+", "big", "biggest"]).alias("size_group"))
    by_size = sized.group_by("size_group").agg(pl.col("failed").mean(), pl.col("loan_amount").median()) \
        .sort("loan_amount")
    print(by_size)
    bar(by_size, "size_group", "failed", "Failure rate by loan size (6 equal groups)", "loan size",
        "06_failure_by_loan_size.png")

    by_year = loans.group_by("approval_fy").agg(pl.col("failed").mean()).sort("approval_fy")
    bar(by_year, "approval_fy", "failed", "Failure rate by approval year", "fiscal year", "07_failure_by_year.png")

    ideas = pl.read_parquet(INDUSTRY_CATALOG).join(
        pl.read_parquet(INDUSTRY_SKILLS).select("naics4", "self_employed_share"), on="naics4")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(ideas["self_employed_share"] * 100, ideas["failure_rate"] * 100,
               s=ideas["loans"] / 150, alpha=0.5, color=BLUE)
    for row in ideas.sort("loans", descending=True).head(6).iter_rows(named=True):
        ax.annotate(row["title"][:22], (row["self_employed_share"] * 100, row["failure_rate"] * 100), fontsize=7)
    ax.set_xlabel("% of workers who are self-employed owners")
    ax.set_ylabel("% of SBA loans not paid back (7 years)")
    ax.set_title("169 business ideas (dot size = number of loans)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_ideas_risk_vs_owners.png", dpi=120)
    plt.close(fig)
    print("  saved 08_ideas_risk_vs_owners.png")
    print("Done.")


if __name__ == "__main__":
    main()
