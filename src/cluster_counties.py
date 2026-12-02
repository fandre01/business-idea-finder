"""
cluster_counties.py - STEP 9e: group similar counties (UNSUPERVISED learning: k-means).

THE QUESTION
    "Which counties are LIKE my county?" There is no right answer to learn from (no target),
    so the computer finds the groups by itself. This is clustering.

HOW
    1. Take 8 facts per county (population, income, age, rent, home value, education,
       poverty, unemployment). Population, income, rent and home value use the log.
    2. STANDARDIZE them (z-scores). Without this, home value (in $100,000s) would win over
       age (in tens) only because its numbers are bigger.
    3. Try k = 3 to 8 groups. Pick the k with the best SILHOUETTE score
       (silhouette: how close each county is to its own group vs the next group; -1 to 1).
    4. Give each group a NAME from what makes it special (its biggest z-scores).

How to run:
    python src/cluster_counties.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import COUNTY_CLUSTERS, FIGURES_DIR, RANDOM_SEED
from gap_model import county_table
from train_risk_model import save_metrics

FEATURES = ["log_population", "log_median_income", "median_age", "log_median_rent",
            "log_median_home_value", "pct_bachelors_plus", "pct_below_poverty", "unemployment_rate"]

# Words to describe a group when a feature is very high (+) or very low (-)
WORDS = {
    "log_population": ("big population", "small population"),
    "log_median_income": ("high income", "low income"),
    "median_age": ("older people", "younger people"),
    "log_median_rent": ("high rent", "low rent"),
    "log_median_home_value": ("expensive homes", "cheap homes"),
    "pct_bachelors_plus": ("very educated", "less college"),
    "pct_below_poverty": ("more poverty", "little poverty"),
    "unemployment_rate": ("more unemployment", "low unemployment"),
}


def name_cluster(center):
    """Name = the 2 features that are most far from average (in z-score)."""
    order = np.argsort(-np.abs(center))[:2]
    return ", ".join(WORDS[FEATURES[i]][0 if center[i] > 0 else 1] for i in order).capitalize()


def main():
    print("STEP 9e: Clustering counties (k-means)")
    counties = county_table().drop_nulls(FEATURES)
    X = StandardScaler().fit_transform(counties.select(FEATURES).to_numpy())

    tried = {}
    for k in range(3, 9):
        labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED).fit_predict(X)
        tried[k] = silhouette_score(X, labels, random_state=RANDOM_SEED)
        print(f"  k={k}: silhouette {tried[k]:.3f}")
    # The best silhouette is often k=3 (few big groups). I want groups that are USEFUL for a
    # person, so I take the best k among 4 to 8 (more detail), and say so in decisions.md.
    best_k = max((k for k in tried if k >= 4), key=tried.get)
    model = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_SEED).fit(X)
    names = {i: name_cluster(c) for i, c in enumerate(model.cluster_centers_)}
    print(f"  Chosen k = {best_k}")

    result = counties.select("county_fips", "county_name", "state_name").with_columns(
        pl.Series("cluster", model.labels_.astype(np.int64)),
    ).with_columns(pl.col("cluster").replace_strict(names, return_dtype=pl.Utf8).alias("cluster_name"))
    result.write_parquet(COUNTY_CLUSTERS)

    for i, name in names.items():
        members = result.filter(pl.col("cluster") == i)
        print(f"    group {i}: {members.height:>4} counties  {name:<40} e.g. {members['county_name'][0]}")

    # Silhouette chart for the report
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(list(tried), list(tried.values()), marker="o")
    ax.axvline(best_k, color="grey", linestyle="--")
    ax.set_xlabel("number of groups (k)")
    ax.set_ylabel("silhouette")
    ax.set_title("Choosing k for county groups")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cluster_silhouette.png", dpi=120)
    plt.close(fig)

    save_metrics("county_clusters", {"k": best_k, "silhouette_by_k": {k: round(v, 4) for k, v in tried.items()},
                                     "names": names})
    print(f"  Saved {COUNTY_CLUSTERS.name}")
    print("Done.")


if __name__ == "__main__":
    main()
