<!-- Short notes each week: what I did, what is blocked, what is next. -->

## 2026-12-02 - Big upgrade (teacher: "too simple")
**Did:**
- New goal: help a person with NO passion find a business IDEA (169 ideas), not only a county.
- Data engineering: bronze/silver/gold layers, incremental SBA ingest with a load log (SHA-256),
  pandera quality checks (they found 3 real data problems), DuckDB star schema with foreign keys,
  Prefect pipeline (one command), Docker + docker-compose, GitHub Actions CI.
- 4 new data sources: SBA 7(a) loans (479,000), ACS PUMS (1.55 million workers), O*NET skills, NAICS names.
- New models: loan risk (XGBoost classification, out-of-time test), market gap (XGBoost Poisson,
  out-of-fold by state), skill match (cosine recommender), county clusters (k-means).
- Found DATA LEAKAGE (loan length) and removed it: ROC-AUC 0.935 -> honest 0.65.
- New app: Idea Finder (live ML), Idea deep dive (SHAP + what-if), Models & pipeline tab.

**Blocked / notes:** BLS blocks scripts (used PUMS instead). Windows blocks the shap DLL (used
XGBoost's own SHAP). Docker Desktop was not running, so the images are not tested yet.

**Next:** start Docker Desktop and test `docker compose up --build`; make a GitHub repo and push;
put `deploy/` on Hugging Face Spaces; practice the demo.
