"""
build_deploy.py - STEP 12: make a small, self-contained copy of the app, ready to put online.

Why a separate folder?
    My project has 600+ MB of raw data (bronze). The online app does NOT need it. The app only
    reads the GOLD layer (the DuckDB warehouse + one parquet file) and the risk model.

What goes into deploy/:
    app.py                                 the web app
    src/ (6 files)                         the code the app imports (engine, chatbot, settings ...)
    data/gold/warehouse.duckdb             the star schema warehouse (made by warehouse.py)
    data/gold/predictions.parquet          county success scores (made by predict.py)
    models/sba_risk_model.joblib           the loan risk model (for LIVE predictions)
    requirements.txt                       exact package versions I tested
    Dockerfile, .dockerignore, README.md   for Hugging Face Spaces (Docker)

What is NEVER copied: the .env file (my secret keys), the bronze/silver data.

How to run (after the pipeline):
    python src/build_deploy.py        (or: python src/pipeline.py --deploy)
Then follow docs/deploy_steps.md.
"""
import shutil

from config import PREDICTIONS_FILE, PROJECT_ROOT, RISK_MODEL, WAREHOUSE_DB

DEPLOY = PROJECT_ROOT / "deploy"

# The src files the app needs (and only those)
APP_SOURCE_FILES = ["config.py", "chatbot.py", "idea_engine.py", "skill_match.py", "train_risk_model.py"]

REQUIREMENTS = """\
# Exact versions I tested. The model file needs the SAME scikit-learn and xgboost versions.
# (The Claude package is NOT here: the free assistant does not need it.)
shiny==1.9.0
shinychat==0.7.2
starlette==0.48.0
uvicorn==0.40.0
polars==1.36.1
pandas==2.2.3
pyarrow==23.0.0
numpy==2.4.0
matplotlib==3.10.8
python-dotenv==1.2.1
duckdb==2.0.1
scikit-learn==1.8.0
xgboost==3.2.0
joblib==1.5.3
"""

DOCKERFILE = """\
# Recipe to run the app on a server (used by Hugging Face Spaces).
FROM python:3.12-slim

# Hugging Face runs the app as user number 1000. I make that user, so the app never
# runs as the all-powerful "root" user (safer).
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \\
    PATH=/home/user/.local/bin:$PATH \\
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /home/user/app

# Install the packages first (Docker keeps this step in memory, so rebuilds are fast)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then copy the app
COPY --chown=user . .

# Hugging Face expects the app on port 7860
EXPOSE 7860
CMD ["shiny", "run", "app.py", "--host", "0.0.0.0", "--port", "7860"]
"""

DOCKERIGNORE = """\
.env
__pycache__/
*.pyc
"""

README = """\
---
title: Business Idea and Location Finder
emoji: 📍
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Find a business idea that fits your skills, and where to open it
---

# Business Idea & Location Finder

For people who want to start a business but have no specific passion.
Rate your skills and your money plan; get the business ideas that fit you, with a LIVE
loan-risk prediction, the market gap in your state or county, and growth.

- **Data (7 public sources):** SBA 7(a) loans (479,000 loans, 2010-2019), Census CBP, BDS, ACS,
  ACS PUMS (1.5 million workers), O*NET skills, BLS QCEW.
- **Models:** XGBoost loan-risk classifier (tested on later years it never saw), XGBoost Poisson
  market-gap model, skill-match recommender (cosine similarity), k-means county groups, XGBoost
  county success model with SHAP.
- **Honest limits:** related, not cause. The models are a starting point for research, not a promise.

Made by Fabrice Andre, BYU-Idaho, Data Science senior project.
"""


def main():
    print("STEP 12: Building the deploy folder")
    needed = [WAREHOUSE_DB, PREDICTIONS_FILE, RISK_MODEL]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        raise SystemExit(f"Missing {missing}. Run src/pipeline.py first.")

    # Start clean, so old files never stay behind
    if DEPLOY.exists():
        shutil.rmtree(DEPLOY)
    for folder in ("src", "data/gold", "models"):
        (DEPLOY / folder).mkdir(parents=True)

    shutil.copy(PROJECT_ROOT / "app" / "app.py", DEPLOY / "app.py")
    for name in APP_SOURCE_FILES:
        shutil.copy(PROJECT_ROOT / "src" / name, DEPLOY / "src" / name)
    shutil.copy(WAREHOUSE_DB, DEPLOY / "data" / "gold" / WAREHOUSE_DB.name)
    shutil.copy(PREDICTIONS_FILE, DEPLOY / "data" / "gold" / PREDICTIONS_FILE.name)
    shutil.copy(RISK_MODEL, DEPLOY / "models" / RISK_MODEL.name)

    (DEPLOY / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (DEPLOY / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (DEPLOY / ".dockerignore").write_text(DOCKERIGNORE, encoding="utf-8")
    (DEPLOY / "README.md").write_text(README, encoding="utf-8")

    total = sum(f.stat().st_size for f in DEPLOY.rglob("*") if f.is_file())
    print(f"  Made {DEPLOY} ({total / 1e6:.1f} MB)")
    for file in sorted(DEPLOY.rglob("*")):
        if file.is_file():
            print(f"    {file.relative_to(DEPLOY)}")
    print("Done.")


if __name__ == "__main__":
    main()
