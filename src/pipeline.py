"""
pipeline.py - run the WHOLE project with ONE command (orchestrated with Prefect).

WHAT IS ORCHESTRATION?
    My project has 15+ steps that must run in the right ORDER (you can't train before you clean).
    An orchestrator (Prefect, Airflow, Dagster ...) runs them for me and gives:
        - ORDER:     each step waits for the steps it needs (a "DAG" = a graph of steps)
        - RETRIES:   internet downloads are tried again if they fail for a moment
        - PARALLEL:  steps that do not need each other run AT THE SAME TIME
        - LOGS:      every step's time, status and output are saved
        - STOP ON BAD DATA: if a quality check fails, nothing after it runs

THE DAG (the order of the steps)

    ingest -> clean -> [quality: silver] -> join -> features -> train success model -> predict
                                                  \\
                                                   -> catalog -> +-> skill match --+   (parallel)
                                                                 +-> market gap ---+
                                                                 +-> loan risk ----+
                                                                 +-> clusters -----+
                                            -> [quality: gold] -> warehouse -> deploy folder

How to run (from the project folder):
    python src/pipeline.py                 # everything (downloads only new files)
    python src/pipeline.py --skip-ingest   # no internet: start from the bronze files I have
    python src/pipeline.py --deploy        # also rebuild the deploy/ folder at the end

To see the runs in Prefect's web dashboard:
    prefect server start      (then open http://127.0.0.1:4200)
"""
import argparse
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so "import ingest" works from anywhere

import build_catalog
import build_deploy
import clean_data
import clean_new_sources
import cluster_counties
import features
import gap_model
import ingest
import join_data
import predict
import quality
import skill_match
import train_models
import train_risk_model
import warehouse
from meta_db import log_step

try:
    from prefect import flow, task
    PREFECT = True
except ImportError:            # The pipeline still works without Prefect (plain Python).
    PREFECT = False

    def task(*args, **kwargs):
        return (lambda f: f) if not args or not callable(args[0]) else args[0]

    def flow(*args, **kwargs):
        return (lambda f: f) if not args or not callable(args[0]) else args[0]

RUN_ID = uuid.uuid4().hex[:8]   # one ID for this run, so all its steps can be found together


def timed(step_name, function):
    """Run one step, measure the time, and write the result in the pipeline_runs table."""
    start = time.perf_counter()
    try:
        function()
    except Exception as error:
        log_step(RUN_ID, step_name, "failed", time.perf_counter() - start, message=repr(error))
        raise
    log_step(RUN_ID, step_name, "success", time.perf_counter() - start)


# ---------------------------------------------------------------------------
# TASKS (one task = one step of the DAG)
# ---------------------------------------------------------------------------
@task(name="ingest (bronze)", retries=2, retry_delay_seconds=30)
def t_ingest():
    timed("ingest", ingest.main)


@task(name="clean (silver)")
def t_clean():
    timed("clean: census + bls", clean_data.main)
    timed("clean: sba + o*net + pums + naics", clean_new_sources.main)


@task(name="quality checks")
def t_quality(layer):
    names = [name for lay, name, *_ in quality.TABLES if lay == layer]
    timed(f"quality: {layer}", lambda: quality.check_files(names))


@task(name="join + features")
def t_join_features():
    timed("join", join_data.main)
    timed("features", features.main)


@task(name="success model + predictions")
def t_success_model():
    timed("train success model", train_models.main)
    timed("predict + SHAP", predict.main)


@task(name="idea catalog")
def t_catalog():
    timed("idea catalog", build_catalog.main)


@task(name="skill match")
def t_skills():
    timed("skill match", skill_match.main)


@task(name="market gap model")
def t_gap():
    timed("market gap model", gap_model.main)


@task(name="loan risk model")
def t_risk():
    timed("loan risk model", train_risk_model.main)


@task(name="county clusters")
def t_clusters():
    timed("county clusters", cluster_counties.main)


@task(name="warehouse (gold)")
def t_warehouse():
    timed("warehouse", warehouse.main)


@task(name="deploy folder")
def t_deploy():
    timed("deploy folder", build_deploy.main)


# ---------------------------------------------------------------------------
# THE FLOW (the whole DAG)
# ---------------------------------------------------------------------------
@flow(name="business-idea-pipeline", log_prints=True)
def run_pipeline(skip_ingest=False, deploy=False):
    print(f"Pipeline run {RUN_ID} (Prefect: {'on' if PREFECT else 'off'})")
    start = time.perf_counter()
    if not skip_ingest:
        t_ingest()
    t_clean()
    t_quality("silver")          # STOP here if the clean data is bad
    t_join_features()
    t_success_model()
    t_catalog()

    # These two do not need each other -> run them AT THE SAME TIME (parallel).
    if PREFECT:
        futures = [t_skills.submit(), t_gap.submit()]
        for future in futures:
            future.result()      # wait for both (and raise the error if one failed)
    else:
        t_skills()
        t_gap()
    t_risk()
    t_clusters()

    t_quality("gold")            # STOP here if a final table is bad
    t_warehouse()
    if deploy:
        t_deploy()
    log_step(RUN_ID, "WHOLE PIPELINE", "success", time.perf_counter() - start)
    print(f"Pipeline finished in {(time.perf_counter() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the whole data + ML pipeline.")
    parser.add_argument("--skip-ingest", action="store_true", help="do not download (use bronze files)")
    parser.add_argument("--deploy", action="store_true", help="also rebuild the deploy/ folder")
    args = parser.parse_args()
    run_pipeline(skip_ingest=args.skip_ingest, deploy=args.deploy)
