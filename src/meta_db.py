"""
meta_db.py - the pipeline's NOTEBOOK. It writes down everything the pipeline does.

Why this matters (data engineering):
    A real data pipeline must answer 3 questions at any time:
        1. WHAT data do I have, and WHEN did it arrive?        -> table load_log
        2. Is the data GOOD? Which checks passed or failed?     -> table dq_results
        3. Did the last run WORK? How long did each step take? -> table pipeline_runs
    Without these records, nobody can trust the numbers in the app.

Where: data/meta/pipeline_meta.duckdb  (DuckDB = a small SQL database in ONE file, no server)

Other files use it like this:
    from meta_db import log_load, log_check, log_step
"""
import hashlib
import json
from datetime import datetime, timezone

import duckdb

from config import META_DB

# The 3 tables. "IF NOT EXISTS" = make the table only the first time.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS load_log (
    source      VARCHAR,     -- which data source (SBA, BDS, PUMS ...)
    file_name   VARCHAR,     -- the file in data/bronze/
    url         VARCHAR,     -- where it came from
    version     VARCHAR,     -- the data date, when the source gives one (SBA: 2026-09-30)
    bytes       BIGINT,      -- file size
    sha256      VARCHAR,     -- a "fingerprint" of the file. Same fingerprint = same file.
    action      VARCHAR,     -- downloaded / already_had / new_version
    loaded_at   TIMESTAMP
);
CREATE TABLE IF NOT EXISTS dq_results (
    run_at      TIMESTAMP,
    layer       VARCHAR,     -- silver or gold
    table_name  VARCHAR,
    check_name  VARCHAR,
    passed      BOOLEAN,
    rows_checked BIGINT,
    failed_rows BIGINT,
    details     VARCHAR
);
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id      VARCHAR,
    step        VARCHAR,
    status      VARCHAR,     -- success / failed
    seconds     DOUBLE,
    rows_out    BIGINT,
    message     VARCHAR,
    finished_at TIMESTAMP
);
"""


def now():
    """The time right now (UTC, so the time zone never confuses the records)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def connect():
    """Open the meta database and make the tables if they are not there yet."""
    con = duckdb.connect(str(META_DB))
    con.execute(SCHEMA_SQL)
    return con


def file_sha256(path, chunk_size=1024 * 1024):
    """
    Make the SHA-256 fingerprint of a file (read 1 MB at a time, so big files are OK).
    If even ONE byte changes, the fingerprint is totally different.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for piece in iter(lambda: file.read(chunk_size), b""):
            digest.update(piece)
    return digest.hexdigest()


def last_load(source, file_name):
    """The last record for this file, or None if it was never loaded."""
    with connect() as con:
        row = con.execute(
            "SELECT sha256, version, loaded_at FROM load_log "
            "WHERE source = ? AND file_name = ? ORDER BY loaded_at DESC LIMIT 1",
            [source, file_name],
        ).fetchone()
    return row


def log_load(source, path, url, action, version=None):
    """Write one line in load_log for a bronze file."""
    with connect() as con:
        con.execute(
            "INSERT INTO load_log VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [source, path.name, url, version, path.stat().st_size, file_sha256(path), action, now()],
        )


def log_check(layer, table_name, check_name, passed, rows_checked, failed_rows=0, details=""):
    """Write one data quality check result."""
    with connect() as con:
        con.execute(
            "INSERT INTO dq_results VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [now(), layer, table_name, check_name, bool(passed), int(rows_checked), int(failed_rows),
             str(details)[:2000]],
        )


def log_step(run_id, step, status, seconds, rows_out=None, message=""):
    """Write one pipeline step result (used by pipeline.py)."""
    with connect() as con:
        con.execute(
            "INSERT INTO pipeline_runs VALUES (?, ?, ?, ?, ?, ?, ?)",
            [run_id, step, status, float(seconds), rows_out, str(message)[:2000], now()],
        )


def save_json(path, data):
    """Small helper: save a dict as a pretty JSON file (used for model scores)."""
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
