"""
ingest.py - STEP 1: bring the raw data into the BRONZE layer (data/bronze/).

7 sources:
    1. BDS  (Census)  business openings, closings and jobs, by county and industry   ~275 MB
    2. CBP  (Census)  number of businesses by county, down to 6-digit industries       ~13 MB
    3. ACS  (Census API) income, population, rent, education ... by county             small
    4. QCEW (BLS)     newest jobs and wages, 2023 and 2025                              ~30 MB
    5. SBA 7(a) loans  546,000 real small-business loans, and if they failed            ~255 MB
    5b. NAICS names   official industry names (Census), like 7225 = "Restaurants"       small
    6. O*NET          skills that each job needs                                        ~6 MB
    7. ACS PUMS       real workers (no names): which jobs are inside each industry      51 files

DATA ENGINEERING IDEAS IN THIS FILE
    - IDEMPOTENT: running it 2 times gives the same result. Files I already have are skipped.
    - INCREMENTAL: the SBA puts a new file every 3 months. I read their web page, find the
      NEWEST file, and download it ONLY if it is new. Old versions are kept (max 2) for history.
    - LOAD LOG: every file gets a line in the load_log table (size, date, SHA-256 fingerprint).
    - RETRIES: internet calls can fail for a moment. I try again (3 times) before I give up.
    - OFFLINE SAFE: if the SBA page is down but I already have a file, I use my file.

How to run:
    python src/ingest.py
"""
import json
import os
import re
import time

import requests
from dotenv import load_dotenv

from config import (
    ACS_API_URL, ACS_FILE, ACS_VARIABLES, BDS_FILE, BDS_URL, CBP_FILE, CBP_URL,
    NAICS_TITLES_FILE, NAICS_TITLES_URL,
    ONET_DIR, ONET_SKILLS_FILE, ONET_SKILLS_URL, ONET_VERSION, PROJECT_ROOT, PUMS_API_URL, PUMS_DIR,
    PUMS_YEAR, QCEW_DIR, QCEW_END, QCEW_START, QCEW_URL, SBA_DIR, SBA_FILE_PATTERN,
    SBA_PAGE_URL, SECTOR_NAMES, STATE_CODES, USER_AGENT,
)
from meta_db import last_load, log_load

HEADERS = {"User-Agent": USER_AGENT}
KEEP_SBA_VERSIONS = 2   # keep the newest 2 SBA files (each is ~255 MB)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def get_with_retry(url, tries=3, **kwargs):
    """requests.get, but try again (wait 2, then 4 seconds) if the internet fails for a moment."""
    timeout = kwargs.pop("timeout", 120)
    for attempt in range(1, tries + 1):
        try:
            response = requests.get(url, headers=HEADERS, timeout=timeout, **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            if attempt == tries:
                raise
            wait = 2 ** attempt
            print(f"    Try {attempt} failed ({error.__class__.__name__}). Trying again in {wait}s ...")
            time.sleep(wait)


def remember(source, path, url, version=None):
    """If this file is not in the load log yet (made before the log existed), add it."""
    if last_load(source, path.name) is None:
        log_load(source, path, url, action="already_had", version=version)


def download_file(source, url, destination, version=None, action="downloaded"):
    """Download one big file in 1 MB pieces. Skip it if I already have it."""
    if destination.exists():
        print(f"  {source}: already have {destination.name}. Skipping.")
        remember(source, destination, url, version)
        return False

    print(f"  {source}: downloading {destination.name} ...")
    temporary = destination.with_suffix(destination.suffix + ".part")
    # I write to a ".part" file first. If the download breaks in the middle, I never
    # keep a broken file with the real name (that would look "already downloaded" next time).
    with requests.get(url, headers=HEADERS, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(temporary, "wb") as file:
            for piece in response.iter_content(chunk_size=1024 * 1024):
                file.write(piece)
    temporary.replace(destination)
    log_load(source, destination, url, action=action, version=version)
    print(f"  {source}: saved {destination.name} ({destination.stat().st_size / 1e6:.1f} MB)")
    return True


# ---------------------------------------------------------------------------
# The sources
# ---------------------------------------------------------------------------
def ingest_census_files():
    """BDS, CBP and the NAICS names: fixed files from the Census website."""
    download_file("BDS", BDS_URL, BDS_FILE)
    download_file("CBP", CBP_URL, CBP_FILE)
    download_file("NAICS", NAICS_TITLES_URL, NAICS_TITLES_FILE, version="2022")


def census_key():
    """Read my free Census key from the .env file. The key is never written in the code."""
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.getenv("CENSUS_API_KEY")
    if not key:
        raise RuntimeError("No CENSUS_API_KEY found. Put it in the .env file.")
    return key


def ingest_acs():
    """ACS county data from the Census API."""
    if ACS_FILE.exists():
        print(f"  ACS: already have {ACS_FILE.name}. Skipping.")
        remember("ACS", ACS_FILE, ACS_API_URL)
        return
    params = {"get": ",".join(["NAME", *ACS_VARIABLES]), "for": "county:*", "in": "state:*",
              "key": census_key()}
    response = get_with_retry(ACS_API_URL, params=params)
    ACS_FILE.write_text(json.dumps(response.json()), encoding="utf-8")
    log_load("ACS", ACS_FILE, ACS_API_URL, action="downloaded")
    print(f"  ACS: saved {ACS_FILE.name}")


def ingest_qcew():
    """BLS QCEW: 19 industries x 2 quarters = 38 small files."""
    QCEW_DIR.mkdir(parents=True, exist_ok=True)
    new = 0
    for year, quarter in (QCEW_START, QCEW_END):
        for sector in SECTOR_NAMES:
            destination = QCEW_DIR / f"{year}_q{quarter}_{sector}.csv"
            # In the BLS link, a range like 31-33 is written 31_33
            link = QCEW_URL.format(year=year, quarter=quarter, code=sector.replace("-", "_"))
            if destination.exists():
                remember("QCEW", destination, link, version=f"{year}Q{quarter}")
                continue
            destination.write_bytes(get_with_retry(link).content)
            log_load("QCEW", destination, link, action="downloaded", version=f"{year}Q{quarter}")
            new += 1
            time.sleep(0.5)   # be polite to the BLS server
    print(f"  QCEW: {new} new files, {len(list(QCEW_DIR.glob('*.csv')))} files in total")


def find_newest_sba_link():
    """
    Read the SBA data page and find the newest 7(a) FY2010-FY2019 file.
    Returns (link, version) like ("https://.../FOIA_7a_FY2010_FY2019_asof_260930.csv", "2026-09-30").
    """
    page = get_with_retry(SBA_PAGE_URL).text
    found = re.findall(SBA_FILE_PATTERN, page)          # finds the 6-digit dates (like 260930)
    if not found:
        raise RuntimeError("No SBA 7(a) file link found on the SBA page. Did the page change?")
    newest = max(found)                                  # 260930 > 260630, so max = newest
    link = re.search(SBA_FILE_PATTERN.replace(r"(\d{6})", newest), page).group(0)
    version = f"20{newest[:2]}-{newest[2:4]}-{newest[4:]}"
    return link, version


def ingest_sba():
    """SBA 7(a) loans: INCREMENTAL load of the newest quarterly file."""
    SBA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        link, version = find_newest_sba_link()
    except Exception as error:   # page down, no internet ...
        local = sorted(SBA_DIR.glob("FOIA_7a_*.csv"))
        if not local:
            raise
        print(f"  SBA: could not read the SBA page ({error.__class__.__name__}). Using my newest file.")
        return local[-1]

    destination = SBA_DIR / link.rsplit("/", 1)[-1]
    had_older = any(SBA_DIR.glob("FOIA_7a_*.csv"))
    action = "new_version" if had_older and not destination.exists() else "downloaded"
    print(f"  SBA: newest file on the SBA site is 'as of {version}'")
    download_file("SBA", link, destination, version=version, action=action)

    # Keep only the newest versions (the file name has the date, so sorting = by date)
    for old in sorted(SBA_DIR.glob("FOIA_7a_*.csv"))[:-KEEP_SBA_VERSIONS]:
        print(f"  SBA: removing old version {old.name}")
        old.unlink()
    return destination


def ingest_onet():
    """O*NET skills file."""
    ONET_DIR.mkdir(parents=True, exist_ok=True)
    download_file("O*NET", ONET_SKILLS_URL, ONET_SKILLS_FILE, version=ONET_VERSION.replace("_", "."))



def ingest_pums():
    """
    ACS PUMS: employed people, state by state. For each person I ask only 4 things:
        PWGTP  = weight (how many real people this one record stands for)
        NAICSP = industry code       SOCP = job code       COW = class of worker
    No names, no addresses: PUMS is anonymous by design.
    """
    PUMS_DIR.mkdir(parents=True, exist_ok=True)
    key = None
    new = 0
    for state in STATE_CODES:
        destination = PUMS_DIR / f"pums_{PUMS_YEAR}_{state}.json"
        if destination.exists():
            remember("PUMS", destination, PUMS_API_URL, version=str(PUMS_YEAR))
            continue
        key = key or census_key()
        params = {"get": "PWGTP,NAICSP,SOCP,COW", "ESR": "1", "for": f"state:{state}", "key": key}
        destination.write_text(json.dumps(get_with_retry(PUMS_API_URL, params=params).json()),
                               encoding="utf-8")
        log_load("PUMS", destination, PUMS_API_URL, action="downloaded", version=str(PUMS_YEAR))
        new += 1
        time.sleep(0.3)
    print(f"  PUMS: {new} new state files, {len(list(PUMS_DIR.glob('*.json')))} in total")


def main():
    print("STEP 1: Ingest raw data into data/bronze/")
    ingest_census_files()
    ingest_acs()
    ingest_qcew()
    ingest_sba()
    ingest_onet()
    ingest_pums()
    print("Done.")


if __name__ == "__main__":
    main()
