"""
skill_match.py - STEP 9d: the SKILL MATCH recommender ("I have no passion. What fits ME?")

THE IDEA (content-based recommender)
    1. Each business idea gets a SKILL PROFILE: what skills do the people who work in it use?
    2. The person rates their own skills (1 to 5) in 8 simple groups.
    3. I compare the two profiles with COSINE SIMILARITY (the angle between two arrows):
         same direction (strong where the idea needs strength)  -> high fit
         opposite direction                                      -> low fit

HOW THE SKILL PROFILE IS MADE (joining 2 big sources)
    O*NET: how important each of 35 skills is for each job (1-5). Example: cooks need
           "Monitoring" and "Coordination"; accountants need "Mathematics".
    PUMS:  1.5 million real workers (anonymous): their INDUSTRY and their JOB.
    -> For restaurants: take all restaurant workers, look up each worker's job skills,
       and average them (each worker counts with their survey weight).

    Some PUMS industry codes are broad ("23" = all construction). If an idea has fewer than
    MIN_WORKERS workers with its exact 4-digit code, I use its 3-digit, then 2-digit group.
    The column match_level says which one was used (honesty!).

Also saved: self_employed_share = % of workers in this industry who OWN their business.
A high number means: "many people run this kind of business alone or as owners".

How to run:
    python src/skill_match.py
"""
import numpy as np
import polars as pl

from config import INDUSTRY_CATALOG, INDUSTRY_SKILLS, ONET_CLEAN, PUMS_CLEAN

MIN_WORKERS = 150   # fewer survey records than this -> use the broader industry group

# 8 simple skill groups (easy words for the person) -> the O*NET skills inside each group
SKILL_GROUPS = {
    "Selling and convincing": ["Persuasion", "Negotiation"],
    "Serving customers": ["Service Orientation", "Social Perceptiveness", "Active Listening"],
    "Teaching and explaining": ["Instructing", "Learning Strategies", "Speaking", "Writing"],
    "Leading a team": ["Management of Personnel Resources", "Coordination", "Monitoring"],
    "Money and numbers": ["Mathematics", "Management of Financial Resources",
                          "Management of Material Resources"],
    "Fixing and building (hands-on)": ["Repairing", "Equipment Maintenance", "Installation",
                                       "Troubleshooting", "Operation and Control", "Equipment Selection"],
    "Computers and technology": ["Programming", "Technology Design", "Systems Analysis",
                                 "Operations Analysis"],
    "Science and health": ["Science", "Quality Control Analysis"],
}
GROUPS = list(SKILL_GROUPS)


def job_skill_profiles():
    """One row per 6-digit job code: the average importance (1-5) of each skill group."""
    onet = pl.read_parquet(ONET_CLEAN)
    known = set(onet["skill"].unique())
    missing = [s for skills in SKILL_GROUPS.values() for s in skills if s not in known]
    assert not missing, f"These O*NET skills were not found: {missing}"
    skill_to_group = {s: g for g, skills in SKILL_GROUPS.items() for s in skills}
    return (
        onet.filter(pl.col("skill").is_in(list(skill_to_group)))
        .with_columns(pl.col("skill").replace_strict(skill_to_group).alias("group"))
        .group_by("soc6", "group").agg(pl.col("importance").mean())
        .pivot(on="group", index="soc6", values="importance")
        .select("soc6", *GROUPS)
    )


def worker_skill_profiles(pums, jobs):
    """
    Give each WORKER a skill profile from their job code.
    PUMS job codes can be broad ("15124X" = several computer jobs). Then I average all the
    O*NET jobs that START with those digits.
    """
    # O*NET has no ratings for some "All other ..." jobs (like 291229). For those, I cut the last
    # digit and try again (291229 -> 29122 -> 2912 ...), so the worker gets a CLOSE job's profile.
    # I stop at 3 digits: shorter codes are too broad to mean anything.
    found = []
    todo = pums.select("soc_prefix").unique().with_columns(pl.col("soc_prefix").alias("try_code"))
    while todo.height:
        matched = todo.join(jobs, how="cross").filter(
            pl.col("soc6").str.starts_with(pl.col("try_code"))
        ).group_by("soc_prefix").agg([pl.col(g).mean() for g in GROUPS])
        found.append(matched)
        todo = todo.filter(~pl.col("soc_prefix").is_in(matched["soc_prefix"].implode())).with_columns(
            pl.col("try_code").str.slice(0, pl.col("try_code").str.len_chars() - 1)
        ).filter(pl.col("try_code").str.len_chars() >= 3)
    return pums.join(pl.concat(found), on="soc_prefix", how="inner")


def industry_profiles(workers, ideas):
    """For each idea: the weighted average skill profile of its workers (4 -> 3 -> 2 digits)."""
    rows = []
    for naics4 in ideas:
        for level in (4, 3, 2):
            code = naics4[:level]
            # workers whose code starts with these digits (and is at least that long)
            group = workers.filter(
                pl.col("naics_prefix").str.starts_with(code) & (pl.col("naics_prefix").str.len_chars() >= level)
            )
            if group.height >= MIN_WORKERS:
                break
        weights = group["weight"].to_numpy().astype(float)
        profile = {g: float(np.average(group[g].to_numpy(), weights=weights)) for g in GROUPS}
        rows.append({
            "naics4": naics4, "match_level": f"{level}-digit", "workers_in_survey": group.height,
            "self_employed_share": float(np.average(group["self_employed"].to_numpy(), weights=weights)),
            **profile,
        })
    return pl.DataFrame(rows)


def add_z_scores(profiles):
    """
    z-score each group ACROSS ideas. All jobs need some "Speaking", so the raw numbers are close.
    The z-score shows what is SPECIAL about an idea: +1.5 = needs much more than other ideas.
    """
    return profiles.with_columns(
        [((pl.col(g) - pl.col(g).mean()) / pl.col(g).std()).alias(f"z_{g}") for g in GROUPS]
    )


def fit_scores(user_ratings, skills_table):
    """
    The live recommender (used by the app).
        user_ratings: dict {group: 1..5}
        returns: numpy array, a 0-100 fit score for each row of skills_table
    The person's ratings are CENTERED (minus their own average): what matters is what they are
    BETTER at, compared with their other skills. (Someone who rates everything 5 has no signal.)
    """
    user = np.array([user_ratings.get(g, 3) for g in GROUPS], dtype=float)
    user = user - user.mean()
    ideas = skills_table.select([f"z_{g}" for g in GROUPS]).to_numpy()
    if np.allclose(user, 0):
        return np.full(len(ideas), 50.0)     # all ratings equal: no preference -> neutral 50
    cosine = ideas @ user / (np.linalg.norm(ideas, axis=1) * np.linalg.norm(user) + 1e-9)
    return np.round((cosine + 1) / 2 * 100, 1)   # cosine -1..1  ->  0..100


def main():
    print("STEP 9d: Building skill profiles for every business idea")
    jobs = job_skill_profiles()
    pums = pl.read_parquet(PUMS_CLEAN)
    workers = worker_skill_profiles(pums, jobs)
    print(f"  {jobs.height} O*NET jobs; {workers.height:,} of {pums.height:,} workers matched to a job profile")

    ideas = pl.read_parquet(INDUSTRY_CATALOG)["naics4"].to_list()
    profiles = add_z_scores(industry_profiles(workers, ideas))
    profiles.write_parquet(INDUSTRY_SKILLS)
    print(f"  Saved {INDUSTRY_SKILLS.name}: {profiles.height} ideas")
    print("  Match level:", dict(profiles["match_level"].value_counts().iter_rows()))

    # Quick sanity check: the top idea for 3 example people
    catalog = pl.read_parquet(INDUSTRY_CATALOG).select("naics4", "title")
    table = profiles.join(catalog, on="naics4")
    examples = {
        "hands-on fixer": {"Fixing and building (hands-on)": 5, "Selling and convincing": 2},
        "people person": {"Serving customers": 5, "Teaching and explaining": 4, "Computers and technology": 1},
        "numbers + computers": {"Money and numbers": 5, "Computers and technology": 5,
                                "Fixing and building (hands-on)": 1},
    }
    for who, ratings in examples.items():
        top = table.with_columns(pl.Series("fit", fit_scores(ratings, table))).sort("fit", descending=True)
        print(f"  {who:<20} -> " + "; ".join(top["title"].head(3).to_list()))
    print("Done.")


if __name__ == "__main__":
    main()
