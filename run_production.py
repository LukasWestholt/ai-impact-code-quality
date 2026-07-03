"""Production measurement: detect -> route -> measure -> stats -> report.

Operates on the already-built data/tables/repos.parquet (discover+filter done).

Stage 1 runs a cheap BLOBLESS signal detection on every candidate (all
treated-eligible sources + the full snowball pool + a bounded repo-search
slice). Treated-vs-control routing is then by each repo's real S1/S2/S3 signal,
not a cheap S1-only HEAD pre-screen, so snowball/repo-search S2/S3 adopters are
no longer mis-routed to controls and dropped. Treated repos are measured at
their true treatment date; the per-language synthetic cutoff is computed from
the full treated arm (exact) before controls are measured. Snowball share is
reported per arm. Resumable via detect.ndjson + the NDJSON + measurement cache.
"""

import logging

import pandas as pd

from ai_impact_code_quality_github.orchestrate import (
    CONTROL_NDJSON,
    TREATED_NDJSON,
    _is_treated,
    _is_valid_control,
    _synthetic_cutoffs,
    detect_cohort,
    measure_cohort,
    records_to_snapshots_df,
)
from ai_impact_code_quality_github.pipeline import _finalize_inclusion
from ai_impact_code_quality_github.report import generate_report
from ai_impact_code_quality_github.stats import run_stats
from ai_impact_code_quality_github.storage import read_table, write_table
from ai_impact_code_quality_github.study_config import load_study_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("githubkit").setLevel(logging.WARNING)

WORKERS = 10
CONTROL_MULTIPLE = 1.5  # measure this * target_control candidates

cfg = load_study_config()
SIZE_KB_CAP = cfg.tools.max_repo_size_kb  # size cap: single source of truth
repos = read_table("repos")
origin = dict(zip(repos.full_name, repos.discovery_origin, strict=False))


def is_snowball(repo_id):
    return str(origin.get(repo_id, "")).startswith("snowball")


def share(recs):
    n = len(recs)
    s = sum(1 for r in recs if is_snowball(r.repo_id))
    return s, n, (100 * s / n if n else 0.0)


inc = repos[repos.included].copy()
size_of = dict(zip(inc.full_name, inc.size_kb.fillna(0), strict=False))


def measurable(rid):
    """Repo small enough to clone + measure (<= measurement size cap)."""
    return size_of.get(rid, 0) <= SIZE_KB_CAP


# Detection runs up to the larger DETECT cap (blobless = commits+trees, a
# fraction of repo size), so big repos are still classified treated/control;
# only repos <= the measurement cap are actually measured into N.
detect_inc = inc[inc.size_kb.fillna(0) <= cfg.tools.detect_max_repo_size_kb]
print(
    f"included {len(inc)} | detect-eligible {len(detect_inc)} "
    f"(<= {cfg.tools.detect_max_repo_size_kb} kb) | "
    f"measurable {int((inc.size_kb.fillna(0) <= SIZE_KB_CAP).sum())} "
    f"(<= {SIZE_KB_CAP} kb)"
)

kind = detect_inc.discovery_origin.str.split(":").str[0:2].str.join(":")
origin0 = detect_inc.discovery_origin.str.split(":").str[0]
treated_src = kind.isin(
    ["search:filename", "search:path", "search:commit", "seed:manual"]
)
is_snow = origin0 == "snowball"
is_reposearch = kind == "search:repo"
lang_of = {
    r.full_name: (r.language or "python").lower()
    for r in detect_inc.itertuples()
}
n_control = int(cfg.discovery.target_control * CONTROL_MULTIPLE)

# --- 1. Blobless signal detection on EVERY candidate (root fix) -----------
# Route treated-vs-control by each repo's real S1/S2/S3 signal, not the cheap
# S1-only HEAD pre-screen, which missed snowball/repo-search S2/S3 adopters and
# routed them to controls (then dropped). Detect on all treated-eligible + the
# FULL snowball pool + a bounded repo-search slice (to source controls and catch
# repo-search adopters too).
REPOSEARCH_DETECT_CAP = n_control * 3
detect_df = pd.concat(
    [
        detect_inc[treated_src | is_snow],
        detect_inc[is_reposearch].head(REPOSEARCH_DETECT_CAP),
    ]
)
detect_entries = [
    {"full_name": r.full_name, "language": (r.language or "python").lower()}
    for r in detect_df.itertuples()
]
print(
    f"detecting on {len(detect_entries)} "
    f"(snowball {int(is_snow.sum())}, treated-src {int(treated_src.sum())}, "
    f"repo-search {min(int(is_reposearch.sum()), REPOSEARCH_DETECT_CAP)})"
)
signals = detect_cohort(detect_entries, cfg, workers=WORKERS, include_s3=True)

# Route by the detected signal (valid = in-window, not at repo creation).
treated_ids = [
    rid
    for rid, s in signals.items()
    if s["valid"] and s["signal_tier"] in ("S1", "S2")
]
s3_ids = [
    rid for rid, s in signals.items() if s["valid"] and s["signal_tier"] == "S3"
]
control_ids = [rid for rid, s in signals.items() if not s["valid"]]
print(
    f"routed: treated-candidates {len(treated_ids)} (+{len(s3_ids)} S3) "
    f"| control-candidates {len(control_ids)}"
)

# Big repos classified by blobless detection but too big to measure (excluded
# from N by the size cap), tracked so the flow can report adoption among them.
over_treated = [r for r in treated_ids + s3_ids if not measurable(r)]
over_control = [r for r in control_ids if not measurable(r)]
print(
    f"size-excluded from measurement (classified, not in N): "
    f"{len(over_treated)} treated-eligible, {len(over_control)} control"
)

# --- 2. Measure the treated arm at each repo's true treatment date --------
treated_entries = [
    {
        "full_name": rid,
        "language": lang_of.get(rid, "python"),
        "is_control": False,
    }
    for rid in treated_ids + s3_ids
    if measurable(rid)
]
records = measure_cohort(
    treated_entries, cfg, TREATED_NDJSON, workers=WORKERS, include_s3=True
)
treated = [r for r in records if _is_treated(r)]
treated_s3 = [r for r in records if _is_treated(r, include_s3=True)]
ts, tn, tp = share(treated)
print(
    f"\nTREATED ARM: {tn} "
    f"(py={sum(r.language.lower() == 'python' for r in treated)}, "
    f"ts={sum(r.language.lower() == 'typescript' for r in treated)}) "
    f"| snowball {ts} = {tp:.1f}%"
)

# --- 3. Synthetic control cutoffs: EXACT (from the full treated arm, before
# controls are measured; no circular approximation). ----------------------
cutoffs = _synthetic_cutoffs(treated)
print(
    "synthetic cutoffs:", {k: v.date().isoformat() for k, v in cutoffs.items()}
)

# --- 4. Controls: no-signal repos; snowball capped near the quota ---------
quota = cfg.discovery.snowball_min_share
snowball_cap = int(n_control * quota * 1.3) + 1
ctrl_ids = [rid for rid in control_ids if measurable(rid)]
snow_ctrl = [rid for rid in ctrl_ids if is_snowball(rid)][:snowball_cap]
nonsnow_ctrl = [rid for rid in ctrl_ids if not is_snowball(rid)]
c_entries = [
    {
        "full_name": rid,
        "language": lang_of.get(rid, "python"),
        "is_control": True,
        "treatment_date": cutoffs[lang_of.get(rid, "python")].isoformat(),
    }
    for rid in (snow_ctrl + nonsnow_ctrl)
    if lang_of.get(rid, "python") in cutoffs
][:n_control]
control_records = measure_cohort(
    c_entries, cfg, CONTROL_NDJSON, workers=WORKERS
)
controls = [r for r in control_records if _is_valid_control(r)]
cs, cn, cp = share(controls)
print(f"\nCONTROL ARM: {cn} | snowball {cs} = {cp:.1f}%")

# --- 5. Snowball quota check ---
quota = cfg.discovery.snowball_min_share
for name, pct in [("treated", tp), ("control", cp)]:
    flag = "OK" if pct >= 100 * quota else "BELOW QUOTA"
    print(
        f"snowball share [{name}]: {pct:.1f}% (>= {100 * quota:.0f}%? {flag})"
    )

# --- 6. Materialize tables + report (main spec + S3 sensitivity) ---
all_records = treated + controls
write_table(records_to_snapshots_df(all_records), "snapshots")
stats_df = run_stats(all_records, cfg)
write_table(stats_df, "stats")

# S3 sensitivity: admit keyword-only treated repos, recompute against the same
# controls. n_s3 = how many extra treated the keyword signal would add.
n_s3 = sum(r.signal_tier == "S3" for r in treated_s3)
sens_s3 = None
if n_s3:
    s3_stats = run_stats(treated_s3 + controls, cfg)
    write_table(s3_stats, "stats_s3")
    sens_s3 = (s3_stats, n_s3)

# S1-only sensitivity (stats-only re-slice: strong file-marker signal only).
s1_treated = [r for r in treated if r.signal_tier == "S1"]
s1_stats = run_stats(s1_treated + controls, cfg)
write_table(s1_stats, "stats_s1")
sens_s1 = (s1_stats, len(s1_treated))


# Shifted-treatment sensitivity: swap each record's snapshots for the shifted
# anchors and recompute (both arms). Point-in-time metrics only.
def _shift(rec, days):
    snaps = rec.shifted_snapshots.get(str(days))
    return rec.model_copy(update={"snapshots": snaps}) if snaps else None


shifted_stats = {}
for days in cfg.signals.shifted_treatment_days:
    shifted_recs = [s for r in all_records if (s := _shift(r, days))]
    if shifted_recs:
        shifted_stats[days] = run_stats(shifted_recs, cfg)
        write_table(shifted_stats[days], f"stats_shift{days}")

generate_report(
    all_records,
    stats_df,
    repos,
    cfg,
    sensitivity_s3=sens_s3,
    sensitivity_s1=sens_s1,
    shifted_treatment=shifted_stats or None,
    size_excluded=(len(over_treated), len(over_control)),
    # (signal-detected pool, controls measured) -> full flow ledger.
    flow_detect=(len(signals), len(control_records)),
    # How many measured repos the post-clone gates actually dropped (0 = the
    # relaxed gates were non-binding). Backs the METHODS statement with data.
    gate_excluded=sum(
        _finalize_inclusion(r, cfg) is not None
        for r in records + control_records
    ),
)
print(
    f"\nDONE: treated={len(treated)} (S1={len(s1_treated)}, +{n_s3} S3 sens) "
    f"control={len(controls)} shifts={list(shifted_stats)} "
    f"stats_rows={len(stats_df)} -> data/out/"
)
