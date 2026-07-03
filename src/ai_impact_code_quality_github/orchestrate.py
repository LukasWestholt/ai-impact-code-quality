"""Stage 8. Orchestration: chain all stages into a resumable run.

``run_all`` runs discover -> filter -> measure treated -> derive + measure
controls -> stats -> report, materialising the ``data/tables`` parquet tables
and ``data/out/*``. Per-repo measurement is resumable: results stream to an
NDJSON working file keyed by ``repo_id`` and the permanent measurement cache
skips any commit already measured.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import logging
import shutil
import statistics
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ai_impact_code_quality_github.api.search import GitHubAPIClient
from ai_impact_code_quality_github.discover import run_discovery
from ai_impact_code_quality_github.filtering import run_filter
from ai_impact_code_quality_github.pipeline import (
    REPOS_DIR,
    _finalize_inclusion,
    _treated_signal_valid,
    detect_signal_blobless,
    run_repo_pipeline,
)
from ai_impact_code_quality_github.report import generate_report
from ai_impact_code_quality_github.snapshot import RepoRecord
from ai_impact_code_quality_github.stats import run_stats
from ai_impact_code_quality_github.storage import (
    DATA_DIR,
    read_table,
    write_table,
)
from ai_impact_code_quality_github.study_config import load_study_config

if TYPE_CHECKING:
    from ai_impact_code_quality_github.study_config import StudyConfig

logger = logging.getLogger(__name__)

WORK_DIR = DATA_DIR / "tables"
TREATED_NDJSON = WORK_DIR / "treated.ndjson"
CONTROL_NDJSON = WORK_DIR / "control.ndjson"
DETECT_NDJSON = WORK_DIR / "detect.ndjson"


def _parse_created(meta: dict | None) -> datetime | None:
    """Repo creation datetime from API metadata (for the at-creation guard)."""
    created = (meta or {}).get("created_at")
    if not created:
        return None
    with contextlib.suppress(Exception):
        return datetime.fromisoformat(str(created))  # 3.11+ parses trailing Z
    return None


def detect_cohort(
    entries: list[dict],
    cfg: StudyConfig,
    workers: int = 10,
    *,
    include_s3: bool = True,
) -> dict[str, dict]:
    """Blobless signal detection over every candidate (resumable).

    Routes treated-vs-control by the repo's *real* S1/S2/S3 signal instead of
    the cheap S1-only HEAD pre-screen, so snowball/repo-search adopters are no
    longer mis-routed to controls. Streams one JSON line per repo to
    ``detect.ndjson``; returns ``{repo_id: {signal_tier, signal_date, valid}}``.
    """
    DETECT_NDJSON.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if DETECT_NDJSON.exists():
        for line in DETECT_NDJSON.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(Exception):
                rec = json.loads(line)
                done[rec["repo_id"]] = rec
    remaining = [e for e in entries if e["full_name"] not in done]
    logger.info(
        "Detecting signals for %d repos (%d cached)", len(remaining), len(done)
    )

    def _run(entry: dict) -> dict:
        rid = entry["full_name"]
        created = _parse_created(GitHubAPIClient().get_repo_metadata(rid))
        sig = detect_signal_blobless(
            f"https://github.com/{rid}.git", rid, include_s3=include_s3
        )
        valid = bool(sig and _treated_signal_valid(rid, sig.date, created, cfg))
        tier = type(sig).__name__.removesuffix("Signal") if sig else None
        return {
            "repo_id": rid,
            "language": (entry.get("language") or "python").lower(),
            "signal_tier": tier if valid else None,
            "signal_date": sig.date.isoformat() if (sig and valid) else None,
            "valid": valid,
        }

    with (
        DETECT_NDJSON.open("a", encoding="utf-8") as fh,
        concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = {pool.submit(_run, e): e for e in remaining}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            with contextlib.suppress(Exception):
                rec = fut.result()
                done[rec["repo_id"]] = rec
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            if i % 50 == 0:
                logger.info("  detected %d / %d", i, len(remaining))
    return done


# ---------------------------------------------------------------------------
# Records <-> tidy tables
# ---------------------------------------------------------------------------


def load_records(path: Path) -> list[RepoRecord]:
    """Load RepoRecords from an NDJSON working file."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()  # noqa: PLW2901
        if line:
            with contextlib.suppress(Exception):
                records.append(RepoRecord.model_validate_json(line))
    return records


def records_to_snapshots_df(records: list[RepoRecord]) -> pd.DataFrame:
    """Flatten records to one tidy row per (repo, snapshot)."""
    rows = []
    for r in records:
        pre = r.pre_window
        post = r.post_window
        for s in r.snapshots:
            rows.append(  # noqa: PERF401
                {
                    "repo_id": r.repo_id,
                    "language": r.language,
                    "is_control": r.is_control,
                    "treatment_date": r.treatment_date,
                    "signal_tier": r.signal_tier,
                    "signal_tool": r.signal_tool,
                    "signal_evidence": r.signal_evidence,
                    "snapshot": s.label.value,
                    "commit_hash": s.commit_hash,
                    "snapshot_date": s.commit_date,
                    "avg_cyclomatic_complexity": s.avg_cyclomatic_complexity,
                    "loc_total": s.loc_total,
                    "lint_warnings_per_kloc": s.lint_warnings_per_kloc,
                    "test_file_ratio": s.test_file_ratio,
                    "test_count_per_kloc": s.test_count_per_kloc,
                    "test_density": s.test_density,
                    "parse_error": s.parse_error,
                    "bfr_pre": pre.bfr if pre else None,
                    "bfr_post": post.bfr if post else None,
                    "churn_pre": pre.median_churn_per_commit if pre else None,
                    "churn_post": post.median_churn_per_commit
                    if post
                    else None,
                    "churn_mean_pre": pre.avg_churn_per_commit if pre else None,
                    "churn_mean_post": post.avg_churn_per_commit
                    if post
                    else None,
                    "repo_age_at_treatment_days": r.repo_age_at_treatment_days,
                    "contributor_count": r.contributor_count,
                    "stars_at_treatment": r.stars_at_treatment,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cohort measurement (resumable)
# ---------------------------------------------------------------------------


def _drop_clone(repo_id: str) -> None:
    """Delete a repo's persistent clone (its record is already in NDJSON)."""
    clone = REPOS_DIR / repo_id.replace("/", "__")
    with contextlib.suppress(Exception):
        shutil.rmtree(clone, ignore_errors=True)


def measure_cohort(
    entries: list[dict],
    cfg: StudyConfig,
    ndjson_path: Path,
    workers: int = 3,
    include_s3: bool = False,
) -> list[RepoRecord]:
    """Measure each entry via the pipeline, streaming to *ndjson_path*.

    Each repo's clone is deleted once its record is written: the NDJSON holds
    the full result and the permanent measurement cache holds per-commit tool
    output, so re-runs never need the clone again. This bounds disk to roughly
    ``workers`` concurrent clones.
    """
    ndjson_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r.repo_id for r in load_records(ndjson_path)}
    remaining = [e for e in entries if e["full_name"] not in done]
    logger.info(
        "Measuring %d repos (%d already done)", len(remaining), len(done)
    )

    def _run(entry: dict) -> str | None:
        rid = entry["full_name"]
        treatment = entry.get("treatment_date")
        if isinstance(treatment, str):
            treatment = datetime.fromisoformat(treatment)
        record = run_repo_pipeline(
            repo_url=f"https://github.com/{rid}.git",
            repo_id=rid,
            language=(entry.get("language") or "python").lower(),
            is_control=bool(entry.get("is_control", False)),
            treatment_date=treatment,
            include_s3=include_s3,
            cfg=cfg,
        )
        return record.model_dump_json()

    with (
        ndjson_path.open("a", encoding="utf-8") as fh,
        concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = {pool.submit(_run, e): e for e in remaining}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            entry = futures[fut]
            try:
                line = fut.result()
            except Exception as exc:  # noqa: BLE001
                logger.warning("measure failed: %s", exc)
                continue
            if line:
                fh.write(line + "\n")
                fh.flush()
            _drop_clone(entry["full_name"])
            if i % 10 == 0:
                logger.info("  measured %d / %d", i, len(remaining))

    return load_records(ndjson_path)


def _passes_gates(record: RepoRecord) -> bool:
    """Re-apply the post-clone gates with the *current* config.

    Gates are evaluated at analysis time (not baked in at measurement) so a
    threshold can be retuned and the cohort recomputed by re-running stats/
    report only, with no re-measurement. See `gate-report` for boundaries.
    """
    return _finalize_inclusion(record, load_study_config()) is None


_MAIN_TIERS = frozenset({"S1", "S2"})
_S3_TIERS = frozenset({"S1", "S2", "S3"})


def _is_treated(record: RepoRecord, *, include_s3: bool = False) -> bool:
    """Return whether *record* is a valid treated repo (S1/S2, or +S3).

    S3-only repos are measured (so the sensitivity has snapshots) but excluded
    from the headline: ``include_s3=False`` keeps the treated arm to the
    precise S1/S2 signals; ``include_s3=True`` admits the keyword-only repos.
    """
    tiers = _S3_TIERS if include_s3 else _MAIN_TIERS
    return bool(
        record.treatment_date
        and record.signal_tier in tiers
        and any(s.commit_hash for s in record.snapshots)
        and _passes_gates(record)
    )


def _is_valid_control(record: RepoRecord) -> bool:
    return bool(
        record.is_control
        and not record.control_has_signal
        and any(s.commit_hash for s in record.snapshots)
        and _passes_gates(record)
    )


def _synthetic_cutoffs(treated: list[RepoRecord]) -> dict[str, datetime]:
    """Median treatment date per language (synthetic control cutoff)."""
    by_lang: dict[str, list[datetime]] = {}
    for r in treated:
        if r.treatment_date:
            by_lang.setdefault(r.language.lower(), []).append(r.treatment_date)
    cutoffs = {}
    for lang, dates in by_lang.items():
        ts = sorted(d.timestamp() for d in dates)
        median_ts = statistics.median(ts)
        cutoffs[lang] = datetime.fromtimestamp(median_ts, tz=dates[0].tzinfo)
    return cutoffs


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------


def run_all(
    cfg: StudyConfig, limit: int | None = None, workers: int = 3
) -> None:
    """Run the full study pipeline end to end (resumable)."""
    logger.info("=== Discovery ===")
    run_discovery(cfg, limit=limit)
    logger.info("=== Filter ===")
    repos_df = run_filter(cfg)

    included = repos_df[repos_df.included]
    if limit:
        included = included.head(limit)
    lang_of = dict(zip(included.full_name, included.language, strict=False))
    treated_entries = [
        {
            "full_name": n,
            "language": (lang_of.get(n) or "python"),
            "is_control": False,
        }
        for n in included.full_name
    ]

    logger.info("=== Measure treated/candidates (%d) ===", len(treated_entries))
    records = measure_cohort(treated_entries, cfg, TREATED_NDJSON, workers)
    treated = [r for r in records if _is_treated(r)]
    no_signal = [r for r in records if not r.treatment_date]
    logger.info(
        "Treated: %d | no-signal (controls): %d", len(treated), len(no_signal)
    )

    cutoffs = _synthetic_cutoffs(treated)
    control_entries = [
        {
            "full_name": r.repo_id,
            "language": r.language,
            "is_control": True,
            "treatment_date": cutoffs[r.language.lower()].isoformat(),
        }
        for r in no_signal
        if r.language.lower() in cutoffs
    ]
    logger.info("=== Measure controls (%d) ===", len(control_entries))
    control_records = (
        measure_cohort(control_entries, cfg, CONTROL_NDJSON, workers)
        if control_entries
        else []
    )

    controls = [r for r in control_records if _is_valid_control(r)]
    all_records = treated + controls
    write_table(records_to_snapshots_df(all_records), "snapshots")

    logger.info("=== Stats + report ===")
    stats_df = run_stats(all_records, cfg)
    write_table(stats_df, "stats")
    generate_report(all_records, stats_df, repos_df, cfg)
    logger.info("Done: %d treated + %d control", len(treated), len(controls))


def qa_report() -> pd.DataFrame:
    """Summarise NaN / parse_error rates per metric from snapshots.parquet."""
    df = read_table("snapshots")
    if df is None or df.empty:
        logger.warning("No snapshots table to QA")
        return pd.DataFrame()
    metrics = [
        "avg_cyclomatic_complexity",
        "loc_total",
        "lint_warnings_per_kloc",
        "test_file_ratio",
        "test_count_per_kloc",
        "test_density",
    ]
    measured = df[df.commit_hash.notna()]
    rows = [
        {
            "metric": m,
            "n_measured": int(measured[m].notna().sum()),
            "n_nan": int(measured[m].isna().sum()),
            "nan_pct": round(100 * measured[m].isna().mean(), 1)
            if len(measured)
            else None,
        }
        for m in metrics
    ]
    qa = pd.DataFrame(rows)
    qa.attrs["parse_error_pct"] = (
        round(100 * measured.parse_error.mean(), 1) if len(measured) else None
    )
    return qa


def gate_report(records: list[RepoRecord] | None = None) -> pd.DataFrame:
    """Per-gate value distribution to choose 'fake gate' boundary thresholds.

    For each post-clone gate, reports the observed value distribution across all
    measured repos (treated + control, including ones the gate excluded), how
    many the current config threshold drops, and ``min_keeps_all``, the minimum
    observed value. Set the config threshold to ``min_keeps_all`` to apply the
    criterion (documented in config) while excluding no one.

    Fork divergence is tracked separately in ``data/tables/repos.parquet``
    (``fork_diverging_commits`` column) since it is per candidate, not per repo.
    """
    cfg = load_study_config()
    if records is None:
        records = load_records(TREATED_NDJSON) + load_records(CONTROL_NDJSON)
    months = cfg.snapshot.offset_days / 30

    def loc_val(r: RepoRecord) -> float | None:
        locs = [s.loc_total for s in r.snapshots if s.loc_total is not None]
        return max(locs) if locs else None

    def activity_val(r: RepoRecord) -> float | None:
        wins = [w.commit_count for w in (r.pre_window, r.post_window) if w]
        return (min(wins) / months) if wins else None

    gates = {
        "min_loc": (loc_val, cfg.inclusion.min_loc),
        "min_contributors": (
            lambda r: r.contributor_count,
            cfg.inclusion.min_contributors,
        ),
        "min_commits_per_month": (
            activity_val,
            cfg.inclusion.min_commits_per_month,
        ),
    }
    rows = []
    for name, (fn, threshold) in gates.items():
        vals = [v for v in (fn(r) for r in records) if v is not None]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        rows.append(
            {
                "gate": name,
                "n": len(arr),
                "config_threshold": threshold,
                "min_keeps_all": round(float(arr.min()), 2),
                "p5": round(float(np.percentile(arr, 5)), 2),
                "p25": round(float(np.percentile(arr, 25)), 2),
                "median": round(float(np.median(arr)), 2),
                "n_excluded_at_threshold": int((arr < threshold).sum()),
            }
        )
    return pd.DataFrame(rows)
