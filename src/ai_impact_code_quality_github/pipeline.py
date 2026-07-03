"""Pipeline: orchestrate signal detection → snapshots → metrics for one repo.

The repo is cloned once into a persistent ``data/repos`` mirror (re-runs fetch
instead of re-cloning). For each of the four snapshot commits a detached
``git worktree`` is created and measured via the pinned container image
(:mod:`measure`); results are cached by commit hash so re-runs skip the
container. Covariates (age, contributors, stars at treatment) are populated, and
treated repos whose signal falls outside the observation window or coincides
with repo creation are dropped (no valid baseline).
"""

from __future__ import annotations

import contextlib
import logging
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import git

from ai_impact_code_quality_github.analysis import (
    compute_star_growth,
    compute_window_metrics,
)
from ai_impact_code_quality_github.api.search import GitHubAPIClient
from ai_impact_code_quality_github.measure import (
    MeasureCtx,
    ToolRunner,
    measure_snapshot,
)
from ai_impact_code_quality_github.signal import (
    AdoptionSignal,
    detect_earliest_signal,
)
from ai_impact_code_quality_github.snapshot import (
    RepoRecord,
    SnapshotLabel,
    SnapshotMetrics,
    WindowMetrics,
    compute_snapshot_commits,
)
from ai_impact_code_quality_github.storage import DATA_DIR, get_store
from ai_impact_code_quality_github.study_config import load_study_config

if TYPE_CHECKING:
    from ai_impact_code_quality_github.storage import Store
    from ai_impact_code_quality_github.study_config import (
        InclusionCfg,
        StudyConfig,
    )

logger = logging.getLogger(__name__)

REPOS_DIR = DATA_DIR / "repos"


def _ts(commit: git.Commit) -> datetime:
    """Return commit author date as a timezone-aware UTC datetime."""
    return datetime.fromtimestamp(commit.authored_date, tz=UTC)


_BLOBLESS_CLONE_TIMEOUT = 180


def detect_signal_blobless(
    repo_url: str, repo_id: str, *, include_s3: bool = True
) -> AdoptionSignal | None:
    """Detect the earliest AI signal via a cheap, throwaway clone.

    Signal detection needs git *history* (commit messages, file-add events),
    not file contents, so a ``--filter=blob:none --no-checkout`` clone (a few
    MB) suffices. This lets every candidate (incl. the full snowball pool) be
    routed treated-vs-control by its real S1/S2/S3 signal, without the cheap
    S1-only HEAD pre-screen that used to miss snowball S2/S3 adopters.
    """
    tmp = Path(tempfile.mkdtemp(prefix="detect_"))
    try:
        subprocess.run(  # noqa: S603
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--quiet",
                repo_url,
                str(tmp),
            ],
            check=True,
            timeout=_BLOBLESS_CLONE_TIMEOUT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return detect_earliest_signal(git.Repo(tmp), include_s3=include_s3)
    except Exception as exc:  # noqa: BLE001
        logger.debug("blobless detect failed %s: %s", repo_id, exc)
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def ensure_clone(repo_url: str, repo_id: str) -> Path | None:
    """Clone *repo_url* into the persistent mirror, or fetch if present."""
    dest = REPOS_DIR / repo_id.replace("/", "__")
    if dest.exists():
        with contextlib.suppress(Exception):
            git.Repo(dest).git.fetch("--all", "--quiet")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        git.Repo.clone_from(repo_url, dest)
    except Exception as exc:  # noqa: BLE001
        logger.error("Clone failed for %s: %s", repo_id, exc)
        shutil.rmtree(dest, ignore_errors=True)
        return None
    return dest


def run_repo_pipeline(  # noqa: PLR0913
    repo_url: str,
    repo_id: str,
    language: str,
    is_control: bool,
    treatment_date: datetime | None = None,
    signal_tier: str | None = None,
    signal_commit_hash: str | None = None,
    include_s3: bool = False,
    cfg: StudyConfig | None = None,
) -> RepoRecord:
    """Clone *repo_url*, detect signal if needed, compute all metrics."""
    cfg = cfg or load_study_config()
    base_record = RepoRecord(
        repo_id=repo_id,
        language=language,
        is_control=is_control,
        treatment_date=treatment_date,
        signal_tier=signal_tier,
        signal_commit_hash=signal_commit_hash,
    )

    repo_path = ensure_clone(repo_url, repo_id)
    if repo_path is None:
        return base_record

    try:
        repo = git.Repo(repo_path)
        return _process(
            repo=repo,
            base_record=base_record,
            language=language,
            include_s3=include_s3,
            cfg=cfg,
            store=get_store(),
            runner=ToolRunner(cfg),
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Pipeline failed for %s: %s", repo_id, exc)
        return base_record


def _resolve_signal(
    repo: git.Repo, base_record: RepoRecord, include_s3: bool
) -> tuple[datetime, str, str | None, str, str | None] | None:
    """Detect the signal; return (date, tier, hash, evidence, tool) or None."""
    signal = detect_earliest_signal(repo, include_s3=include_s3)
    if signal is None:
        logger.warning("%s: no AI adoption signal found", base_record.repo_id)
        return None
    tier = type(signal).__name__.removesuffix("Signal")
    logger.info(
        "%s: %s signal at %s (%s)",
        base_record.repo_id,
        tier,
        signal.date.date(),
        signal.description,
    )
    return (
        signal.date,
        tier,
        signal.commit_hash,
        signal.description,
        signal.tool,
    )


def _control_contaminated(
    repo: git.Repo,
    repo_id: str,
    created_at: datetime | None,
    cfg: StudyConfig,
    include_s3: bool,
) -> bool:
    """Return True if a control repo carries a valid in-window AI signal."""
    signal = detect_earliest_signal(repo, include_s3=include_s3)
    if signal is None:
        return False
    contaminated = _treated_signal_valid(repo_id, signal.date, created_at, cfg)
    if contaminated:
        logger.info("%s: control has in-window AI signal, dropped", repo_id)
    return contaminated


def _treated_signal_valid(
    repo_id: str,
    treatment_date: datetime,
    created_at: datetime | None,
    cfg: StudyConfig,
) -> bool:
    """Reject treated signals outside the window or at repo creation."""
    window = cfg.observation_window
    start = datetime.combine(window.start, time.min, tzinfo=UTC)
    end = datetime.combine(window.end, time.min, tzinfo=UTC)
    if not (start <= treatment_date <= end):
        logger.info("%s: signal outside observation window, dropped", repo_id)
        return False
    if created_at and treatment_date.date() == created_at.date():
        logger.info("%s: signal at creation, no baseline, dropped", repo_id)
        return False
    return True


def _process(  # noqa: PLR0913
    repo: git.Repo,
    base_record: RepoRecord,
    language: str,
    include_s3: bool,
    cfg: StudyConfig,
    store: Store,
    runner: ToolRunner,
) -> RepoRecord:
    treatment_date = base_record.treatment_date
    signal_tier = base_record.signal_tier
    signal_commit_hash = base_record.signal_commit_hash
    signal_evidence = base_record.signal_evidence
    signal_tool = base_record.signal_tool

    client = GitHubAPIClient()
    created_at, contributor_count, _ = _covariates(client, base_record.repo_id)

    if treatment_date is None:
        resolved = _resolve_signal(repo, base_record, include_s3)
        if resolved is None:
            return base_record
        (
            treatment_date,
            signal_tier,
            signal_commit_hash,
            signal_evidence,
            signal_tool,
        ) = resolved
        if not _treated_signal_valid(
            base_record.repo_id, treatment_date, created_at, cfg
        ):
            return base_record

    # Control validity: a control must have no in-window AI signal. The screen
    # is deliberately *asymmetric*: it always includes the loose S3 keyword
    # signal (include_s3=True) even when S3 is not eligible to define treatment,
    # so an undetected AI user is excluded from controls rather than attenuating
    # the DiD. Flag contaminated controls for dropping from the control arm.
    control_has_signal = base_record.is_control and _control_contaminated(
        repo, base_record.repo_id, created_at, cfg, include_s3=True
    )

    signal_commit = None
    if signal_commit_hash:
        with contextlib.suppress(Exception):
            signal_commit = repo.commit(signal_commit_hash)

    snapshot_commits = compute_snapshot_commits(
        repo,
        treatment_date,
        signal_commit=signal_commit,
        offset_days=cfg.snapshot.offset_days,
    )
    snapshots = [
        _measure_at_commit(
            repo, store, runner, base_record.repo_id, label, commit, language
        )
        for label, commit in snapshot_commits.items()
    ]

    shifted_snapshots = _shifted_snapshots(
        repo, store, runner, base_record.repo_id, language, treatment_date, cfg
    )

    pre_window, post_window = _windows(repo, snapshot_commits)
    stars = _stars_at_treatment(client, base_record.repo_id, treatment_date)
    star_growth = _star_growth(client, base_record.repo_id, treatment_date)
    age_days = (
        (treatment_date - created_at).days
        if created_at and treatment_date
        else None
    )

    record = base_record.model_copy(
        update={
            "treatment_date": treatment_date,
            "signal_tier": signal_tier,
            "signal_commit_hash": signal_commit_hash,
            "signal_evidence": signal_evidence,
            "signal_tool": signal_tool,
            "needs_manual_confirmation": signal_tier == "S3",
            "shifted_snapshots": shifted_snapshots,
            "repo_age_at_treatment_days": age_days,
            "contributor_count": contributor_count,
            "stars_at_treatment": stars,
            "control_has_signal": control_has_signal,
            "snapshots": snapshots,
            "pre_window": pre_window,
            "post_window": post_window,
            "star_growth": star_growth,
        }
    )
    record.exclusion_reason = _finalize_inclusion(record, cfg)
    if record.exclusion_reason:
        logger.info(
            "%s excluded post-clone: %s",
            base_record.repo_id,
            record.exclusion_reason,
        )
    return record


def _finalize_inclusion(record: RepoRecord, cfg: StudyConfig) -> str | None:
    """Enforce the post-clone inclusion gates; return a reason or None.

    Uses already-computed snapshots/windows/covariates: LOC (max snapshot),
    contributor count, and activity (commits in each ~offset-month window).
    Checks are skipped when the underlying value is unknown (don't exclude on
    missing data). Applied identically to treated and control repos.
    """
    inc = cfg.inclusion
    locs = [s.loc_total for s in record.snapshots if s.loc_total is not None]
    if locs and max(locs) < inc.min_loc:
        return "below_min_loc"
    if (
        record.contributor_count is not None
        and record.contributor_count < inc.min_contributors
    ):
        return "below_min_contributors"
    min_per_window = inc.min_commits_per_month * (cfg.snapshot.offset_days / 30)
    for window in (record.pre_window, record.post_window):
        if window is not None and window.commit_count < min_per_window:
            return "inactive_window"
    return _doc_or_switch_reason(record, inc)


def _snap(record: RepoRecord, label: str) -> SnapshotMetrics | None:
    return next((s for s in record.snapshots if s.label.value == label), None)


def _doc_or_switch_reason(record: RepoRecord, inc: InclusionCfg) -> str | None:
    """Doc/config-only and language-switch exclusion (composition-based)."""
    composed = [s for s in record.snapshots if s.primary_lang_share is not None]
    if composed:
        rep = max(composed, key=lambda s: s.loc_total or 0)
        if rep.primary_lang_share < inc.doc_min_primary_share:
            return "docs_or_config"
        if (
            rep.non_code_file_ratio is not None
            and rep.non_code_file_ratio > inc.doc_max_non_code_ratio
        ):
            return "docs_or_config"
    if inc.exclude_language_switch:
        t6, t_plus6 = _snap(record, "T-6"), _snap(record, "T+6")
        if (
            t6
            and t_plus6
            and t6.dominant_language
            and t_plus6.dominant_language
            and t6.dominant_language != t_plus6.dominant_language
        ):
            return "language_switch"
    return None


def _windows(
    repo: git.Repo,
    snapshot_commits: dict[SnapshotLabel, git.Commit | None],
) -> tuple[WindowMetrics | None, WindowMetrics | None]:
    """Compute pre (T-6→T-1) and post (T+1→T+6) window metrics."""
    t_m6 = snapshot_commits.get(SnapshotLabel.T_MINUS_6)
    t_m1 = snapshot_commits.get(SnapshotLabel.T_MINUS_1)
    t_p1 = snapshot_commits.get(SnapshotLabel.T_PLUS_1)
    t_p6 = snapshot_commits.get(SnapshotLabel.T_PLUS_6)
    pre = (
        compute_window_metrics(repo, _ts(t_m6), _ts(t_m1))
        if t_m6 and t_m1
        else None
    )
    post = (
        compute_window_metrics(repo, _ts(t_p1), _ts(t_p6))
        if t_p1 and t_p6
        else None
    )
    return pre, post


def _shifted_snapshots(  # noqa: PLR0913
    repo: git.Repo,
    store: Store,
    runner: ToolRunner,
    repo_id: str,
    language: str,
    treatment_date: datetime,
    cfg: StudyConfig,
) -> dict[str, list[SnapshotMetrics]]:
    """Re-anchored snapshots for the shifted-treatment sensitivity.

    For each N in signals.shifted_treatment_days, recompute the four snapshots
    around (treatment_date - N days). Reuses the existing clone and the
    per-commit measurement cache, so overlapping commits cost nothing.
    """
    out: dict[str, list[SnapshotMetrics]] = {}
    for shift in cfg.signals.shifted_treatment_days:
        anchor = treatment_date - timedelta(days=shift)
        commits = compute_snapshot_commits(
            repo, anchor, offset_days=cfg.snapshot.offset_days
        )
        out[str(shift)] = [
            _measure_at_commit(
                repo, store, runner, repo_id, label, commit, language
            )
            for label, commit in commits.items()
        ]
    return out


def _measure_at_commit(  # noqa: PLR0913
    repo: git.Repo,
    store: Store,
    runner: ToolRunner,
    repo_id: str,
    label: SnapshotLabel,
    commit: git.Commit | None,
    language: str,
) -> SnapshotMetrics:
    """Measure one snapshot in a detached worktree (LOC=0 → empty metrics)."""
    if commit is None:
        return SnapshotMetrics(label=label)
    commit_date = _ts(commit)
    base = SnapshotMetrics(
        label=label, commit_hash=commit.hexsha, commit_date=commit_date
    )
    wt_dir = Path(tempfile.mkdtemp(prefix="wt_"))
    try:
        repo.git.worktree("add", "--detach", str(wt_dir), commit.hexsha)
    except Exception as exc:  # noqa: BLE001
        logger.warning("worktree add failed @ %s: %s", commit.hexsha[:8], exc)
        return base.model_copy(update={"parse_error": True})
    try:
        ctx = MeasureCtx(runner, store, repo_id, commit.hexsha)
        metrics = measure_snapshot(ctx, wt_dir, language)
        return base.model_copy(update=metrics)
    except Exception as exc:  # noqa: BLE001
        logger.warning("measure failed @ %s: %s", commit.hexsha[:8], exc)
        return base.model_copy(update={"parse_error": True})
    finally:
        with contextlib.suppress(Exception):
            repo.git.worktree("remove", "--force", str(wt_dir))
        shutil.rmtree(wt_dir, ignore_errors=True)


def _covariates(
    client: GitHubAPIClient, repo_id: str
) -> tuple[datetime | None, int | None, int | None]:
    """Return (created_at, contributor_count, current_stars) covariates."""
    meta = client.get_repo_metadata(repo_id) or {}
    created_raw = meta.get("created_at")
    created = datetime.fromisoformat(created_raw) if created_raw else None
    contributors = len(client.get_contributors(repo_id, limit=100)) or None
    return created, contributors, meta.get("stars")


def _stars_at_treatment(
    client: GitHubAPIClient, repo_id: str, treatment_date: datetime
) -> int | None:
    """Star count at/just before the treatment date (else current stars)."""
    with contextlib.suppress(Exception):
        history = client.get_star_history(repo_id)
        prior = [r for r in history if r.date <= treatment_date]
        if prior:
            return prior[-1].count
    return (client.get_repo_metadata(repo_id) or {}).get("stars")


def _star_growth(
    client: GitHubAPIClient, repo_id: str, treatment_date: datetime
) -> object | None:
    """Best-effort star-growth slopes around the treatment date."""
    with contextlib.suppress(Exception):
        records = client.get_star_history(repo_id)
        if records:
            return compute_star_growth(records, treatment_date)
    return None
