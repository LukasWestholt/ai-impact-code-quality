"""Snapshot algorithm: four git checkpoints relative to a treatment date.

Snapshot definitions (Approach B from study design):
    T-6  last commit before  (treatment_date - 180 days)
    T-1  last commit strictly before treatment_date
    T+1  first commit on or after treatment_date
    T+6  first commit after  (treatment_date + 180 days)

Missing snapshots are stored as None; repos are never dropped for this reason.
"""

from datetime import UTC, datetime, timedelta
from enum import StrEnum

import git
from pydantic import BaseModel


class SnapshotLabel(StrEnum):
    """Labels for the four ITS measurement points."""

    T_MINUS_6 = "T-6"
    T_MINUS_1 = "T-1"
    T_PLUS_1 = "T+1"
    T_PLUS_6 = "T+6"


class SnapshotMetrics(BaseModel):
    """All point-in-time metrics measured at one snapshot commit."""

    label: SnapshotLabel
    commit_hash: str | None = None
    commit_date: datetime | None = None
    avg_cyclomatic_complexity: float | None = None
    # Complexity tail (worst-case, hidden by the mean): max CC, share of
    # functions over CC 10, 95th-pct function length, avg parameters/function.
    max_cyclomatic_complexity: float | None = None
    pct_functions_cc_gt10: float | None = None
    p95_function_nloc: float | None = None
    avg_params_per_function: float | None = None
    # Comment lines / code (cloc); type-annotation + docstring coverage (Python
    # only, AST-based; None for TypeScript).
    comment_density: float | None = None
    # Copy/paste duplication fraction (jscpd, primary language); higher = worse.
    duplication_ratio: float | None = None
    typed_param_ratio: float | None = None
    docstring_coverage: float | None = None
    loc_total: int | None = None
    lint_warnings_per_kloc: float | None = None
    test_file_ratio: float | None = None
    test_count_per_kloc: float | None = None
    test_density: float | None = None
    # Composition (for doc/config-only + language-switch gates).
    primary_lang_share: float | None = None
    non_code_file_ratio: float | None = None
    dominant_language: str | None = None
    parse_error: bool = False


class WindowMetrics(BaseModel):
    """Aggregated metrics for a pre- or post-treatment commit window."""

    bfr: float | None = None
    # Headline churn = CODE churn (lockfiles/vendored/generated excluded),
    # median over commits (robust to the remaining outliers). Mean kept too.
    avg_churn_per_commit: float | None = None
    median_churn_per_commit: float | None = None
    # Per-commit churn series (code-only and total, all files) so any future
    # churn definition is a stats-only recompute, no re-clone needed.
    code_churn_series: list[int] = []
    total_churn_series: list[int] = []
    commit_count: int = 0


class StarGrowthResult(BaseModel):
    """Star growth slopes before and after the treatment date."""

    pre_slope_per_day: float
    post_slope_per_day: float
    growth_ratio: float | None = None


class RepoRecord(BaseModel):
    """Complete dataset record for one repository."""

    repo_id: str
    language: str
    is_control: bool
    treatment_date: datetime | None = None
    signal_tier: str | None = None
    signal_commit_hash: str | None = None
    # The specific marker/trailer that fired (e.g. "file added: CLAUDE.md")
    # and the AI tool it maps to (e.g. "Claude", "Cursor"). None for controls.
    signal_evidence: str | None = None
    signal_tool: str | None = None
    # True for S3-only (keyword) treated repos: low-precision, kept out of the
    # main spec and surfaced only in the S3 sensitivity analysis.
    needs_manual_confirmation: bool = False
    repo_age_at_treatment_days: int | None = None
    contributor_count: int | None = None
    stars_at_treatment: int | None = None
    # Post-clone exclusion (min_loc / contributors / activity); None = passed.
    # Records with a reason are dropped from the analysis cohort.
    exclusion_reason: str | None = None
    # True when a repo measured as a control turned out to carry an in-window
    # AI signal (contaminated control), dropped from the control arm.
    control_has_signal: bool = False
    snapshots: list[SnapshotMetrics] = []
    # Shifted-treatment sensitivity: snapshots re-anchored at treatment_date
    # minus N days, keyed by str(N) for N in signals.shifted_treatment_days.
    # Bounds undetected pre-signal adoption. Measured for both arms.
    shifted_snapshots: dict[str, list[SnapshotMetrics]] = {}
    pre_window: WindowMetrics | None = None
    post_window: WindowMetrics | None = None
    star_growth: StarGrowthResult | None = None


def last_commit_before(repo: git.Repo, date: datetime) -> git.Commit | None:
    """Return the latest commit strictly before *date*."""
    for commit in repo.iter_commits():
        if datetime.fromtimestamp(commit.committed_date, tz=UTC) < date:
            return commit
    return None


def first_commit_on_or_after(
    repo: git.Repo, date: datetime
) -> git.Commit | None:
    """Return the earliest commit on or after *date*.

    iter_commits() yields newest-first.  We advance through that stream
    updating a pointer each time a commit is >= date; when we hit one that
    is < date we stop.  The last pointer update is the oldest commit that
    is still >= date, i.e. the chronologically first one on or after date.
    """
    result: git.Commit | None = None
    for commit in repo.iter_commits():
        if datetime.fromtimestamp(commit.committed_date, tz=UTC) >= date:
            result = commit
        else:
            break
    return result


def compute_snapshot_commits(
    repo: git.Repo,
    treatment_date: datetime,
    signal_commit: git.Commit | None = None,
    offset_days: int = 180,
) -> dict[SnapshotLabel, git.Commit | None]:
    """Return the four snapshot commits for a given treatment date.

    *offset_days* is the outer half-window (T-6 / T+6 distance from treatment;
    e.g. 180 = T±6 months, 90 = T±3). When *signal_commit* is supplied it is
    used directly as T+1, which is more precise than resolving from the date
    (avoids same-second timestamp ties when commits share the treatment time).
    """
    t_plus_1 = signal_commit or first_commit_on_or_after(repo, treatment_date)
    return {
        SnapshotLabel.T_MINUS_6: last_commit_before(
            repo, treatment_date - timedelta(days=offset_days)
        ),
        SnapshotLabel.T_MINUS_1: last_commit_before(repo, treatment_date),
        SnapshotLabel.T_PLUS_1: t_plus_1,
        SnapshotLabel.T_PLUS_6: first_commit_on_or_after(
            repo, treatment_date + timedelta(days=offset_days)
        ),
    }
