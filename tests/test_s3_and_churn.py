"""Regression tests for the median churn metric and the asymmetric S3 policy."""

from datetime import UTC, datetime, timedelta

import pandas as pd

from ai_impact_code_quality_github.analysis import compute_window_metrics
from ai_impact_code_quality_github.orchestrate import _is_treated
from ai_impact_code_quality_github.report import (
    _sensitivity_s1_md,
    _shifted_treatment_md,
)
from ai_impact_code_quality_github.signal import (
    detect_s1_signal,
    detect_s2_signal,
)
from ai_impact_code_quality_github.snapshot import (
    RepoRecord,
    SnapshotLabel,
    SnapshotMetrics,
)
from ai_impact_code_quality_github.study_config import load_study_config


def _commit(repo, tmp_path, name, lines, msg, date):
    f = tmp_path / name
    f.write_text("\n".join(f"line {i}" for i in range(lines)) + "\n")
    repo.index.add([str(f)])
    return repo.index.commit(
        msg, author_date=date, commit_date=date, skip_hooks=True
    )


def test_median_churn_resists_outlier_commit(git_repo, tmp_path):
    """One giant commit must not drag the (median) churn metric up."""
    now = datetime.now(tz=UTC).replace(microsecond=0)
    base = now - timedelta(days=30)
    # Four small commits (~3 lines churn) + one huge (5000 lines).
    for i in range(4):
        _commit(
            git_repo,
            tmp_path,
            f"s{i}.py",
            3,
            f"small {i}",
            base + timedelta(days=i),
        )
    _commit(
        git_repo,
        tmp_path,
        "huge.py",
        5000,
        "huge vendored drop",
        base + timedelta(days=5),
    )

    wm = compute_window_metrics(git_repo, base - timedelta(days=1), now)

    assert wm.commit_count == 5
    # Mean is dragged up by the 5000-line commit; median is not.
    assert wm.avg_churn_per_commit > 900
    assert wm.median_churn_per_commit < 20


def test_lockfile_churn_excluded_from_code(git_repo, tmp_path):
    """A lockfile-only commit contributes to total churn but not code churn."""
    now = datetime.now(tz=UTC).replace(microsecond=0)
    base = now - timedelta(days=10)
    _commit(git_repo, tmp_path, "app.py", 10, "real code", base)
    _commit(
        git_repo,
        tmp_path,
        "package-lock.json",
        4000,
        "deps bump",
        base + timedelta(days=1),
    )

    wm = compute_window_metrics(git_repo, base - timedelta(days=1), now)

    assert wm.commit_count == 2
    assert sum(wm.total_churn_series) > 4000  # lockfile counted in total
    assert sum(wm.code_churn_series) < 20  # but not in code churn
    assert wm.median_churn_per_commit < 20


def _treated_record(tier: str) -> RepoRecord:
    snap = SnapshotMetrics(
        label=SnapshotLabel.T_MINUS_6,
        commit_hash="abc",
        loc_total=9999,
        avg_cyclomatic_complexity=2.0,
    )
    return RepoRecord(
        repo_id="x/y",
        language="python",
        is_control=False,
        treatment_date=datetime(2025, 1, 1, tzinfo=UTC),
        signal_tier=tier,
        contributor_count=5,
        snapshots=[snap],
        needs_manual_confirmation=(tier == "S3"),
    )


def test_s3_excluded_from_main_included_in_sensitivity():
    s1, s2, s3 = (_treated_record(t) for t in ("S1", "S2", "S3"))
    # Main spec: S1/S2 are treated, S3 is not.
    assert _is_treated(s1) and _is_treated(s2)
    assert not _is_treated(s3)
    # Sensitivity: S3 admitted.
    assert _is_treated(s3, include_s3=True)
    assert _is_treated(s1, include_s3=True)


def test_new_snapshot_fields_exist():
    fields = SnapshotMetrics.model_fields
    for f in (
        "max_cyclomatic_complexity",
        "pct_functions_cc_gt10",
        "p95_function_nloc",
        "avg_params_per_function",
        "comment_density",
        "typed_param_ratio",
        "docstring_coverage",
    ):
        assert f in fields, f
    assert "shifted_snapshots" in RepoRecord.model_fields


def test_sensitivity_and_shifted_md_render():
    cfg = load_study_config()
    lab = f"{cfg.stats.primary_contrast[0]}->{cfg.stats.primary_contrast[1]}"

    def df(did):
        return pd.DataFrame(
            [
                {
                    "test": "wilcoxon",
                    "contrast": lab,
                    "metric": "test_density",
                    "stratum": "all",
                    "did": did,
                    "did_ci_low": did - 0.01,
                    "did_ci_high": did + 0.01,
                }
            ]
        )

    s1 = _sensitivity_s1_md(df(0.06), df(0.05), 116, cfg)
    assert "S1-only" in s1 and "Test density" in s1
    sh = _shifted_treatment_md(df(0.06), {30: df(0.06), 60: df(0.05)}, cfg)
    assert "-30 d" in sh and "-60 d" in sh


def test_signal_records_tool(git_repo, tmp_path):
    now = datetime.now(tz=UTC).replace(microsecond=0)
    _commit(git_repo, tmp_path, "CLAUDE.md", 2, "add claude config", now)
    s1 = detect_s1_signal(git_repo)
    assert s1 is not None
    assert s1.tool == "Claude"
    assert "CLAUDE.md" in s1.description

    _commit(
        git_repo,
        tmp_path,
        "feature.py",
        5,
        "add feature\n\nCo-authored-by: Claude <noreply@anthropic.com>",
        now + timedelta(days=1),
    )
    s2 = detect_s2_signal(git_repo)
    assert s2 is not None
    assert s2.tool == "Claude"
