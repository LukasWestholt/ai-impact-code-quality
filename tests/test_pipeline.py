"""Unit tests for the reworked pipeline (_process, window validation)."""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from ai_impact_code_quality_github.pipeline import (
    _finalize_inclusion,
    _process,
    _treated_signal_valid,
)
from ai_impact_code_quality_github.snapshot import (
    RepoRecord,
    SnapshotLabel,
    SnapshotMetrics,
    WindowMetrics,
)
from ai_impact_code_quality_github.study_config import load_study_config


def _record_with(*, loc, contributors, commit_count):
    """RepoRecord whose snapshots/windows exercise the post-clone gates."""
    return RepoRecord(
        repo_id="o/r",
        language="python",
        is_control=False,
        contributor_count=contributors,
        snapshots=[
            SnapshotMetrics(
                label=SnapshotLabel.T_MINUS_6, commit_hash="a", loc_total=loc
            )
        ],
        pre_window=WindowMetrics(commit_count=commit_count),
        post_window=WindowMetrics(commit_count=commit_count),
    )


def _cfg_with_paper_gates():
    """Config with binding (paper-like) gate thresholds for testing the logic.

    Non-mutating: load_study_config() is cached/shared, so build a copy.
    """
    cfg = load_study_config()
    new_inc = cfg.inclusion.model_copy(
        update={
            "min_loc": 1000,
            "min_contributors": 2,
            "min_commits_per_month": 1,
        }
    )
    return cfg.model_copy(update={"inclusion": new_inc})


def test_finalize_inclusion_passes_healthy_repo():
    rec = _record_with(loc=5000, contributors=10, commit_count=50)
    assert _finalize_inclusion(rec, _cfg_with_paper_gates()) is None


def test_finalize_inclusion_below_min_loc():
    rec = _record_with(loc=200, contributors=10, commit_count=50)
    assert _finalize_inclusion(rec, _cfg_with_paper_gates()) == "below_min_loc"


def test_finalize_inclusion_below_min_contributors():
    rec = _record_with(loc=5000, contributors=1, commit_count=50)
    assert (
        _finalize_inclusion(rec, _cfg_with_paper_gates())
        == "below_min_contributors"
    )


def test_finalize_inclusion_inactive_window():
    # offset 180d -> need >= 6 commits/window
    rec = _record_with(loc=5000, contributors=10, commit_count=2)
    assert (
        _finalize_inclusion(rec, _cfg_with_paper_gates()) == "inactive_window"
    )


def test_finalize_inclusion_non_binding_defaults_keep_all():
    # The shipped config defaults are non-binding "keep-all" boundaries.
    rec = _record_with(loc=50, contributors=1, commit_count=0)
    assert _finalize_inclusion(rec, load_study_config()) is None


def _cfg_with_doc_gates(**overrides):
    cfg = load_study_config()
    return cfg.model_copy(
        update={"inclusion": cfg.inclusion.model_copy(update=overrides)}
    )


def test_docs_or_config_excluded_when_primary_share_low():
    cfg = _cfg_with_doc_gates(doc_min_primary_share=0.25)
    rec = RepoRecord(
        repo_id="o/r",
        language="python",
        is_control=False,
        snapshots=[
            SnapshotMetrics(
                label=SnapshotLabel.T_MINUS_1,
                commit_hash="a",
                loc_total=500,
                primary_lang_share=0.10,
                non_code_file_ratio=0.2,
            )
        ],
    )
    assert _finalize_inclusion(rec, cfg) == "docs_or_config"


def test_language_switch_excluded_when_enabled():
    cfg = _cfg_with_doc_gates(exclude_language_switch=True)
    rec = RepoRecord(
        repo_id="o/r",
        language="python",
        is_control=False,
        snapshots=[
            SnapshotMetrics(
                label=SnapshotLabel.T_MINUS_6,
                commit_hash="a",
                loc_total=900,
                primary_lang_share=0.9,
                dominant_language="Python",
            ),
            SnapshotMetrics(
                label=SnapshotLabel.T_PLUS_6,
                commit_hash="b",
                loc_total=900,
                primary_lang_share=0.9,
                dominant_language="TypeScript",
            ),
        ],
    )
    assert _finalize_inclusion(rec, cfg) == "language_switch"


_MOCK_METRICS = {
    "avg_cyclomatic_complexity": 1.5,
    "loc_total": 100,
    "lint_warnings_per_kloc": 2.0,
    "test_file_ratio": 0.3,
    "test_count_per_kloc": 5.0,
    "test_density": 0.2,
    "parse_error": False,
}


def _fake_client() -> MagicMock:
    client = MagicMock()
    client.get_repo_metadata.return_value = {
        "created_at": "2015-01-01T00:00:00+00:00",
        "stars": 500,
    }
    client.get_contributors.return_value = ["a", "b", "c"]
    client.get_star_history.return_value = []
    return client


# ---------------------------------------------------------------------------
# Observation-window / signal-at-creation validation
# ---------------------------------------------------------------------------


def test_treated_signal_inside_window_valid():
    cfg = load_study_config()
    treatment = datetime(2023, 6, 1, tzinfo=UTC)
    created = datetime(2018, 1, 1, tzinfo=UTC)
    assert _treated_signal_valid("o/r", treatment, created, cfg) is True


def test_treated_signal_outside_window_rejected():
    cfg = load_study_config()
    treatment = datetime(2026, 1, 1, tzinfo=UTC)  # past observation end
    created = datetime(2018, 1, 1, tzinfo=UTC)
    assert _treated_signal_valid("o/r", treatment, created, cfg) is False


def test_treated_signal_at_creation_rejected():
    cfg = load_study_config()
    treatment = datetime(2023, 6, 1, tzinfo=UTC)
    created = datetime(2023, 6, 1, tzinfo=UTC)  # same day → no baseline
    assert _treated_signal_valid("o/r", treatment, created, cfg) is False


# ---------------------------------------------------------------------------
# _process on a control repo (treatment date supplied)
# ---------------------------------------------------------------------------


def test_process_control_populates_record(dated_repo):
    repo, _commits, treatment_date = dated_repo
    base = RepoRecord(
        repo_id="o/r",
        language="python",
        is_control=True,
        treatment_date=treatment_date,
    )
    cfg = load_study_config()
    store = MagicMock()
    store.get_measurement.return_value = None

    with (
        patch(
            "ai_impact_code_quality_github.pipeline.GitHubAPIClient",
            return_value=_fake_client(),
        ),
        patch(
            "ai_impact_code_quality_github.pipeline.measure_snapshot",
            return_value=dict(_MOCK_METRICS),
        ),
    ):
        rec = _process(
            repo=repo,
            base_record=base,
            language="python",
            include_s3=False,
            cfg=cfg,
            store=store,
            runner=MagicMock(),
        )

    assert len(rec.snapshots) == 4
    assert rec.contributor_count == 3
    assert rec.repo_age_at_treatment_days is not None
    assert rec.repo_age_at_treatment_days > 0
    # At least the snapshots with a resolvable commit carry measured metrics.
    measured = [s for s in rec.snapshots if s.commit_hash is not None]
    assert measured
    assert measured[0].avg_cyclomatic_complexity == pytest.approx(1.5)
    assert measured[0].loc_total == 100
