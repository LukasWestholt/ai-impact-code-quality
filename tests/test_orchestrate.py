"""Tests for orchestration helpers (table materialization, cutoffs)."""

from datetime import UTC, datetime

import pandas as pd

from ai_impact_code_quality_github.orchestrate import (
    _synthetic_cutoffs,
    records_to_snapshots_df,
)
from ai_impact_code_quality_github.snapshot import (
    RepoRecord,
    SnapshotLabel,
    SnapshotMetrics,
    WindowMetrics,
)


def _rec(repo_id, language, *, is_control, treatment, cc):
    snaps = [
        SnapshotMetrics(
            label=SnapshotLabel.T_MINUS_6,
            commit_hash="a",
            avg_cyclomatic_complexity=cc,
            loc_total=1000,
        ),
        SnapshotMetrics(label=SnapshotLabel.T_PLUS_6, commit_hash=None),
    ]
    return RepoRecord(
        repo_id=repo_id,
        language=language,
        is_control=is_control,
        treatment_date=treatment,
        pre_window=WindowMetrics(
            bfr=0.2, avg_churn_per_commit=50, commit_count=5
        ),
        post_window=WindowMetrics(
            bfr=0.1, avg_churn_per_commit=30, commit_count=8
        ),
        snapshots=snaps,
    )


def test_records_to_snapshots_df_shape():
    rec = _rec(
        "o/r",
        "python",
        is_control=False,
        treatment=datetime(2023, 6, 1, tzinfo=UTC),
        cc=2.0,
    )
    df = records_to_snapshots_df([rec])
    assert len(df) == 2  # one row per snapshot
    assert set(df.snapshot) == {"T-6", "T+6"}
    t6 = df[df.snapshot == "T-6"].iloc[0]
    assert t6.avg_cyclomatic_complexity == 2.0
    assert t6.bfr_pre == 0.2
    assert t6.bfr_post == 0.1
    # missing snapshot has null commit + metrics
    t_plus = df[df.snapshot == "T+6"].iloc[0]
    assert pd.isna(t_plus.commit_hash)


def test_synthetic_cutoffs_per_language_median():
    treated = [
        _rec(
            "t/1",
            "python",
            is_control=False,
            treatment=datetime(2023, 1, 1, tzinfo=UTC),
            cc=1,
        ),
        _rec(
            "t/2",
            "python",
            is_control=False,
            treatment=datetime(2023, 3, 1, tzinfo=UTC),
            cc=1,
        ),
        _rec(
            "t/3",
            "python",
            is_control=False,
            treatment=datetime(2023, 5, 1, tzinfo=UTC),
            cc=1,
        ),
    ]
    cutoffs = _synthetic_cutoffs(treated)
    assert "python" in cutoffs
    # median of Jan/Mar/May 2023 is March
    assert cutoffs["python"].month == 3
    assert cutoffs["python"].year == 2023
