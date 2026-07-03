"""Unit tests for the statistics module against hand-computed values."""

import numpy as np

from ai_impact_code_quality_github.snapshot import (
    RepoRecord,
    SnapshotLabel,
    SnapshotMetrics,
    WindowMetrics,
)
from ai_impact_code_quality_github.stats import (
    _did_2x2,
    cliffs_delta,
    run_stats,
)
from ai_impact_code_quality_github.study_config import load_study_config

_LABELS = [
    SnapshotLabel.T_MINUS_6,
    SnapshotLabel.T_MINUS_1,
    SnapshotLabel.T_PLUS_1,
    SnapshotLabel.T_PLUS_6,
]


def _rec(repo_id, language, *, is_control, values, bfr):
    """Build a RepoRecord; *values* = (t6, t1, tp1, tp6) applied to all metrics."""
    snaps = []
    for label, v in zip(_LABELS, values, strict=True):
        snaps.append(
            SnapshotMetrics(
                label=label,
                commit_hash="c",
                avg_cyclomatic_complexity=v,
                loc_total=1000,
                lint_warnings_per_kloc=v,
                test_density=v,
                test_file_ratio=v,
                test_count_per_kloc=v,
            )
        )
    pre_bfr, post_bfr = bfr
    return RepoRecord(
        repo_id=repo_id,
        language=language,
        is_control=is_control,
        snapshots=snaps,
        pre_window=WindowMetrics(
            bfr=pre_bfr, avg_churn_per_commit=pre_bfr * 100, commit_count=10
        ),
        post_window=WindowMetrics(
            bfr=post_bfr, avg_churn_per_commit=post_bfr * 100, commit_count=20
        ),
    )


def test_cliffs_delta_extremes():
    post = np.array([3.0, 4.0, 5.0])
    pre = np.array([1.0, 1.0, 1.0])
    assert cliffs_delta(post, pre) == 1.0
    assert cliffs_delta(pre, post) == -1.0
    assert cliffs_delta(post, post) == 0.0


def _cohort():
    # Treated: T-6=1 -> T+6=3 (delta +2). Control: T-6=1 -> T+6=2 (delta +1).
    treated = [
        _rec(
            f"t/{i}",
            "python",
            is_control=False,
            values=(1.0, 1.0, 2.0, 3.0),
            bfr=(0.3, 0.1),
        )
        for i in range(4)
    ]
    control = [
        _rec(
            f"c/{i}",
            "python",
            is_control=True,
            values=(1.0, 1.0, 1.5, 2.0),
            bfr=(0.3, 0.25),
        )
        for i in range(4)
    ]
    return treated + control


def test_did_2x2_hand_computed():
    records = _cohort()
    # primary contrast T-6 <-> T+6: treated delta=2, control delta=1 -> DiD=1
    did = _did_2x2(records, "avg_cyclomatic_complexity", ("T-6", "T+6"))
    assert did == 1.0


def test_run_stats_shape_and_bh():
    cfg = load_study_config()
    cfg.stats.bootstrap_resamples = 200  # keep the test fast
    df = run_stats(_cohort(), cfg)
    # Expected columns present
    for col in [
        "metric",
        "contrast",
        "stratum",
        "test",
        "p_raw",
        "p_adj",
        "effect_size",
        "did",
    ]:
        assert col in df.columns
    # Wilcoxon rows exist for the primary contrast on treated CC, with DiD=1
    cc = df[
        (df.metric == "avg_cyclomatic_complexity")
        & (df.contrast == "T-6->T+6")
        & (df.stratum == "python")
        & (df.test == "wilcoxon")
    ]
    assert len(cc) == 1
    assert cc.iloc[0]["did"] == 1.0
    # BH-adjusted p is populated for valid wilcoxon families
    wil = df[(df.test == "wilcoxon") & df.p_raw.notna()]
    assert wil["p_adj"].notna().any()
    # Mann-Whitney RQ3 rows exist
    assert (df.test == "mannwhitney").any()
    # Covariate-adjusted regression DiD column present
    assert "regression_did_adj" in df.columns
