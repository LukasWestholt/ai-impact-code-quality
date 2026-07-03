"""Tests for snapshot commit resolution algorithm."""

from datetime import UTC, datetime, timedelta

from ai_impact_code_quality_github.snapshot import (
    SnapshotLabel,
    compute_snapshot_commits,
    first_commit_on_or_after,
    last_commit_before,
)


def _now() -> datetime:
    return datetime.now(tz=UTC).replace(microsecond=0)


def _make_commit(repo, tmp_path, name, content, message, date):
    f = tmp_path / name
    f.write_text(content)
    repo.index.add([str(f)])
    return repo.index.commit(
        message, author_date=date, commit_date=date, skip_hooks=True
    )


def test_last_commit_before_returns_correct(dated_repo):
    repo, commits, treatment_date = dated_repo
    result = last_commit_before(repo, treatment_date)
    assert result is not None
    result_date = datetime.fromtimestamp(result.committed_date, tz=UTC)
    assert result_date < treatment_date


def test_last_commit_before_none_when_all_commits_after(git_repo, tmp_path):
    future = _now() + timedelta(days=10)
    _make_commit(git_repo, tmp_path, "x.py", "x=1\n", "init", future)
    result = last_commit_before(git_repo, _now() - timedelta(days=365))
    assert result is None


def test_first_commit_on_or_after_returns_correct(dated_repo):
    repo, commits, treatment_date = dated_repo
    result = first_commit_on_or_after(repo, treatment_date)
    assert result is not None
    result_date = datetime.fromtimestamp(result.committed_date, tz=UTC)
    assert result_date >= treatment_date


def test_first_commit_on_or_after_none_when_no_future_commits(
    git_repo, tmp_path
):
    past = _now() - timedelta(days=10)
    _make_commit(git_repo, tmp_path, "x.py", "x=1\n", "init", past)
    result = first_commit_on_or_after(git_repo, _now() + timedelta(days=1))
    assert result is None


def test_first_commit_on_or_after_exact_boundary(git_repo, tmp_path):
    """A commit exactly on the boundary date must be returned."""
    exact = datetime(2023, 6, 21, 12, 0, 0, tzinfo=UTC)
    _make_commit(git_repo, tmp_path, "x.py", "x=1\n", "exact", exact)
    result = first_commit_on_or_after(git_repo, exact)
    assert result is not None
    assert datetime.fromtimestamp(result.committed_date, tz=UTC) == exact


def test_compute_snapshot_commits_all_four_present(dated_repo):
    repo, commits, treatment_date = dated_repo
    snapshots = compute_snapshot_commits(repo, treatment_date)

    assert set(snapshots.keys()) == {
        SnapshotLabel.T_MINUS_6,
        SnapshotLabel.T_MINUS_1,
        SnapshotLabel.T_PLUS_1,
        SnapshotLabel.T_PLUS_6,
    }
    for label, commit in snapshots.items():
        assert commit is not None, f"Expected commit for {label}"


def test_compute_snapshot_ordering(dated_repo):
    """T-6 < T-1 < treatment < T+1 <= T+6."""
    repo, _, treatment_date = dated_repo
    snapshots = compute_snapshot_commits(repo, treatment_date)

    def ts(label):
        c = snapshots[label]
        return datetime.fromtimestamp(c.committed_date, tz=UTC) if c else None

    t_m6 = ts(SnapshotLabel.T_MINUS_6)
    t_m1 = ts(SnapshotLabel.T_MINUS_1)
    t_p1 = ts(SnapshotLabel.T_PLUS_1)
    t_p6 = ts(SnapshotLabel.T_PLUS_6)

    assert t_m6 < t_m1
    assert t_m1 < treatment_date
    assert t_p1 >= treatment_date
    assert t_p6 >= t_p1


def test_t_minus_1_strictly_before_treatment(dated_repo):
    repo, _, treatment_date = dated_repo
    snapshots = compute_snapshot_commits(repo, treatment_date)
    t_m1 = snapshots[SnapshotLabel.T_MINUS_1]
    assert t_m1 is not None
    assert datetime.fromtimestamp(t_m1.committed_date, tz=UTC) < treatment_date


def test_t_plus_1_on_or_after_treatment(dated_repo):
    repo, _, treatment_date = dated_repo
    snapshots = compute_snapshot_commits(repo, treatment_date)
    t_p1 = snapshots[SnapshotLabel.T_PLUS_1]
    assert t_p1 is not None
    assert datetime.fromtimestamp(t_p1.committed_date, tz=UTC) >= treatment_date


def test_snapshot_returns_none_for_missing_t_minus_6(git_repo, tmp_path):
    """When there are no commits in the T-6 window, that snapshot is None."""
    now = _now()
    recent = now - timedelta(days=10)
    _make_commit(git_repo, tmp_path, "x.py", "x=1\n", "init", recent)

    treatment = now - timedelta(days=5)
    snapshots = compute_snapshot_commits(git_repo, treatment)

    assert snapshots[SnapshotLabel.T_MINUS_6] is None
    assert snapshots[SnapshotLabel.T_MINUS_1] is not None


def test_compute_snapshot_uses_signal_commit_as_t_plus_1(git_repo, tmp_path):
    """When signal_commit is provided it must be used as T+1 exactly."""
    now = _now()
    past = now - timedelta(days=10)
    future = now + timedelta(days=200)

    _make_commit(git_repo, tmp_path, "a.py", "a=1\n", "pre", past)
    signal = _make_commit(
        git_repo, tmp_path, "CLAUDE.md", "# claude\n", "add claude", now
    )
    _make_commit(git_repo, tmp_path, "b.py", "b=1\n", "post", future)

    # Use a treatment date slightly before the signal commit so that
    # first_commit_on_or_after would normally resolve to the signal commit,
    # but we pass it explicitly to verify the parameter is honoured.
    treatment = now - timedelta(seconds=1)
    snapshots = compute_snapshot_commits(
        git_repo, treatment, signal_commit=signal
    )

    assert snapshots[SnapshotLabel.T_PLUS_1] is signal


def test_compute_snapshot_signal_commit_bypasses_date_lookup(
    git_repo, tmp_path
):
    """Even with an earlier treatment date, signal_commit wins over date scan."""
    now = _now()
    early = now - timedelta(days=300)
    mid = now - timedelta(days=100)
    late = now + timedelta(days=200)

    _make_commit(git_repo, tmp_path, "a.py", "a=1\n", "old", early)
    _make_commit(git_repo, tmp_path, "marker.md", "x\n", "pinned", mid)
    _make_commit(git_repo, tmp_path, "c.py", "c=1\n", "newest", late)

    # treatment_date is in the past so first_commit_on_or_after would
    # return 'pinned' anyway, but we pass an *older* commit as
    # signal_commit to confirm the override is used, not the date scan.
    older = _make_commit(
        git_repo, tmp_path, "x.py", "x\n", "override", early - timedelta(1)
    )
    # Reload so iter_commits reflects the new commit
    snapshots = compute_snapshot_commits(git_repo, mid, signal_commit=older)

    assert snapshots[SnapshotLabel.T_PLUS_1] is older
