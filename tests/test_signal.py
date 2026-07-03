"""Tests for AI adoption signal detection."""

from datetime import UTC, datetime, timedelta

import pytest

from ai_impact_code_quality_github.signal import (
    S1Signal,
    S2Signal,
    S3Signal,
    detect_earliest_signal,
    detect_s1_signal,
    detect_s2_signal,
    detect_s3_signal,
)


def _now() -> datetime:
    return datetime.now(tz=UTC).replace(microsecond=0)


def _commit(repo, tmp_path, name, content, message, date=None):
    if date is None:
        date = _now()
    f = tmp_path / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(content)
    repo.index.add([str(f)])
    return repo.index.commit(
        message, author_date=date, commit_date=date, skip_hooks=True
    )


# ---------------------------------------------------------------------------
# S1 signal
# ---------------------------------------------------------------------------


def test_s1_no_marker_returns_none(git_repo, tmp_path):
    _commit(git_repo, tmp_path, "main.py", "x=1\n", "init")
    assert detect_s1_signal(git_repo) is None


def test_s1_claude_md_detected(git_repo, tmp_path):
    _commit(git_repo, tmp_path, "main.py", "x=1\n", "init")
    _commit(git_repo, tmp_path, "CLAUDE.md", "# guide\n", "add CLAUDE.md")
    signal = detect_s1_signal(git_repo)
    assert signal is not None
    assert isinstance(signal, S1Signal)
    assert "CLAUDE.md" in signal.description


def test_s1_cursorrules_detected(git_repo, tmp_path):
    _commit(git_repo, tmp_path, ".cursorrules", "use tabs\n", "add cursorrules")
    signal = detect_s1_signal(git_repo)
    assert signal is not None
    assert ".cursorrules" in signal.description


def test_s1_copilot_instructions_detected(git_repo, tmp_path):
    _commit(
        git_repo,
        tmp_path,
        ".github/copilot-instructions.md",
        "# instructions\n",
        "add copilot instructions",
    )
    signal = detect_s1_signal(git_repo)
    assert signal is not None
    assert "copilot-instructions" in signal.description


def test_s1_returns_earliest_marker(git_repo, tmp_path):
    """When two markers are present, the earlier one wins."""
    now = _now()
    earlier = now - timedelta(days=30)
    later = now - timedelta(days=5)

    _commit(
        git_repo,
        tmp_path,
        "main.py",
        "x=1\n",
        "init",
        earlier - timedelta(days=10),
    )
    _commit(
        git_repo, tmp_path, ".cursorrules", "x\n", "add cursorrules", earlier
    )
    _commit(git_repo, tmp_path, "CLAUDE.md", "# c\n", "add CLAUDE.md", later)

    signal = detect_s1_signal(git_repo)
    assert signal is not None
    assert ".cursorrules" in signal.description


# ---------------------------------------------------------------------------
# S2 signal
# ---------------------------------------------------------------------------


def test_s2_no_trailer_returns_none(git_repo, tmp_path):
    _commit(git_repo, tmp_path, "f.py", "x=1\n", "normal commit")
    assert detect_s2_signal(git_repo) is None


@pytest.mark.parametrize(
    "trailer,expected_name",
    [
        (
            "Co-authored-by: GitHub Copilot <copilot@github.com>",
            "Copilot",
        ),
        ("Co-authored-by: Claude <claude@anthropic.com>", "Claude"),
        ("Co-authored-by: Aider <aider@example.com>", "Aider"),
    ],
)
def test_s2_coauthor_trailer_detected(
    git_repo, tmp_path, trailer, expected_name
):
    f = tmp_path / "a.py"
    f.write_text("x=1\n")
    git_repo.index.add([str(f)])
    git_repo.index.commit(
        f"feat: add feature\n\n{trailer}",
        author_date=_now(),
        commit_date=_now(),
        skip_hooks=True,
    )
    signal = detect_s2_signal(git_repo)
    assert signal is not None
    assert isinstance(signal, S2Signal)
    assert expected_name in signal.description


def test_s2_returns_earliest_occurrence(git_repo, tmp_path):
    now = _now()
    d1 = now - timedelta(days=60)
    d2 = now - timedelta(days=10)

    _commit(git_repo, tmp_path, "a.py", "x=1\n", "init", d1 - timedelta(days=5))
    _commit(
        git_repo,
        tmp_path,
        "b.py",
        "y=2\n",
        "fix\n\nCo-authored-by: Claude <c@a.com>",
        d1,
    )
    _commit(
        git_repo,
        tmp_path,
        "c.py",
        "z=3\n",
        "feat\n\nCo-authored-by: GitHub Copilot <x@github.com>",
        d2,
    )

    signal = detect_s2_signal(git_repo)
    assert signal is not None
    assert "Claude" in signal.description


# ---------------------------------------------------------------------------
# S3 signal
# ---------------------------------------------------------------------------


def test_s3_keyword_detected(git_repo, tmp_path):
    f = tmp_path / "x.py"
    f.write_text("x=1\n")
    git_repo.index.add([str(f)])
    git_repo.index.commit(
        "feat: AI-generated endpoint",
        author_date=_now(),
        commit_date=_now(),
        skip_hooks=True,
    )
    signal = detect_s3_signal(git_repo)
    assert signal is not None
    assert isinstance(signal, S3Signal)


# ---------------------------------------------------------------------------
# detect_earliest_signal integration
# ---------------------------------------------------------------------------


def test_earliest_signal_prefers_s1_over_s2(git_repo, tmp_path):
    """S1 at an earlier date beats a later S2."""
    now = _now()
    early = now - timedelta(days=90)
    late = now - timedelta(days=10)

    _commit(
        git_repo,
        tmp_path,
        "init.py",
        "x=1\n",
        "init",
        early - timedelta(days=5),
    )
    _commit(git_repo, tmp_path, "CLAUDE.md", "# c\n", "add claude", early)
    f = tmp_path / "feat.py"
    f.write_text("y=2\n")
    git_repo.index.add([str(f)])
    git_repo.index.commit(
        "feat\n\nCo-authored-by: Claude <c@a.com>",
        author_date=late,
        commit_date=late,
        skip_hooks=True,
    )

    signal = detect_earliest_signal(git_repo)
    assert signal is not None
    assert isinstance(signal, S1Signal)


def test_earliest_signal_falls_back_to_s2(git_repo, tmp_path):
    f = tmp_path / "a.py"
    f.write_text("x=1\n")
    git_repo.index.add([str(f)])
    git_repo.index.commit(
        "fix\n\nCo-authored-by: GitHub Copilot <x@github.com>",
        author_date=_now(),
        commit_date=_now(),
        skip_hooks=True,
    )
    signal = detect_earliest_signal(git_repo)
    assert signal is not None
    assert isinstance(signal, S2Signal)


def test_earliest_signal_s3_not_used_by_default(git_repo, tmp_path):
    f = tmp_path / "a.py"
    f.write_text("x=1\n")
    git_repo.index.add([str(f)])
    git_repo.index.commit(
        "feat: AI-generated endpoint",
        author_date=_now(),
        commit_date=_now(),
        skip_hooks=True,
    )
    assert detect_earliest_signal(git_repo) is None
    signal = detect_earliest_signal(git_repo, include_s3=True)
    assert signal is not None
    assert isinstance(signal, S3Signal)


def test_no_signal_in_plain_repo(git_repo, tmp_path):
    _commit(git_repo, tmp_path, "readme.txt", "hello\n", "init")
    assert detect_earliest_signal(git_repo) is None
