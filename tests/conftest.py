"""Shared pytest fixtures for git-based tests."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import git
import pytest


def _make_commit(
    repo: git.Repo,
    tmp_path: Path,
    filename: str,
    content: str,
    message: str,
    date: datetime,
) -> git.Commit:
    """Write a file, stage it, and commit with an explicit date."""
    f = tmp_path / filename
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(content)
    repo.index.add([str(f)])
    return repo.index.commit(
        message,
        author_date=date,
        commit_date=date,
        skip_hooks=True,
    )


@pytest.fixture
def git_repo(tmp_path: Path) -> git.Repo:
    """Empty git repo with user config set."""
    repo = git.Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test User")
        cfg.set_value("user", "email", "test@example.com")
    return repo


@pytest.fixture
def dated_repo(tmp_path: Path):
    """Repo with six commits spread across ~14 months.

    Commit dates (relative to now in UTC):
        c0  -400 days  ("old baseline")
        c1  -300 days
        c2  -200 days  ← T-6 target area (~180 days before treatment at -5d)
        c3  -100 days  ← T-1 (just before treatment)
        c4   -10 days  ← T+1 (just after treatment at -5 days)
        c5  +200 days  ← T+6 target area (treatment+180 = +175d, so +200 covers it)

    treatment_date is set at -5 days from now (UTC).
    """
    repo = git.Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test User")
        cfg.set_value("user", "email", "test@example.com")

    now = datetime.now(tz=UTC).replace(microsecond=0)
    offsets = [-400, -300, -200, -100, -10, 200]
    commits = []
    for i, delta in enumerate(offsets):
        d = now + timedelta(days=delta)
        c = _make_commit(
            repo, tmp_path, f"file_{i}.py", f"x = {i}\n", f"commit {i}", d
        )
        commits.append(c)

    treatment_date = now + timedelta(days=-5)
    return repo, commits, treatment_date


@pytest.fixture
def python_source_dir(tmp_path: Path) -> Path:
    """A directory with Python source files including test files."""
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()

    (tmp_path / "src" / "main.py").write_text(
        "def add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a * b\n"
    )
    (tmp_path / "src" / "utils.py").write_text("def helper():\n    pass\n")
    (tmp_path / "tests" / "test_main.py").write_text(
        "def test_add():\n    assert 1 + 1 == 2\n\ndef test_mul():\n    assert 2 * 3 == 6\n"
    )
    (tmp_path / "tests" / "test_utils.py").write_text(
        "def test_helper():\n    pass\n"
    )
    return tmp_path


@pytest.fixture
def ts_source_dir(tmp_path: Path) -> Path:
    """A directory with TypeScript source files including test files."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.ts").write_text(
        "export function add(a: number, b: number): number { return a + b; }\n"
    )
    (tmp_path / "src" / "utils.ts").write_text(
        "export function noop(): void {}\n"
    )
    (tmp_path / "src" / "main.test.ts").write_text(
        "it('adds', () => { expect(1 + 1).toBe(2); });\n"
        "test('also adds', () => { expect(2 + 2).toBe(4); });\n"
    )
    (tmp_path / "src" / "utils.spec.ts").write_text("it('noop', () => {});\n")
    return tmp_path
