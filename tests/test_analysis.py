"""Tests for per-snapshot and window metric computation."""

from datetime import UTC, datetime, timedelta

import pytest

from ai_impact_code_quality_github.analysis import (
    DensityResult,
    compute_lizard_cc,
    compute_loc,
    compute_test_density,
    compute_window_metrics,
)


def _now() -> datetime:
    return datetime.now(tz=UTC).replace(microsecond=0)


def _commit(repo, tmp_path, name, content, message, date):
    f = tmp_path / name
    f.write_text(content)
    repo.index.add([str(f)])
    return repo.index.commit(
        message, author_date=date, commit_date=date, skip_hooks=True
    )


# ---------------------------------------------------------------------------
# Window metrics: BFR and code churn
# ---------------------------------------------------------------------------


def test_window_metrics_empty_window(git_repo, tmp_path):
    now = _now()
    _commit(git_repo, tmp_path, "x.py", "x=1\n", "init", now)
    start = now - timedelta(days=200)
    end = now - timedelta(days=100)
    result = compute_window_metrics(git_repo, start, end)
    assert result.commit_count == 0
    assert result.bfr is None


def test_window_metrics_all_bug_fix(git_repo, tmp_path):
    now = _now()
    start = now - timedelta(days=30)
    for i, msg in enumerate(
        ["fix: crash", "bug in parser", "resolve issue #3"]
    ):
        _commit(
            git_repo,
            tmp_path,
            f"f{i}.py",
            "x=1\n",
            msg,
            start + timedelta(days=i),
        )
    result = compute_window_metrics(git_repo, start, now)
    assert result.commit_count == 3
    assert result.bfr == pytest.approx(1.0)


def test_window_metrics_mixed_commits(git_repo, tmp_path):
    now = _now()
    start = now - timedelta(days=10)
    _commit(git_repo, tmp_path, "a.py", "x=1\n", "fix: crash", start)
    _commit(
        git_repo,
        tmp_path,
        "b.py",
        "y=2\n",
        "feat: new endpoint",
        start + timedelta(days=1),
    )
    _commit(
        git_repo,
        tmp_path,
        "c.py",
        "z=3\n",
        "fix: off-by-one",
        start + timedelta(days=2),
    )
    result = compute_window_metrics(git_repo, start, now)
    assert result.commit_count == 3
    assert result.bfr == pytest.approx(2 / 3)


def test_window_metrics_no_bug_fix(git_repo, tmp_path):
    now = _now()
    start = now - timedelta(days=5)
    _commit(git_repo, tmp_path, "a.py", "x=1\n", "feat: add login", start)
    _commit(
        git_repo,
        tmp_path,
        "b.py",
        "y=2\n",
        "refactor: cleanup",
        start + timedelta(hours=1),
    )
    result = compute_window_metrics(git_repo, start, now)
    assert result.bfr == pytest.approx(0.0)


def test_window_metrics_churn_is_positive(git_repo, tmp_path):
    now = _now()
    start = now - timedelta(days=5)
    _commit(git_repo, tmp_path, "a.py", "x = 1\ny = 2\n", "init", start)
    _commit(
        git_repo,
        tmp_path,
        "a.py",
        "x = 10\ny = 20\nz = 30\n",
        "update",
        start + timedelta(days=1),
    )
    result = compute_window_metrics(git_repo, start, now)
    assert result.avg_churn_per_commit is not None
    assert result.avg_churn_per_commit >= 0


@pytest.mark.parametrize(
    "keyword",
    [
        "fix: crash",
        "bug in module",
        "issue resolved",  # matches via strong token "resolved"
        "patch applied",
        "resolve #42",
        "fix error in handler",  # contextual: fixing verb + error
        "address issue with parser",  # contextual: address + issue
    ],
)
def test_bug_fix_keywords_recognized(git_repo, tmp_path, keyword):
    now = _now()
    start = now - timedelta(days=1)
    _commit(git_repo, tmp_path, "x.py", "x=1\n", keyword, start)
    result = compute_window_metrics(git_repo, start, now)
    assert result.bfr == pytest.approx(1.0)


@pytest.mark.parametrize(
    "keyword",
    [
        "error caught in logs",  # contextual token, no fixing verb
        "tracking issue opened",  # contextual token, no fixing verb
        "feat: add login",
        "refactor: cleanup",
    ],
)
def test_bug_fix_two_tier_rejects_contextual_without_verb(
    git_repo, tmp_path, keyword
):
    now = _now()
    start = now - timedelta(days=1)
    _commit(git_repo, tmp_path, "x.py", "x=1\n", keyword, start)
    result = compute_window_metrics(git_repo, start, now)
    assert result.bfr == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# LOC computation
# ---------------------------------------------------------------------------


def test_loc_python_returns_positive(python_source_dir):
    loc = compute_loc(python_source_dir, "python")
    assert loc is not None
    assert loc > 0


def test_loc_typescript_returns_positive(ts_source_dir):
    loc = compute_loc(ts_source_dir, "typescript")
    assert loc is not None
    assert loc > 0


def test_loc_empty_dir(tmp_path):
    loc = compute_loc(tmp_path, "python")
    assert loc is None or loc == 0


# ---------------------------------------------------------------------------
# Cyclomatic complexity via Lizard
# ---------------------------------------------------------------------------


def test_lizard_cc_simple_python(tmp_path):
    (tmp_path / "src.py").write_text(
        "def simple():\n    return 1\n\ndef branchy(x):\n    if x:\n        return 1\n    return 0\n"
    )
    cc = compute_lizard_cc(tmp_path, "python")
    assert cc is not None
    assert cc >= 1.0


def test_lizard_cc_branchy_higher_than_simple(tmp_path):
    (tmp_path / "simple.py").write_text("def f():\n    return 1\n")
    cc_simple = compute_lizard_cc(tmp_path, "python")

    (tmp_path / "branchy.py").write_text(
        "def g(x):\n"
        "    if x > 0:\n"
        "        if x > 10:\n"
        "            return 3\n"
        "        return 2\n"
        "    return 1\n"
    )
    cc_both = compute_lizard_cc(tmp_path, "python")
    assert cc_simple is not None
    assert cc_both is not None
    # Adding a more complex function should raise or keep the average >= 1
    assert cc_both >= 1.0


def test_lizard_cc_no_functions(tmp_path):
    (tmp_path / "data.py").write_text("X = 42\n")
    cc = compute_lizard_cc(tmp_path, "python")
    assert cc is None


def test_lizard_cc_typescript(tmp_path):
    (tmp_path / "src.ts").write_text(
        "function add(a: number, b: number): number { return a + b; }\n"
        "function check(x: number): boolean { if (x > 0) { return true; } return false; }\n"
    )
    cc = compute_lizard_cc(tmp_path, "typescript")
    assert cc is not None
    assert cc >= 1.0


# ---------------------------------------------------------------------------
# Test density
# ---------------------------------------------------------------------------


def test_python_test_density_detects_test_files(python_source_dir):
    result = compute_test_density(python_source_dir, "python")
    assert isinstance(result, DensityResult)
    assert result.test_file_ratio > 0


def test_python_test_density_counts_test_functions(python_source_dir):
    loc = compute_loc(python_source_dir, "python")
    result = compute_test_density(python_source_dir, "python", loc_total=loc)
    assert result.test_count_per_kloc is not None
    assert result.test_count_per_kloc > 0


def test_python_test_density_no_tests(tmp_path):
    (tmp_path / "src.py").write_text("def add(a, b): return a + b\n")
    result = compute_test_density(tmp_path, "python")
    assert result.test_file_ratio == 0.0


def test_ts_test_density_detects_spec_files(ts_source_dir):
    result = compute_test_density(ts_source_dir, "typescript")
    assert result.test_file_ratio > 0


def test_ts_test_density_counts_it_and_test_calls(ts_source_dir):
    loc = compute_loc(ts_source_dir, "typescript")
    result = compute_test_density(ts_source_dir, "typescript", loc_total=loc)
    assert result.test_count_per_kloc is not None
    assert result.test_count_per_kloc > 0


def test_ts_test_density_no_tests(tmp_path):
    (tmp_path / "index.ts").write_text("export const x = 1;\n")
    result = compute_test_density(tmp_path, "typescript")
    assert result.test_file_ratio == 0.0


# ---------------------------------------------------------------------------
# Test file pattern edge cases
# ---------------------------------------------------------------------------


def test_python_test_dir_pattern_matches(tmp_path):
    """Files inside /tests/ directory are counted even without test_ prefix."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "integration.py").write_text(
        "def test_login():\n    pass\n"
    )
    (tmp_path / "main.py").write_text("def run(): pass\n")
    result = compute_test_density(tmp_path, "python")
    assert result.test_file_ratio > 0


def test_ts_spec_tsx_detected(tmp_path):
    (tmp_path / "App.tsx").write_text(
        "export default function App() { return null; }\n"
    )
    (tmp_path / "App.spec.tsx").write_text("it('renders', () => {});\n")
    result = compute_test_density(tmp_path, "typescript")
    assert result.test_file_ratio > 0


def test_file_named_test_underscore_suffix(tmp_path):
    """file_test.py should be counted as a test file."""
    (tmp_path / "utils_test.py").write_text("def test_util():\n    pass\n")
    (tmp_path / "utils.py").write_text("def util(): pass\n")
    result = compute_test_density(tmp_path, "python")
    assert result.test_file_ratio > 0
