"""Per-snapshot and per-window metric computation.

All metrics that operate on file content (complexity, LOC, lint, test density)
receive a *repo_path* pointing to the checked-out snapshot directory.

Window metrics (BFR, code churn) receive the git.Repo object and a date range.

Tool pinning rules (enforced in this module):
  - Lizard: primary cyclomatic complexity tool (cross-language).
  - ruff  : Python lint warnings, run with --isolated and fixed --select
             so the repo's own ruff.toml cannot affect the count.
  - cloc  : primary LOC counter; falls back to radon if not installed.
  - ESLint: TypeScript lint, requires Node.js; NaN returned if absent.
"""

import ast
import contextlib
import json
import logging
import re
import subprocess
import tempfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import git
import lizard
import numpy as np
from pydantic import BaseModel
from radon.raw import analyze as radon_analyze

from ai_impact_code_quality_github.api.search import StarRecord
from ai_impact_code_quality_github.snapshot import (
    StarGrowthResult,
    WindowMetrics,
)

logger = logging.getLogger(__name__)

_MIN_GROWTH_POINTS = 2  # minimum records needed per window to fit a slope


# ---------------------------------------------------------------------------
# Star growth (OLS slope before/after treatment date)
# ---------------------------------------------------------------------------


def _ols_slope(points: list[tuple[float, float]]) -> float | None:
    """Return OLS slope (y per x-unit) for a sequence of (x, y) points."""
    n = len(points)
    if n < _MIN_GROWTH_POINTS:
        return None
    sx = sum(x for x, _ in points)
    sy = sum(y for _, y in points)
    sxy = sum(x * y for x, y in points)
    sxx = sum(x * x for x, _ in points)
    denom = n * sxx - sx * sx
    if denom == 0:
        return None
    return (n * sxy - sx * sy) / denom


def compute_star_growth(
    records: list[StarRecord],
    treatment_date: datetime,
) -> StarGrowthResult | None:
    """Return OLS star-growth slopes (stars/day) before/after *treatment_date*.

    Splits the sampled star history at the treatment date, fits a
    least-squares line through each window, and returns the slopes with
    their ratio (post / pre).  Returns None when either window has fewer
    than two points.
    """
    pre = [r for r in records if r.date < treatment_date]
    post = [r for r in records if r.date >= treatment_date]

    def to_xy(recs: list[StarRecord]) -> list[tuple[float, float]]:
        t0 = recs[0].date
        return [
            ((r.date - t0).total_seconds() / 86400, float(r.count))
            for r in recs
        ]

    pre_slope = (
        _ols_slope(to_xy(pre)) if len(pre) >= _MIN_GROWTH_POINTS else None
    )
    post_slope = (
        _ols_slope(to_xy(post)) if len(post) >= _MIN_GROWTH_POINTS else None
    )

    if pre_slope is None or post_slope is None:
        return None

    growth_ratio = post_slope / pre_slope if pre_slope > 0 else None
    return StarGrowthResult(
        pre_slope_per_day=pre_slope,
        post_slope_per_day=post_slope,
        growth_ratio=growth_ratio,
    )


# ---------------------------------------------------------------------------
# Bug-fix keyword classifier (Mockus & Votta)
# ---------------------------------------------------------------------------
# Two-tier classifier (mirrors config.yaml `bugfix`): strong tokens match alone;
# contextual tokens (issue/error) count only with a fixing-verb context, which
# cuts false positives like "fixed the issue tracker link" vs "tracking issue".
_BUGFIX_STRONG_RE = re.compile(r"\b(fix|bug|patch|resolve)\w*", re.IGNORECASE)
_BUGFIX_CONTEXTUAL_RE = re.compile(
    r"\b(fix\w*|resolv\w*|address\w*|patch\w*)\s+\w*\s*(issue|error)s?\b",
    re.IGNORECASE,
)


def is_bug_fix(message: str) -> bool:
    """Classify a commit message as bug-fixing (two-tier keyword rule)."""
    return bool(
        _BUGFIX_STRONG_RE.search(message)
        or _BUGFIX_CONTEXTUAL_RE.search(message)
    )


# ---------------------------------------------------------------------------
# Test file / function patterns
# ---------------------------------------------------------------------------
_PY_TEST_FILE = re.compile(r"(^|/)test_[^/]+\.py$|[^/]+_test\.py$")
_PY_TEST_DIR = re.compile(r"/(tests?)/")
_PY_TEST_FUNC = re.compile(r"^\s*def test_", re.MULTILINE)

_TS_TEST_FILE = re.compile(r"\.(test|spec)\.(ts|tsx)$")
_TS_TEST_FUNC = re.compile(r"\b(it|test)\s*\(", re.MULTILINE)

# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------

_MIN_PARTS = 2  # expected parts in git log --format output


class LintResult(BaseModel):
    """Lint warning counts from ruff or eslint."""

    warnings_count: int = 0
    warnings_per_kloc: float | None = None
    parse_error: bool = False


class DensityResult(BaseModel):
    """Test file ratio, test function density, and test LOC density."""

    test_file_ratio: float = 0.0
    test_count_per_kloc: float | None = None
    test_density: float | None = None


# ---------------------------------------------------------------------------
# Window metrics (operate on git history within a date range)
# ---------------------------------------------------------------------------

# Files whose churn is machine-generated, not authored code: dependency
# lockfiles + vendored/built/minified artifacts. Excluded from "code churn".
_LOCKFILE_NAMES = frozenset(
    {
        "package-lock.json",
        "npm-shrinkwrap.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "bun.lockb",
        "poetry.lock",
        "pipfile.lock",
        "uv.lock",
        "pdm.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
        "flake.lock",
    }
)
_GENERATED_SUFFIXES = (".min.js", ".min.css", ".map", ".lock", ".snap")
_GENERATED_DIR_PARTS = (
    "node_modules/",
    "vendor/",
    "/dist/",
    "/build/",
    "__snapshots__/",
    ".yarn/",
    "third_party/",
    "site-packages/",
)


def _is_non_code_churn(path: str) -> bool:
    """Return True if *path* is a lockfile or generated/vendored artifact.

    git rename diffs appear as "old => new"; we test the post-rename path.
    """
    p = path.rsplit(" => ", maxsplit=1)[-1].strip("{} ").lower().lstrip("/")
    name = p.rsplit("/", 1)[-1]
    if name in _LOCKFILE_NAMES or p.endswith(_GENERATED_SUFFIXES):
        return True
    framed = f"/{p}/"
    return any(part in framed for part in _GENERATED_DIR_PARTS)


def _commit_churn(commit: git.Commit) -> tuple[int, int]:
    """Return (code_churn, total_churn) for a commit.

    Non-code files are excluded from the code figure; uses per-file stats
    (same diff cost as .total).
    """
    code = 0
    total = 0
    for path, fstat in commit.stats.files.items():
        churn = fstat.get("insertions", 0) + fstat.get("deletions", 0)
        total += churn
        if not _is_non_code_churn(str(path)):
            code += churn
    return code, total


def compute_window_metrics(
    repo: git.Repo,
    start_date: datetime,
    end_date: datetime,
) -> WindowMetrics:
    """Compute BFR and code churn for commits in [start_date, end_date].

    Iterates newest-first and stops when it passes start_date. Per-commit churn
    is stored as series (code-only and total) so any future churn definition is
    a stats-only recompute, no re-clone needed.
    """
    total = 0
    bug_fix = 0
    code_series: list[int] = []
    total_series: list[int] = []

    for commit in repo.iter_commits():
        cdate = datetime.fromtimestamp(commit.committed_date, tz=UTC)
        if cdate < start_date:
            break
        if cdate > end_date:
            continue
        total += 1
        if is_bug_fix(str(commit.message)):
            bug_fix += 1
        code, tot = _commit_churn(commit)
        code_series.append(code)
        total_series.append(tot)

    if total == 0:
        return WindowMetrics(commit_count=0)

    # Headline churn = CODE churn (lockfiles/vendored/generated excluded), and
    # the median over commits, robust to the few remaining giant commits. Mean
    # and total-churn series kept for transparency / future redefinitions.
    return WindowMetrics(
        bfr=bug_fix / total,
        avg_churn_per_commit=sum(code_series) / total,
        median_churn_per_commit=median(code_series),
        code_churn_series=code_series,
        total_churn_series=total_series,
        commit_count=total,
    )


# ---------------------------------------------------------------------------
# LOC counting
# ---------------------------------------------------------------------------


def compute_loc(repo_path: Path, language: str) -> int | None:
    """Return non-blank, non-comment LOC.

    Uses cloc when available; falls back to radon sloc for Python or a
    simple line count for TypeScript.
    """
    loc = _loc_cloc(repo_path, language)
    if loc is not None:
        return loc
    return _loc_fallback(repo_path, language)


def _loc_cloc(repo_path: Path, language: str) -> int | None:
    lang_map = {"python": "Python", "typescript": "TypeScript"}
    cloc_lang = lang_map.get(language.lower())
    if cloc_lang is None:
        return None
    try:
        result = subprocess.run(  # noqa: S603
            ["cloc", "--json", f"--include-lang={cloc_lang}", str(repo_path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        data = json.loads(result.stdout)
        return data.get(cloc_lang, {}).get("code")
    except FileNotFoundError:
        logger.debug("cloc not available; using fallback LOC counter")
        return None
    except (subprocess.TimeoutExpired, json.JSONDecodeError, KeyError) as exc:
        logger.warning("cloc error on %s: %s", repo_path, exc)
        return None


def _loc_fallback(repo_path: Path, language: str) -> int:
    """Radon sloc for Python, newline count for TypeScript."""
    if language.lower() == "python":
        return _loc_fallback_files(repo_path.rglob("*.py"), "python")

    return _loc_fallback_files(
        (p for ext in ("*.ts", "*.tsx") for p in repo_path.rglob(ext)),
        "typescript",
    )


def loc_for_files(files: list[Path], language: str) -> int | None:
    """Non-blank, non-comment LOC across a fixed set of files.

    Uses cloc when available; falls back to radon (Python) or a simple line
    count (TypeScript), mirroring :func:`compute_loc`.  Returns 0 for an empty
    list so callers can treat "no matching files" as zero LOC.
    """
    if not files:
        return 0
    loc = _cloc_files(files)
    if loc is not None:
        return loc
    return _loc_fallback_files(files, language)


def _cloc_files(files: list[Path]) -> int | None:
    """Total cloc 'code' lines across *files*, passed via --list-file."""
    list_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".txt", delete=False, encoding="utf-8"
        ) as fh:
            fh.write("\n".join(str(f) for f in files))
            list_path = fh.name
        result = subprocess.run(  # noqa: S603
            ["cloc", "--json", f"--list-file={list_path}"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        data = json.loads(result.stdout)
        return data.get("SUM", {}).get("code")
    except FileNotFoundError:
        logger.debug("cloc not available; using fallback LOC counter")
        return None
    except (subprocess.TimeoutExpired, json.JSONDecodeError, KeyError) as exc:
        logger.warning("cloc error on test file list: %s", exc)
        return None
    finally:
        if list_path is not None:
            with contextlib.suppress(OSError):
                Path(list_path).unlink()


def _loc_fallback_files(files: Iterable[Path], language: str) -> int:
    """Radon sloc for Python, newline count for TypeScript, over *files*."""
    total = 0
    if language.lower() == "python":
        for p in files:
            with contextlib.suppress(Exception):
                total += radon_analyze(p.read_text(errors="replace")).sloc
        return total

    for p in files:
        with contextlib.suppress(Exception):
            for line in p.read_text(errors="replace").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("//"):
                    total += 1
    return total


# ---------------------------------------------------------------------------
# Cyclomatic complexity via Lizard (cross-language primary tool)
# ---------------------------------------------------------------------------


_LIZARD_EXT = {"python": [".py"], "typescript": [".ts", ".tsx"]}
_CC_TAIL_THRESHOLD = 10  # functions above this CC are "complex" (McCabe)


def compute_lizard_cc(repo_path: Path, language: str) -> float | None:
    """Average cyclomatic complexity across all source functions via Lizard."""
    return compute_lizard_metrics(repo_path, language)[
        "avg_cyclomatic_complexity"
    ]


def compute_lizard_metrics(
    repo_path: Path, language: str
) -> dict[str, float | None]:
    """Per-function complexity stats via Lizard (one pass over source files).

    Returns the mean CC plus the tail metrics that the mean hides: the worst
    function (max CC), the share of overly-complex functions, the 95th-pct
    function length, and the average parameter count.
    """
    keys = (
        "avg_cyclomatic_complexity",
        "max_cyclomatic_complexity",
        "pct_functions_cc_gt10",
        "p95_function_nloc",
        "avg_params_per_function",
    )
    ccs: list[float] = []
    nlocs: list[int] = []
    params: list[int] = []
    for ext in _LIZARD_EXT.get(language.lower(), [".py"]):
        for fp in repo_path.rglob(f"*{ext}"):
            with contextlib.suppress(Exception):
                result = lizard.analyze_file(str(fp))
                for f in result.function_list:
                    ccs.append(f.cyclomatic_complexity)
                    nlocs.append(f.nloc)
                    params.append(
                        getattr(f, "parameter_count", None) or len(f.parameters)
                    )
    if not ccs:
        return dict.fromkeys(keys)
    n = len(ccs)
    return {
        "avg_cyclomatic_complexity": sum(ccs) / n,
        "max_cyclomatic_complexity": float(max(ccs)),
        "pct_functions_cc_gt10": sum(c > _CC_TAIL_THRESHOLD for c in ccs) / n,
        "p95_function_nloc": float(np.percentile(nlocs, 95)),
        "avg_params_per_function": sum(params) / len(params),
    }


def compute_annotation_metrics(
    repo_path: Path, language: str
) -> dict[str, float | None]:
    """Type-annotation + docstring coverage (Python only).

    TypeScript has no stdlib parser; a robust TS type-coverage needs the tsc
    API (out of scope), so this returns None for TS.
    """
    if language.lower() != "python":
        return {"typed_param_ratio": None, "docstring_coverage": None}
    total_params = annotated = total_funcs = documented = 0
    for fp in repo_path.rglob("*.py"):
        with contextlib.suppress(Exception):
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
            for node in ast.walk(tree):
                if not isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    continue
                total_funcs += 1
                if ast.get_docstring(node):
                    documented += 1
                a = node.args
                for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs):
                    if arg.arg in ("self", "cls"):
                        continue
                    total_params += 1
                    if arg.annotation is not None:
                        annotated += 1
    return {
        "typed_param_ratio": annotated / total_params if total_params else None,
        "docstring_coverage": documented / total_funcs if total_funcs else None,
    }


# ---------------------------------------------------------------------------
# Lint warnings
# ---------------------------------------------------------------------------


def compute_lint_warnings(
    repo_path: Path,
    language: str,
    loc_total: int | None = None,
) -> LintResult:
    """Run the language-appropriate linter; return normalised warning counts."""
    if language.lower() == "python":
        return _ruff_lint(repo_path, loc_total)
    if language.lower() == "typescript":
        return _eslint_lint(repo_path, loc_total)
    return LintResult(parse_error=True)


def _ruff_lint(repo_path: Path, loc_total: int | None) -> LintResult:
    """Run ruff with a fixed ruleset, ignoring the repo's own config."""
    try:
        result = subprocess.run(  # noqa: S603
            [
                "ruff",
                "check",
                "--output-format=json",
                "--no-cache",
                "--isolated",
                "--select",
                "E,W,F",
                str(repo_path),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        try:
            violations = json.loads(result.stdout)
        except json.JSONDecodeError:
            logger.warning("ruff produced non-JSON output for %s", repo_path)
            return LintResult(parse_error=True)

        count = len(violations)
        per_kloc = (count / loc_total * 1000) if loc_total else None
        return LintResult(warnings_count=count, warnings_per_kloc=per_kloc)
    except FileNotFoundError:
        logger.warning("ruff not found in PATH")
        return LintResult(parse_error=True)
    except subprocess.TimeoutExpired:
        logger.warning("ruff timed out on %s", repo_path)
        return LintResult(parse_error=True)


def _eslint_lint(repo_path: Path, loc_total: int | None) -> LintResult:
    """Run eslint with the project's fixed config (requires Node.js + eslint)."""  # noqa: E501
    fixed_config = Path(__file__).parent / "_eslint_fixed.json"
    if not fixed_config.exists():
        logger.warning(
            "Fixed eslint config not found at %s; TypeScript lint skipped",
            fixed_config,
        )
        return LintResult(parse_error=True)
    try:
        result = subprocess.run(  # noqa: S603
            [
                "npx",
                "--no-install",
                "eslint",
                "--format",
                "json",
                "--no-ignore",
                "--config",
                str(fixed_config),
                str(repo_path),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            return LintResult(parse_error=True)

        count = sum(
            r.get("warningCount", 0) + r.get("errorCount", 0) for r in data
        )
        per_kloc = (count / loc_total * 1000) if loc_total else None
        return LintResult(warnings_count=count, warnings_per_kloc=per_kloc)
    except FileNotFoundError:
        logger.warning("npx/eslint not found in PATH")
        return LintResult(parse_error=True)
    except subprocess.TimeoutExpired:
        logger.warning("eslint timed out on %s", repo_path)
        return LintResult(parse_error=True)


# ---------------------------------------------------------------------------
# Test density
# ---------------------------------------------------------------------------


def compute_test_density(
    repo_path: Path,
    language: str,
    loc_total: int | None = None,
) -> DensityResult:
    """Compute test file ratio and test function count per kloc."""
    if language.lower() == "python":
        return _python_test_density(repo_path, loc_total)
    if language.lower() == "typescript":
        return _ts_test_density(repo_path, loc_total)
    return DensityResult()


def _python_test_density(
    repo_path: Path, loc_total: int | None
) -> DensityResult:
    all_py = list(repo_path.rglob("*.py"))
    if not all_py:
        return DensityResult()

    test_files = [
        p
        for p in all_py
        if _PY_TEST_FILE.search(str(p)) or _PY_TEST_DIR.search(str(p))
    ]
    ratio = len(test_files) / len(all_py)

    test_count = 0
    for tf in test_files:
        with contextlib.suppress(Exception):
            test_count += len(
                _PY_TEST_FUNC.findall(tf.read_text(errors="replace"))
            )

    per_kloc = (test_count / loc_total * 1000) if loc_total else None
    test_loc = loc_for_files(test_files, "python")
    density = (
        test_loc / loc_total if loc_total and test_loc is not None else None
    )
    return DensityResult(
        test_file_ratio=ratio,
        test_count_per_kloc=per_kloc,
        test_density=density,
    )


def _ts_test_density(repo_path: Path, loc_total: int | None) -> DensityResult:
    all_ts = list(repo_path.rglob("*.ts")) + list(repo_path.rglob("*.tsx"))
    if not all_ts:
        return DensityResult()

    test_files = [p for p in all_ts if _TS_TEST_FILE.search(p.name)]
    ratio = len(test_files) / len(all_ts)

    test_count = 0
    for tf in test_files:
        with contextlib.suppress(Exception):
            test_count += len(
                _TS_TEST_FUNC.findall(tf.read_text(errors="replace"))
            )

    per_kloc = (test_count / loc_total * 1000) if loc_total else None
    test_loc = loc_for_files(test_files, "typescript")
    density = (
        test_loc / loc_total if loc_total and test_loc is not None else None
    )
    return DensityResult(
        test_file_ratio=ratio,
        test_count_per_kloc=per_kloc,
        test_density=density,
    )
