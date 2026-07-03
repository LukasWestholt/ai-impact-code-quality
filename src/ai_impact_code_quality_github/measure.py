"""Stage 5. Metric measurement via the pinned container image.

``cloc`` / ``ruff`` / ``eslint`` run inside ``mining-tools`` with the source
mounted read-only and ``--network=none``, so metrics can't drift between
snapshots or be influenced by a repo's own config. ``lizard`` and the
test-pattern matching run in-process directly on the host worktree (the same
files the container mounts). Every tool result is cached by
``(repo_id, commit_hash, tool, image_tag)`` so re-runs skip the container.

A single ``cloc --by-file --json`` run yields both the primary-language LOC
total and the test-LOC ratio (``test_density``); only files of the primary
language count, so a stray ``.py`` in a TS repo never pollutes the Python view.
"""

from __future__ import annotations

import contextlib
import json
import logging
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ai_impact_code_quality_github.analysis import (
    _PY_TEST_DIR,
    _PY_TEST_FILE,
    _PY_TEST_FUNC,
    _TS_TEST_FILE,
    _TS_TEST_FUNC,
    compute_annotation_metrics,
    compute_lizard_metrics,
)
from ai_impact_code_quality_github.study_config import resolve_container_runtime

if TYPE_CHECKING:
    from pathlib import Path

    from ai_impact_code_quality_github.storage import Store
    from ai_impact_code_quality_github.study_config import StudyConfig

logger = logging.getLogger(__name__)

_CLOC_LANG = {"python": "Python", "typescript": "TypeScript"}
_CLOC_META_KEYS = {"header", "SUM"}


class ToolRunner:
    """Runs a shell command inside the pinned tool image on a RO worktree."""

    def __init__(self, cfg: StudyConfig) -> None:
        """Resolve the container runtime and image from config."""
        self.runtime = resolve_container_runtime(cfg.tools.container_runtime)
        self.image = cfg.tools.image_tag
        self.timeout = cfg.tools.tool_timeout_seconds

    def run(self, worktree: Path, cmd: str) -> subprocess.CompletedProcess[str]:
        """Run *cmd* in the image with *worktree* mounted read-only at /src."""
        return subprocess.run(  # noqa: S603
            [
                self.runtime,
                "run",
                "--rm",
                "--network=none",
                "-v",
                f"{worktree}:/src:ro",
                self.image,
                cmd,
            ],
            capture_output=True,
            text=True,
            timeout=self.timeout,
            check=False,
        )


@dataclass
class MeasureCtx:
    """Bundles the runner, cache, and commit identity for one measurement."""

    runner: ToolRunner
    store: Store
    repo_id: str
    commit_hash: str


def _is_test_path(path: str, language: str) -> bool:
    if language == "python":
        return bool(_PY_TEST_FILE.search(path) or _PY_TEST_DIR.search(path))
    return bool(_TS_TEST_FILE.search(path.rsplit("/", 1)[-1]))


def _cloc_by_file(ctx: MeasureCtx, worktree: Path) -> dict[str, Any]:
    """Return cloc --by-file JSON for the worktree (cached by commit)."""
    image = ctx.runner.image
    cached = ctx.store.get_measurement(
        ctx.repo_id, ctx.commit_hash, "cloc", image
    )
    if cached is not None:
        return cached
    proc = ctx.runner.run(worktree, "cloc --by-file --json /src")
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        data = {}
    ctx.store.set_measurement(ctx.repo_id, ctx.commit_hash, "cloc", image, data)
    return data


def _loc_and_density(
    cloc_data: dict[str, Any], language: str
) -> tuple[int | None, float | None, float]:
    """Derive (loc_total, test_density, test_file_ratio) for the language."""
    lang = _CLOC_LANG[language]
    total = test_loc = src_files = test_files = 0
    for path, info in cloc_data.items():
        if path in _CLOC_META_KEYS or not isinstance(info, dict):
            continue
        if info.get("language") != lang:
            continue
        code = info.get("code", 0)
        total += code
        src_files += 1
        if _is_test_path(path, language):
            test_loc += code
            test_files += 1
    if total == 0:
        return None, None, 0.0
    return total, test_loc / total, test_files / src_files


_NON_CODE_LANGS = {
    "Markdown",
    "YAML",
    "JSON",
    "Text",
    "TOML",
    "INI",
    "reStructuredText",
    "XML",
    "SVG",
    "CSV",
}


def _composition(
    cloc_data: dict[str, Any], language: str
) -> tuple[float | None, float | None, str | None]:
    """Return (primary-language code share, non-code file ratio, dominant lang).

    Used by the doc/config-only and language-switch inclusion gates. Computed
    from the same cloc --by-file data, so no extra tool run.
    """
    primary = _CLOC_LANG[language]
    total_code = primary_code = total_files = non_code_files = 0
    lang_code: dict[str, int] = {}
    for path, info in cloc_data.items():
        if path in _CLOC_META_KEYS or not isinstance(info, dict):
            continue
        lang = info.get("language")
        code = info.get("code", 0)
        total_code += code
        total_files += 1
        lang_code[lang] = lang_code.get(lang, 0) + code
        if lang == primary:
            primary_code += code
        if lang in _NON_CODE_LANGS:
            non_code_files += 1
    if total_files == 0:
        return None, None, None
    primary_share = (primary_code / total_code) if total_code else 0.0
    dominant = max(lang_code, key=lambda k: lang_code[k]) if lang_code else None
    return primary_share, non_code_files / total_files, dominant


def _lint_per_kloc(
    ctx: MeasureCtx, worktree: Path, language: str, loc_total: int | None
) -> tuple[float | None, bool]:
    """Return (lint per kLOC, parse_error) via container ruff/eslint."""
    if language == "python":
        tool = "ruff"
        cmd = (
            "ruff check --config /config/ruff.toml --no-cache "
            "--output-format json /src 2>/dev/null"
        )
    else:
        tool = "eslint"
        cmd = (
            "cd /src && /opt/eslint/node_modules/.bin/eslint "
            "--no-config-lookup --config /opt/eslint/eslint.config.mjs "
            "-f json . 2>/dev/null"
        )

    image = ctx.runner.image
    cached = ctx.store.get_measurement(
        ctx.repo_id, ctx.commit_hash, tool, image
    )
    if cached is None:
        proc = ctx.runner.run(worktree, cmd)
        cached = {"count": _parse_lint_count(proc.stdout, tool)}
        ctx.store.set_measurement(
            ctx.repo_id, ctx.commit_hash, tool, image, cached
        )

    count = cached.get("count")
    if count is None:
        return None, True
    per_kloc = (count / loc_total * 1000) if loc_total else None
    return per_kloc, False


def _parse_lint_count(stdout: str, tool: str) -> int | None:
    """Parse a warning/error count from ruff or eslint JSON output."""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    if tool == "ruff":
        return len(data) if isinstance(data, list) else None
    if isinstance(data, list):
        return sum(
            r.get("errorCount", 0) + r.get("warningCount", 0) for r in data
        )
    return None


def _test_count_per_kloc(
    worktree: Path, language: str, loc_total: int | None
) -> float | None:
    """Count test functions on the host worktree, normalised per kLOC."""
    if not loc_total:
        return None
    count = 0
    if language == "python":
        for p in worktree.rglob("*.py"):
            sp = str(p)
            if _PY_TEST_FILE.search(sp) or _PY_TEST_DIR.search(sp):
                with contextlib.suppress(OSError):
                    count += len(
                        _PY_TEST_FUNC.findall(p.read_text(errors="replace"))
                    )
    else:
        for ext in ("*.ts", "*.tsx"):
            for p in worktree.rglob(ext):
                if _TS_TEST_FILE.search(p.name):
                    with contextlib.suppress(OSError):
                        count += len(
                            _TS_TEST_FUNC.findall(p.read_text(errors="replace"))
                        )
    return count / loc_total * 1000


def _lizard(ctx: MeasureCtx, worktree: Path, language: str) -> dict[str, Any]:
    """Per-function complexity stats via lizard (in-process, cached).

    Cached under "lizard2" (the v1 key held only avg_cc); cloc/ruff/eslint
    caches are untouched, so re-measures only recompute this in-process pass.
    """
    image = ctx.runner.image
    cached = ctx.store.get_measurement(
        ctx.repo_id, ctx.commit_hash, "lizard2", image
    )
    if cached is not None:
        return cached
    vals = compute_lizard_metrics(worktree, language)
    ctx.store.set_measurement(
        ctx.repo_id, ctx.commit_hash, "lizard2", image, vals
    )
    return vals


def _annotations(
    ctx: MeasureCtx, worktree: Path, language: str
) -> dict[str, Any]:
    """Type-annotation + docstring coverage (in-process AST, cached)."""
    image = ctx.runner.image
    cached = ctx.store.get_measurement(
        ctx.repo_id, ctx.commit_hash, "annot", image
    )
    if cached is not None:
        return cached
    vals = compute_annotation_metrics(worktree, language)
    ctx.store.set_measurement(
        ctx.repo_id, ctx.commit_hash, "annot", image, vals
    )
    return vals


def _comment_density(cloc_data: dict[str, Any], language: str) -> float | None:
    """Comment lines / code lines for primary-language files (cloc)."""
    lang = _CLOC_LANG[language]
    comment = code = 0
    for path, info in cloc_data.items():
        if path in _CLOC_META_KEYS or not isinstance(info, dict):
            continue
        if info.get("language") != lang:
            continue
        comment += info.get("comment", 0)
        code += info.get("code", 0)
    return comment / code if code else None


_JSCPD_FORMAT = {"python": "python", "typescript": "typescript,tsx"}


def _parse_duplication(stdout: str) -> float | None:
    """Duplicated-line fraction from a jscpd JSON report (0..1)."""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    total = (data.get("statistics") or {}).get("total") or {}
    pct = total.get("percentage")
    return pct / 100 if isinstance(pct, (int, float)) else None


def _duplication(
    ctx: MeasureCtx, worktree: Path, language: str
) -> float | None:
    """Copy/paste duplication ratio via container jscpd (token-based, cached).

    Restricted to the primary language; reads jscpd's JSON report from /tmp
    (the source mount is read-only, so jscpd writes its output elsewhere).
    """
    image = ctx.runner.image
    cached = ctx.store.get_measurement(
        ctx.repo_id, ctx.commit_hash, "jscpd", image
    )
    if cached is None:
        fmt = _JSCPD_FORMAT.get(language, "python")
        cmd = (
            f"jscpd /src --mode strict --silent --reporters json "
            f"--output /tmp/jscpd --format {fmt} >/dev/null 2>&1; "
            "cat /tmp/jscpd/jscpd-report.json 2>/dev/null"
        )
        proc = ctx.runner.run(worktree, cmd)
        cached = {"ratio": _parse_duplication(proc.stdout)}
        ctx.store.set_measurement(
            ctx.repo_id, ctx.commit_hash, "jscpd", image, cached
        )
    return cached.get("ratio")


def measure_snapshot(
    ctx: MeasureCtx, worktree: Path, language: str
) -> dict[str, Any]:
    """Measure all point-in-time metrics for a checked-out worktree.

    ``loc_total`` of None signals the caller to drop the snapshot (LOC=0
    policy). All tool results are cached by commit hash.
    """
    cloc_data = _cloc_by_file(ctx, worktree)
    loc_total, test_density, test_file_ratio = _loc_and_density(
        cloc_data, language
    )
    lz = _lizard(ctx, worktree, language)
    annot = _annotations(ctx, worktree, language)
    lint_per_kloc, parse_error = _lint_per_kloc(
        ctx, worktree, language, loc_total
    )
    test_count = _test_count_per_kloc(worktree, language, loc_total)
    primary_share, non_code_ratio, dominant = _composition(cloc_data, language)
    return {
        "avg_cyclomatic_complexity": lz["avg_cyclomatic_complexity"],
        "max_cyclomatic_complexity": lz["max_cyclomatic_complexity"],
        "pct_functions_cc_gt10": lz["pct_functions_cc_gt10"],
        "p95_function_nloc": lz["p95_function_nloc"],
        "avg_params_per_function": lz["avg_params_per_function"],
        "comment_density": _comment_density(cloc_data, language),
        "duplication_ratio": _duplication(ctx, worktree, language),
        "typed_param_ratio": annot["typed_param_ratio"],
        "docstring_coverage": annot["docstring_coverage"],
        "loc_total": loc_total,
        "lint_warnings_per_kloc": lint_per_kloc,
        "test_file_ratio": test_file_ratio,
        "test_count_per_kloc": test_count,
        "test_density": test_density,
        "primary_lang_share": primary_share,
        "non_code_file_ratio": non_code_ratio,
        "dominant_language": dominant,
        "parse_error": parse_error,
    }
