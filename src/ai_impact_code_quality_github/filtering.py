"""Stage 2. Inclusion/exclusion filter (cheap, API-only).

Applies the cheap, no-clone inclusion checks (stars, creation date, language,
archived) to every discovered candidate and records a machine-readable
``exclusion_reason`` for every dropped repo (excluded rows are kept for the
participant-flow / CONSORT table). Forks are *kept* here, the ≥100-diverging-
commits rule needs the clone and is finalized post-clone (A4), as are
``min_loc``, ``min_commits_per_month``, ``min_contributors``, the doc/config
heuristic, and the language/tooling-switch check.

The signal requirement (S1/S2) is **not** applied here: the definitive
treated/control split happens after cloning in the signal stage (A3); controls
share the same inclusion criteria, just without a signal.

Thresholds come from ``config.yaml`` and may be relaxed by the orchestrator via
:func:`relaxed_inclusion` when the cohort or snowball quota is short.
"""

from __future__ import annotations

import concurrent.futures
import logging
from datetime import date
from typing import TYPE_CHECKING

import pandas as pd

from ai_impact_code_quality_github.api.search import GitHubAPIClient
from ai_impact_code_quality_github.storage import read_table, write_table

if TYPE_CHECKING:
    from ai_impact_code_quality_github.study_config import (
        InclusionCfg,
        StudyConfig,
    )

logger = logging.getLogger(__name__)


def evaluate_cheap(
    meta: dict | None, inc: InclusionCfg
) -> tuple[bool, str | None]:
    """Return (included, exclusion_reason) from API-only metadata."""
    if meta is None:
        return False, "not_found"
    if meta.get("archived"):
        return False, "archived"
    if (meta.get("stars") or 0) < inc.min_stars:
        return False, "below_min_stars"
    lang = (meta.get("language") or "").lower()
    if lang not in {language.lower() for language in inc.languages}:
        return False, "language"
    created_raw = meta.get("created_at")
    if created_raw:
        created = date.fromisoformat(created_raw[:10])
        if created >= inc.created_before:
            return False, "created_after_cutoff"
    return True, None


def relaxed_inclusion(
    inc: InclusionCfg, overrides: dict[str, object]
) -> InclusionCfg:
    """Return a copy of *inc* with the given threshold overrides applied."""
    return inc.model_copy(update=overrides)


# Curated S1 markers for the cheap (no-clone) pre-screen of snowball repos.
_S1_PRESCREEN_FILES = (
    "CLAUDE.md",
    ".cursorrules",
    ".github/copilot-instructions.md",
    ".aider.conf.yml",
)
_S1_PRESCREEN_DIRS = (
    ".cursor/rules",
    ".github/skills",
    ".windsurf",
    ".claude/skills",
)


def _has_s1_marker(client: GitHubAPIClient, repo_name: str) -> bool:
    """Cheap API check (no clone) for any common S1 AI marker at HEAD."""
    return any(
        client.has_file(repo_name, f) for f in _S1_PRESCREEN_FILES
    ) or any(client.has_directory(repo_name, d) for d in _S1_PRESCREEN_DIRS)


def _check_one(repo_name: str, inc: InclusionCfg, origin: str | None) -> dict:
    """Fetch metadata for *repo_name* and evaluate cheap inclusion.

    For snowball-origin repos, also runs a cheap S1 marker pre-screen (no clone)
    so the measurement stage can route marker-bearing snowball repos to the
    treated arm and the rest to controls without cloning.
    """
    client = GitHubAPIClient()
    meta = client.get_repo_metadata(repo_name)
    included, reason = evaluate_cheap(meta, inc)
    has_s1 = (
        _has_s1_marker(client, repo_name)
        if included and origin and origin.startswith("snowball")
        else None
    )
    # Forks are excluded unless confirmed to have >= fork_min_diverging_commits
    # ahead of their parent (paper §3.3). Undeterminable divergence -> excluded.
    # The divergence value is recorded regardless, so a "fake gate" boundary can
    # be chosen later (see gate-report).
    fork_diverging = None
    if meta and meta.get("fork"):
        fork_diverging = client.fork_diverging_commits(meta)
        # Lenient: only exclude when divergence is known and below threshold, so
        # a threshold of 0 keeps all forks (undeterminable divergence passes).
        if (
            included
            and fork_diverging is not None
            and fork_diverging < inc.fork_min_diverging_commits
        ):
            included, reason = False, "fork_insufficient_divergence"
    meta = meta or {}
    return {
        "fork_diverging_commits": fork_diverging,
        "has_s1_marker": has_s1,
        "full_name": repo_name,
        "stars": meta.get("stars"),
        "language": meta.get("language"),
        "created_at": meta.get("created_at"),
        "is_fork": meta.get("fork"),
        "archived": meta.get("archived"),
        "size_kb": meta.get("size_kb"),
        "included": included,
        "exclusion_reason": reason,
    }


def run_filter(cfg: StudyConfig, workers: int = 5) -> pd.DataFrame:
    """Augment ``data/tables/repos.parquet`` with cheap inclusion results.

    Reads the discovery output (``full_name`` / ``discovery_origin``), fetches
    metadata in parallel, evaluates inclusion, and writes the enriched table
    back (keeping excluded rows). Returns the enriched DataFrame.
    """
    repos = read_table("repos")
    if repos is None:
        msg = "data/tables/repos.parquet not found, run discovery first"
        raise FileNotFoundError(msg)

    origins = dict(
        zip(repos["full_name"], repos["discovery_origin"], strict=False)
    )
    names = list(repos["full_name"])
    rows: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _check_one, name, cfg.inclusion, origins.get(name)
            ): name
            for name in names
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            rows.append(fut.result())
            if i % 200 == 0:
                logger.info("Filter progress: %d / %d", i, len(names))

    df = pd.DataFrame(rows)
    df["discovery_origin"] = df["full_name"].map(origins)
    n_incl = int(df["included"].sum())
    logger.info("Filter: %d / %d included (cheap checks)", n_incl, len(df))
    write_table(df, "repos")
    return df
