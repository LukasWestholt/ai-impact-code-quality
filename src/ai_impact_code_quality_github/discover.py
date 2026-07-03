"""Stage 1. Discovery: assemble a candidate repo pool with discovery_origin.

Sources, in priority order (first-seen origin wins, so snowball repos are the
ones our search did *not* surface, the more random tail the user wants):

1. ``search:filename`` / ``search:path``: S1 AI marker files/dirs (signal.py)
2. ``search:commit``                    : S2 co-author trailers
3. ``search:repo``                      : quality repo search (star-bucketed)
4. ``snowball:dep`` / ``fork`` / ``contrib``: pip/pyproject deps, forks,
   contributor overlap (expanded from already-found repos)

Output: ``data/tables/repos.parquet`` with columns ``full_name`` /
``discovery_origin``. Every API call is permanently cached, so re-discovery is
nearly free.
"""

from __future__ import annotations

import calendar
import itertools
import logging
import time
from collections import OrderedDict, deque
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from ai_impact_code_quality_github.api.search import GitHubAPIClient
from ai_impact_code_quality_github.crawler import AgentRepoCrawler
from ai_impact_code_quality_github.signal import (
    S1_SEARCH_DIR_PATHS,
    S1_SEARCH_MARKERS,
)
from ai_impact_code_quality_github.storage import write_table

if TYPE_CHECKING:
    from ai_impact_code_quality_github.study_config import StudyConfig

logger = logging.getLogger(__name__)

S2_TRAILER_QUERIES = [
    '"Co-authored-by: Claude"',
    '"Co-authored-by: GitHub Copilot"',
]

_STAR_EDGES = (20, 50, 100, 300, 1000, 5000)
_CONTRIB_USERS_PER_SEED = 3
_REPOS_PER_USER = 10


def _star_buckets(min_stars: int) -> list[str]:
    """Return star-range qualifiers to keep each query under the 1k cap."""
    edges = [s for s in _STAR_EDGES if s >= min_stars] or [min_stars]
    buckets = [f"{lo}..{hi - 1}" for lo, hi in itertools.pairwise(edges)]
    buckets.append(f">={edges[-1]}")
    return buckets


def _add(found: OrderedDict[str, str], name: str | None, origin: str) -> None:
    """Record *name* with *origin* only if not already discovered."""
    if name and name not in found:
        found[name] = origin


def _repo_search_queries(cfg: StudyConfig) -> list[str]:
    """Build star-bucketed /search/repositories queries per language."""
    created = cfg.inclusion.created_before.isoformat()
    return [
        f"language:{lang} created:<{created} stars:{bucket}"
        for lang in cfg.inclusion.languages
        for bucket in _star_buckets(cfg.inclusion.min_stars)
    ]


_COMMIT_BUCKET_MAX = 300  # results per monthly commit-search bucket
_COMMIT_BUCKET_SLEEP = 1.5  # s between buckets (search secondary rate limit)


def _month_buckets(start: date, end: date) -> list[tuple[str, str]]:
    """Inclusive monthly (first..last day) date ranges from start to end."""
    buckets: list[tuple[str, str]] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        last = calendar.monthrange(year, month)[1]
        buckets.append(
            (
                date(year, month, 1).isoformat(),
                date(year, month, last).isoformat(),
            )
        )
        month += 1
        if month > 12:  # noqa: PLR2004
            month, year = 1, year + 1
    return buckets


def _seed_from_commits(
    client: GitHubAPIClient,
    cfg: StudyConfig,
    found: OrderedDict[str, str],
) -> None:
    """Date-bucketed S2 commit-trailer search (diverse established repos).

    Raw commit search piles up in a few hyperactive repos; bucketing by author
    month spreads it across different repos each window. Gentle on the search
    secondary rate limit.
    """
    win = cfg.observation_window
    buckets = _month_buckets(win.start, win.end)
    for trailer in S2_TRAILER_QUERIES:
        for lo, hi in buckets:
            query = f"{trailer} author-date:{lo}..{hi}"
            for repo in client.search_commits(query, _COMMIT_BUCKET_MAX):
                _add(found, repo, f"search:commit:{trailer}")
            time.sleep(_COMMIT_BUCKET_SLEEP)


def _seed_from_search(
    client: GitHubAPIClient,
    cfg: StudyConfig,
    found: OrderedDict[str, str],
    per_query_max: int,
) -> None:
    """Seed *found* from the manual list, S1, S2 (bucketed), and repo search."""
    _seed_from_list(found)
    for marker in S1_SEARCH_MARKERS:
        for repo in client.search_repos_by_filename(marker, per_query_max):
            _add(found, repo, f"search:filename:{marker}")
    for dir_path in S1_SEARCH_DIR_PATHS:
        for repo in client.search_repos_by_path(dir_path, per_query_max):
            _add(found, repo, f"search:path:{dir_path}")
    _seed_from_commits(client, cfg, found)
    for query in _repo_search_queries(cfg):
        for repo in client.search_repositories(query, per_query_max):
            _add(found, repo, f"search:repo:{query}")


_SEARCH_SIGNAL_PREFIXES = (
    "search:filename",
    "search:path",
    "search:commit",
    "seed:manual",
)
_SEED_FILE = Path(__file__).resolve().parents[2] / "data" / "seed_repos.txt"


def _seed_from_list(found: OrderedDict[str, str]) -> None:
    """Seed *found* from the manually-curated known-AI repo list (if present).

    Recovers established adopters that GitHub code-search structurally misses
    (the ~900-result/marker cap). These are treated-candidate origins; the gates
    and signal-at-creation guard sort out AI-native tool repos downstream.
    """
    if not _SEED_FILE.exists():
        return
    for line in _SEED_FILE.read_text(encoding="utf-8").splitlines():
        repo = line.strip()
        if repo and not repo.startswith("#") and "/" in repo:
            _add(found, repo, "seed:manual")


def _expand_snowball(
    client: GitHubAPIClient,
    found: OrderedDict[str, str],
    queue_budget: int,
) -> None:
    """Bounded BFS snowball expansion (process up to *queue_budget* repos).

    Seeds are processed S1/S2-first (their forks/deps most likely carry an AI
    marker); newly-found snowball repos are enqueued for further expansion until
    the budget is hit. Each repo's neighbours come from pip/pyproject deps,
    forks, and contributor overlap.
    """
    crawler = AgentRepoCrawler(client)
    ordered = sorted(
        found.items(),
        key=lambda kv: not kv[1].startswith(_SEARCH_SIGNAL_PREFIXES),
    )
    queue: deque[str] = deque(name for name, _ in ordered)
    enqueued = set(found)
    processed = 0
    while queue and processed < queue_budget:
        seed = queue.popleft()
        processed += 1
        try:
            neighbours = crawler.snowball_neighbors(seed)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Snowball failed for %s: %s", seed, exc)
            continue
        new: list[tuple[str, str]] = [
            (repo, f"snowball:dep:{seed}")
            for repo in neighbours.get("dep", set())
        ] + [
            (repo, f"snowball:fork:{seed}")
            for repo in neighbours.get("fork", set())
        ]
        users = client.get_contributors(seed, limit=_CONTRIB_USERS_PER_SEED)
        for user in users:
            new += [
                (repo, f"snowball:contrib:{seed}")
                for repo in client.get_user_repos(user, limit=_REPOS_PER_USER)
            ]
        for repo, origin in new:
            _add(found, repo, origin)
            if repo not in enqueued:
                enqueued.add(repo)
                queue.append(repo)
        if processed % 50 == 0:
            logger.info(
                "Snowball: processed %d / %d budget, %d found",
                processed,
                queue_budget,
                len(found),
            )


def discover_candidates(
    client: GitHubAPIClient,
    cfg: StudyConfig,
    *,
    per_query_max: int = 1000,
    snowball_queue_budget: int = 1000,
) -> list[dict[str, str]]:
    """Discover candidate repos from search + snowball, tagged by origin."""
    found: OrderedDict[str, str] = OrderedDict()
    _seed_from_search(client, cfg, found, per_query_max)
    n_search = len(found)
    logger.info("Discovery: %d repos from search", n_search)
    _expand_snowball(client, found, snowball_queue_budget)
    logger.info(
        "Discovery: %d total (%d from snowball)",
        len(found),
        len(found) - n_search,
    )
    return [
        {"full_name": name, "discovery_origin": origin}
        for name, origin in found.items()
    ]


def run_discovery(
    cfg: StudyConfig,
    limit: int | None = None,
    snowball_queue_budget: int = 1000,
) -> pd.DataFrame:
    """Run discovery and persist ``data/tables/repos.parquet``."""
    client = GitHubAPIClient()
    candidates = discover_candidates(
        client, cfg, snowball_queue_budget=snowball_queue_budget
    )
    if limit:
        candidates = candidates[:limit]
    df = pd.DataFrame(candidates, columns=["full_name", "discovery_origin"])
    write_table(df, "repos")
    return df
