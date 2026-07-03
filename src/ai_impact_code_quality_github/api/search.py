"""GitHub API search module."""

import base64
import contextlib
import json
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from githubkit import GitHub
from githubkit.auth import TokenAuthStrategy, UnauthAuthStrategy
from githubkit.exception import RequestFailed
from httpx import codes

from ai_impact_code_quality_github.api.cache import create_cache_strategy
from ai_impact_code_quality_github.config import get_settings
from ai_impact_code_quality_github.storage import get_store

logger = logging.getLogger(__name__)

_SEARCH_PAGE_SIZE = 100
_STARS_PAGE_SIZE = 100
_MAX_STAR_REQUESTS = 16
_ACCEPT_STAR = "application/vnd.github.star+json"
_LINK_LAST_RE = re.compile(r'<[^>]*[?&]page=(\d+)[^>]*>;\s*rel="last"')

_TTL = timedelta(days=30)


@dataclass
class StarRecord:
    """A single point in a repository's star history."""

    date: datetime
    count: int


def _parse_last_page(link_header: str) -> int | None:
    """Extract total page count from a GitHub Link response header."""
    match = _LINK_LAST_RE.search(link_header)
    return int(match.group(1)) if match else None


def _sample_pages(page_count: int, max_requests: int) -> list[int]:
    """Return up to *max_requests* evenly spaced 1-indexed page numbers."""
    if page_count <= max_requests:
        return list(range(1, page_count + 1))
    return sorted(
        {
            max(1, round(i * (page_count - 1) / (max_requests - 1)) + 1)
            for i in range(max_requests)
        }
    )


class GitHubAPIClient:
    """Client for searching GitHub repositories via REST API."""

    def __init__(self) -> None:
        """Initialize GitHub API client."""
        settings = get_settings()
        self.settings = settings

        # Permanent on-disk cache (never expires), primary cache layer, so the
        # study reuses API responses across runs even without Redis.
        self.store = get_store()

        # Redis is an optional fast layer; if it is unavailable the permanent
        # disk store is the source of truth, so never let it break the client.
        try:
            cache_strategy = create_cache_strategy(settings)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis cache unavailable (%s); disk cache only", exc)
            cache_strategy = None

        self.cache = (
            cache_strategy.get_cache_storage()
            if cache_strategy is not None
            else None
        )

        if settings.github.token is None:
            logger.warning("GitHub token not set. API access will be limited.")
            self.github = GitHub[UnauthAuthStrategy](
                auth=settings.github.token,
                cache_strategy=cache_strategy,
                auto_retry=True,
            )
        else:
            self.github = GitHub[TokenAuthStrategy](
                auth=settings.github.token,
                cache_strategy=cache_strategy,
                auto_retry=True,
            )

    # ------------------------------------------------------------------
    # Internal cache helpers
    # ------------------------------------------------------------------

    def _cache_get(self, key: str) -> str | None:
        """Return cached value, checking the permanent store then Redis."""
        stored = self.store.get("api", key)
        if stored is not None:
            return stored
        if self.cache is None:
            return None
        value = self.cache.get(key)
        if value is not None:
            # Promote Redis hit into the permanent store.
            with contextlib.suppress(Exception):
                self.store.set("api", key, value)
        return value

    def _cache_set(self, key: str, value: str, ttl: timedelta) -> None:
        """Store *value* permanently on disk and (best-effort) in Redis."""
        with contextlib.suppress(Exception):
            self.store.set("api", key, value)
        if self.cache is None:
            return
        with contextlib.suppress(Exception):
            self.cache.set(key, value, ex=ttl)

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------

    def fetch_file(self, repo_name: str, file_path: str) -> str:
        """Fetch and decode a file from a GitHub repository."""
        cache_key = f"file:{repo_name}:{file_path}"
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        response = self.github.rest.repos.get_content(
            owner=repo_name.split("/", maxsplit=1)[0],
            repo=repo_name.split("/")[1],
            path=file_path,
        )
        encoded_content = response.parsed_data.content
        content = base64.b64decode(encoded_content).decode("utf-8")
        self._cache_set(cache_key, content, _TTL)
        return content

    def has_file(self, repo_name: str, file_path: str) -> bool:
        """Return True if *file_path* exists in *repo_name* on GitHub."""
        neg_key = f"negative_cache:{repo_name}:{file_path}"
        pos_key = f"positive_cache:{repo_name}:{file_path}"

        if self._cache_get(neg_key) == "404":
            logger.debug(
                "Negative cache hit for %s in %s", file_path, repo_name
            )
            return False
        if self._cache_get(pos_key) == "1":
            logger.debug(
                "Positive cache hit for %s in %s", file_path, repo_name
            )
            return True

        try:
            self.github.rest.repos.get_content(
                owner=repo_name.split("/", maxsplit=1)[0],
                repo=repo_name.split("/")[1],
                path=file_path,
            )
        except RequestFailed as e:
            if e.response.status_code == codes.NOT_FOUND:
                self._cache_set(neg_key, "404", _TTL)
                return False
            raise
        else:
            self._cache_set(pos_key, "1", _TTL)
            return True

    def has_directory(self, repo_name: str, dir_path: str) -> bool:
        """Return True if *dir_path* is an existing directory in *repo_name*.

        Strips the trailing "/" so callers can pass paths directly from
        AI_TOOL_MARKER_MAP.  Verifies the response is a list (directory
        listing), not a file with the same name.
        """
        clean_path = dir_path.rstrip("/")
        neg_key = f"negative_cache:{repo_name}:{clean_path}"
        pos_key = f"dir_cache:{repo_name}:{clean_path}"

        if self._cache_get(neg_key) == "404":
            logger.debug(
                "Negative cache hit for dir %s in %s", clean_path, repo_name
            )
            return False
        if self._cache_get(pos_key) == "1":
            logger.debug(
                "Directory cache hit for %s in %s", clean_path, repo_name
            )
            return True

        try:
            resp = self.github.rest.repos.get_content(
                owner=repo_name.split("/", maxsplit=1)[0],
                repo=repo_name.split("/")[1],
                path=clean_path,
            )
        except RequestFailed as e:
            if e.response.status_code == codes.NOT_FOUND:
                self._cache_set(neg_key, "404", _TTL)
                return False
            raise
        else:
            is_dir = isinstance(resp.parsed_data, list)
            if is_dir:
                self._cache_set(pos_key, "1", _TTL)
            return is_dir

    def _search_repos_by_query(
        self,
        query: str,
        max_results: int = 1000,
    ) -> list[str]:
        """Return repo full_names matching *query* via GitHub code search.

        Paginates up to *max_results* unique repos and deduplicates
        (one repo → many code hits).
        """
        seen: set[str] = set()
        page = 1

        while len(seen) < max_results:
            try:
                resp = self.github.rest.search.code(
                    q=query,
                    per_page=_SEARCH_PAGE_SIZE,
                    page=page,
                )
            except RequestFailed as exc:
                logger.warning("Code search failed (page %d): %s", page, exc)
                break

            items = resp.parsed_data.items
            if not items:
                break

            for item in items:
                seen.add(item.repository.full_name)

            if len(items) < _SEARCH_PAGE_SIZE:
                break  # last page

            page += 1

        return list(seen)[:max_results]

    def search_repos_by_filename(
        self,
        filename: str,
        max_results: int = 1000,
    ) -> list[str]:
        """Return repo full_names containing *filename* via code search."""
        query = f"filename:{filename}"
        return self._cached_list(
            f"search_code:{query}",
            lambda: self._search_repos_by_query(query, max_results),
        )

    def search_repos_by_path(
        self,
        path: str,
        max_results: int = 1000,
    ) -> list[str]:
        """Return repo full_names containing files under *path* via code search.

        Use this for directory markers (e.g. path=".windsurf") where
        filename: search is not applicable.
        """
        query = f"path:{path}"
        return self._cached_list(
            f"search_code:{query}",
            lambda: self._search_repos_by_query(query, max_results),
        )

    def _cached_list(
        self, cache_key: str, producer: Callable[[], list[str]]
    ) -> list[str]:
        """Return a cached list of strings, or compute+cache it permanently."""
        cached = self._cache_get(cache_key)
        if cached is not None:
            with contextlib.suppress(Exception):
                return json.loads(cached)
        result = producer()
        self._cache_set(cache_key, json.dumps(result), _TTL)
        return result

    def search_repositories(
        self, query: str, max_results: int = 1000
    ) -> list[str]:
        """Return repo full_names from /search/repositories for *query*.

        Caller is responsible for date/star bucketing to stay under the
        1,000-result API cap per query.
        """

        def _produce() -> list[str]:
            seen: dict[str, None] = {}
            page = 1
            while len(seen) < max_results:
                try:
                    resp = self.github.rest.search.repos(
                        q=query, per_page=_SEARCH_PAGE_SIZE, page=page
                    )
                except RequestFailed as exc:
                    logger.warning(
                        "Repo search failed (page %d): %s", page, exc
                    )
                    break
                items = resp.parsed_data.items
                if not items:
                    break
                for item in items:
                    seen[item.full_name] = None
                if len(items) < _SEARCH_PAGE_SIZE:
                    break
                page += 1
            return list(seen)[:max_results]

        return self._cached_list(f"search_repos:{query}", _produce)

    def search_commits(self, query: str, max_results: int = 1000) -> list[str]:
        """Return repo full_names whose commits match *query* (S2 trailers).

        Use queries like ``'"Co-authored-by: Claude"'``; deduplicates to repos.
        """

        def _produce() -> list[str]:
            seen: dict[str, None] = {}
            page = 1
            while len(seen) < max_results:
                try:
                    resp = self.github.rest.search.commits(
                        q=query, per_page=_SEARCH_PAGE_SIZE, page=page
                    )
                except RequestFailed as exc:
                    logger.warning(
                        "Commit search failed (page %d): %s", page, exc
                    )
                    break
                items = resp.parsed_data.items
                if not items:
                    break
                for item in items:
                    if item.repository is not None:
                        seen[item.repository.full_name] = None
                if len(items) < _SEARCH_PAGE_SIZE:
                    break
                page += 1
            return list(seen)[:max_results]

        return self._cached_list(f"search_commits:{query}", _produce)

    def get_contributors(self, repo_name: str, limit: int = 25) -> list[str]:
        """Return up to *limit* contributor logins for *repo_name*."""

        def _produce() -> list[str]:
            owner, repo = repo_name.split("/", maxsplit=1)
            try:
                resp = self.github.rest.repos.list_contributors(
                    owner=owner, repo=repo, per_page=limit
                )
            except RequestFailed as exc:
                logger.debug(
                    "Contributors fetch failed for %s: %s", repo_name, exc
                )
                return []
            return [
                c.login for c in resp.parsed_data if getattr(c, "login", None)
            ][:limit]

        return self._cached_list(f"contributors:{repo_name}:{limit}", _produce)

    def get_user_repos(self, user: str, limit: int = 25) -> list[str]:
        """Return up to *limit* source (non-fork) repo full_names for *user*."""

        def _produce() -> list[str]:
            try:
                resp = self.github.rest.repos.list_for_user(
                    username=user, per_page=limit, sort="pushed"
                )
            except RequestFailed as exc:
                logger.debug("User repos fetch failed for %s: %s", user, exc)
                return []
            return [r.full_name for r in resp.parsed_data][:limit]

        return self._cached_list(f"user_repos:{user}:{limit}", _produce)

    def get_repo_metadata(self, repo_name: str) -> dict | None:
        """Return basic metadata for *repo_name*: stars, language, created_at.

        Returns None if the repo cannot be fetched.
        """
        cache_key = f"metadata:{repo_name}"
        cached = self._cache_get(cache_key)
        if cached:
            with contextlib.suppress(Exception):
                return json.loads(cached)

        try:
            resp = self.github.rest.repos.get(
                owner=repo_name.split("/", maxsplit=1)[0],
                repo=repo_name.split("/")[1],
            )
            r = resp.parsed_data
            parent = getattr(r, "parent", None)
            result: dict = {
                "full_name": r.full_name,
                "stars": r.stargazers_count,
                "language": r.language,
                "created_at": r.created_at.isoformat()
                if r.created_at
                else None,
                "archived": r.archived,
                "fork": r.fork,
                "size_kb": r.size,
                "default_branch": r.default_branch,
                "parent_full_name": parent.full_name if parent else None,
                "parent_default_branch": (
                    parent.default_branch if parent else None
                ),
            }
        except RequestFailed as exc:
            logger.debug("Metadata fetch failed for %s: %s", repo_name, exc)
            return None

        self._cache_set(cache_key, json.dumps(result), _TTL)
        return result

    def fork_diverging_commits(self, meta: dict) -> int | None:
        """Return commits the fork is ahead of its parent, or None if unknown.

        *meta* is a :meth:`get_repo_metadata` dict. Uses the compare API
        (no clone). Returns None when the repo is not a fork, has no parent
        recorded, or the comparison cannot be made.
        """
        if not meta.get("fork") or not meta.get("parent_full_name"):
            return None
        repo_name = meta["full_name"]
        parent = meta["parent_full_name"]
        cache_key = f"ahead:{repo_name}:{parent}"
        cached = self._cache_get(cache_key)
        if cached is not None:
            with contextlib.suppress(Exception):
                return json.loads(cached)
        try:
            owner, repo = repo_name.split("/", maxsplit=1)
            base_owner = parent.split("/", maxsplit=1)[0]
            base_branch = meta.get("parent_default_branch") or "main"
            head_branch = meta.get("default_branch") or "main"
            basehead = f"{base_owner}:{base_branch}...{owner}:{head_branch}"
            resp = self.github.rest.repos.compare_commits_with_basehead(
                owner=owner, repo=repo, basehead=basehead
            )
            ahead = int(resp.parsed_data.ahead_by)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Fork compare failed for %s: %s", repo_name, exc)
            return None
        self._cache_set(cache_key, json.dumps(ahead), _TTL)
        return ahead

    def _fetch_stargazers_page(
        self,
        owner: str,
        repo: str,
        page: int,
    ) -> tuple[list[dict], str]:
        """Fetch one page of stargazers; return (items, link_header)."""
        resp = self.github.request(
            "GET",
            f"/repos/{owner}/{repo}/stargazers",
            params={"per_page": _STARS_PAGE_SIZE, "page": page},
            headers={"Accept": _ACCEPT_STAR},
        )
        return resp.json(), resp.headers.get("link", "")

    def get_star_history(
        self,
        repo_name: str,
        max_requests: int = _MAX_STAR_REQUESTS,
    ) -> list[StarRecord]:
        """Return a sampled star-history timeline for *repo_name*.

        Uses the same smart-sampling strategy as star-history.app:
        fetches all pages when total pages <= max_requests (then downsamples
        the collected records), otherwise samples evenly spaced pages and
        uses each page's first record as an estimate.  Always appends the
        current star count with the current UTC timestamp.
        """
        cache_key = f"stars:{repo_name}"
        cached = self._cache_get(cache_key)
        if cached:
            with contextlib.suppress(Exception):
                return [
                    StarRecord(
                        date=datetime.fromisoformat(r["date"]),
                        count=r["count"],
                    )
                    for r in json.loads(cached)
                ]

        owner, repo = repo_name.split("/", 1)

        items, link = self._fetch_stargazers_page(owner, repo, 1)
        if not items:
            return []

        page_count = _parse_last_page(link) or 1

        if page_count <= max_requests:
            all_items: list[dict] = list(items)
            for p in range(2, page_count + 1):
                more, _ = self._fetch_stargazers_page(owner, repo, p)
                all_items.extend(more)
            step = max(1, math.ceil(len(all_items) / max_requests))
            records = [
                StarRecord(
                    date=datetime.fromisoformat(all_items[i]["starred_at"]),
                    count=i + 1,
                )
                for i in range(0, len(all_items), step)
            ]
        else:
            records = []
            for p in _sample_pages(page_count, max_requests):
                page_items = (
                    items
                    if p == 1
                    else self._fetch_stargazers_page(owner, repo, p)[0]
                )
                if page_items:
                    records.append(
                        StarRecord(
                            date=datetime.fromisoformat(
                                page_items[0]["starred_at"]
                            ),
                            count=(p - 1) * _STARS_PAGE_SIZE + 1,
                        )
                    )

        meta = self.get_repo_metadata(repo_name)
        if meta:
            records.append(
                StarRecord(
                    date=datetime.now(tz=UTC),
                    count=meta["stars"],
                )
            )

        payload = [
            {"date": r.date.isoformat(), "count": r.count} for r in records
        ]
        self._cache_set(cache_key, json.dumps(payload), _TTL)
        return records

    def get_repo_forks(self, repo_name: str, limit: int = 10) -> list[str]:
        """Return full_names of the newest forks of *repo_name*."""
        cache_key = f"forks:{repo_name}:{limit}"
        cached = self._cache_get(cache_key)
        if cached:
            with contextlib.suppress(Exception):
                return json.loads(cached)

        try:
            resp = self.github.rest.repos.list_forks(
                owner=repo_name.split("/", maxsplit=1)[0],
                repo=repo_name.split("/")[1],
                sort="newest",
                per_page=limit,
            )
            forks = [fork.full_name for fork in resp.parsed_data]
        except RequestFailed as exc:
            logger.debug("Failed to list forks for %s: %s", repo_name, exc)
            return []

        self._cache_set(cache_key, json.dumps(forks), _TTL)
        return forks
