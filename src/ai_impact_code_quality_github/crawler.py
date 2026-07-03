"""Snowball sampler that discovers repositories using AI coding tools."""

import json
import logging
import re
import shutil
import tempfile
import threading
import tomllib
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from git import Repo

from ai_impact_code_quality_github.api.search import GitHubAPIClient
from ai_impact_code_quality_github.signal import (
    AI_TOOL_MARKER_MAP,
    AdoptionSignal,
    AITool,
    detect_earliest_signal,
)

logger = logging.getLogger(__name__)

_BATCH_SIZE = 10
_MAX_REPOS = 1000
_MAX_FORKS = 1  # forks to follow per repo for backward snowballing

_GITHUB_URL_RE = re.compile(r"github\.com/([\w\-\.]+)/([\w\-\.]+)")

# Matches the package name at the start of a PEP 508 dependency specifier,
# e.g. "requests>=2.0", "numpy[optional]", "my-pkg==1.0".
_DEP_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")


def _github_repo_from_pypi(package_name: str) -> str | None:
    """Return the GitHub owner/repo for a PyPI package, or None.

    Fetches the PyPI JSON API and scans all project URLs for a GitHub link.
    """
    url = f"https://pypi.org/pypi/{package_name}/json"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310
            data = json.loads(resp.read())
    except Exception:  # noqa: BLE001
        return None
    info = data.get("info", {})
    urls_to_check = [info.get("home_page") or ""]
    urls_to_check.extend((info.get("project_urls") or {}).values())
    for raw_url in urls_to_check:
        m = _GITHUB_URL_RE.search(raw_url or "")
        if m:
            return f"{m.group(1)}/{m.group(2).removesuffix('.git')}"
    return None


class AgentRepoCrawler:
    """Crawl GitHub repos via snowball sampling; detect AI adoption signals."""

    def __init__(
        self, api_client: GitHubAPIClient, max_workers: int = 5
    ) -> None:
        """Initialise with a GitHub API client and optional thread pool size."""
        self.api_client = api_client
        self.visited_repos: set[str] = set()
        self.agent_repos: list[dict] = []
        self.control_candidates: list[str] = []
        self.max_repos = _MAX_REPOS

        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._pypi_cache: dict[str, str | None] = {}

    def parallel_crawl(self, seed_repo_full_name: str) -> None:
        """Run snowball sampling using a thread pool."""
        queue = [seed_repo_full_name]

        while queue and len(self.visited_repos) < self.max_repos:
            current_batch: list[str] = []
            with self._lock:
                while queue and len(current_batch) < _BATCH_SIZE:
                    repo = queue.pop(0)
                    if repo not in self.visited_repos:
                        self.visited_repos.add(repo)
                        current_batch.append(repo)

            if not current_batch:
                continue

            results = self._executor.map(
                self._process_single_repo, current_batch
            )

            for new_neighbors in results:
                if new_neighbors:
                    with self._lock:
                        queue.extend(
                            [
                                n
                                for n in new_neighbors
                                if n not in self.visited_repos
                            ],
                        )

    def snowball_neighbors(self, repo_name: str) -> dict[str, set[str]]:
        """Return snowball neighbours grouped by origin kind.

        ``dep`` = pip/pyproject dependency repos (forward); ``fork`` = newest
        forks (backward). Used by the discovery stage to expand seeds with a
        source more random than GitHub search and to tag ``discovery_origin``.
        """
        return {
            "dep": self._forward_snowball(repo_name),
            "fork": self._backward_snowball(repo_name),
        }

    def _process_single_repo(self, repo_name: str) -> set[str]:
        """Process one repository: snowball and detect AI signal."""
        logger.info("Processing: %s", repo_name)
        neighbors: set[str] = set()

        try:
            neighbors |= self._forward_snowball(repo_name)
            neighbors |= self._backward_snowball(repo_name)

            tool_type = self._is_ai(repo_name)
            if tool_type is not None:
                logger.info(
                    "[%s] Agent Repo detected: %s",
                    tool_type.__name__,
                    repo_name,
                )
                signal_info = self._analyze_agent_evolution(repo_name)

                with self._lock:
                    self.agent_repos.append(
                        {
                            "repo": repo_name,
                            "type": tool_type.__name__,
                            **(signal_info or {}),
                        },
                    )
            else:
                with self._lock:
                    self.control_candidates.append(repo_name)

        except Exception as exc:  # noqa: BLE001
            logger.error("Error processing %s: %s", repo_name, exc)

        return neighbors

    def _forward_snowball(self, repo_name: str) -> set[str]:
        """Parse pyproject.toml; extract GitHub repos from dependencies.

        Handles two discovery paths:
        1. Explicit git URLs: ``pkg @ git+https://github.com/user/repo``
        2. Plain package names: resolved via the PyPI JSON API to find the
           upstream GitHub repository (if any).
        """
        found_repos: set[str] = set()
        try:
            content = self.api_client.fetch_file(repo_name, "pyproject.toml")
            data = tomllib.loads(content)

            # PEP 621: "pkg @ git+https://github.com/user/repo"
            deps = data.get("project", {}).get("dependencies", [])
            # Poetry: requests = { git = "https://github.com/user/repo" }
            poetry_deps = (
                data.get("tool", {}).get("poetry", {}).get("dependencies", {})
            )

            for dep in deps:
                m = _GITHUB_URL_RE.search(dep)
                if m:
                    found_repos.add(
                        f"{m.group(1)}/{m.group(2).removesuffix('.git')}"
                    )
                else:
                    name_m = _DEP_NAME_RE.match(dep.strip())
                    if name_m:
                        gh_repo = self._resolve_pypi_repo(name_m.group(1))
                        if gh_repo:
                            found_repos.add(gh_repo)

            for details in poetry_deps.values():
                if isinstance(details, dict) and "git" in details:
                    m = _GITHUB_URL_RE.search(details["git"])
                    if m:
                        found_repos.add(
                            f"{m.group(1)}/{m.group(2).removesuffix('.git')}"
                        )

            if found_repos:
                logger.info(
                    "Forward snowball: %d git deps in %s",
                    len(found_repos),
                    repo_name,
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Forward snowball failed for %s: %s", repo_name, exc)
        return found_repos

    def _backward_snowball(self, repo_name: str) -> set[str]:
        """Return newest forks of *repo_name* as backward snowball neighbors."""
        forks = self.api_client.get_repo_forks(repo_name, limit=_MAX_FORKS)
        if forks:
            logger.info(
                "Backward snowball: %d forks of %s", len(forks), repo_name
            )
        return set(forks)

    def _is_ai(self, repo_name: str) -> type[AITool] | None:
        """Check for AI tool marker files and directories in the repository."""
        for marker, tool_class in AI_TOOL_MARKER_MAP.items():
            if marker.endswith("/"):
                exists = self.api_client.has_directory(repo_name, marker)
            else:
                exists = self.api_client.has_file(repo_name, marker)
            if exists:
                return tool_class
        return None

    def _analyze_agent_evolution(self, repo_name: str) -> dict | None:
        """Detect AI adoption signal from a cloned repo and return metadata.

        Returns a dict with signal_tier, treatment_date, and signal_commit,
        or None if cloning fails or no signal is found.
        """
        git_url = f"https://github.com/{repo_name}.git"
        tmp_dir = tempfile.mkdtemp(prefix="ai_impact_")

        try:
            repo = Repo.clone_from(git_url, tmp_dir)
            signal: AdoptionSignal | None = detect_earliest_signal(repo)

            if signal is None:
                logger.info(
                    "%s: no AI adoption signal found in git history", repo_name
                )
                return None

            logger.info(
                "[%s] %s signal at %s: %s",
                repo_name,
                type(signal).__name__.removesuffix("Signal"),
                signal.date.date(),
                signal.description,
            )
            return {
                "signal_tier": type(signal).__name__.removesuffix("Signal"),
                "treatment_date": signal.date.isoformat(),
                "signal_commit": signal.commit_hash,
                "signal_description": signal.description,
            }
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to analyze %s: %s", repo_name, exc)
            return None
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _resolve_pypi_repo(self, package_name: str) -> str | None:
        """Return GitHub owner/repo for *package_name* via PyPI; cached."""
        if package_name not in self._pypi_cache:
            self._pypi_cache[package_name] = _github_repo_from_pypi(
                package_name
            )
        return self._pypi_cache[package_name]
