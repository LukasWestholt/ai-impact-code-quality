"""Git commit-based code quality analysis."""

import logging
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import git
from pydantic import BaseModel, Field

from ai_impact_code_quality_github.metrics import (
    MetricsExtractor,
    RepositoryMetrics,
)

logger = logging.getLogger(__name__)

_HIGH_COMPLEXITY_THRESHOLD = 10


class CommitMetrics(BaseModel):
    """Metrics for a specific commit."""

    commit_hash: str
    commit_date: datetime
    author: str
    message: str
    metrics: RepositoryMetrics


class CommitRange(BaseModel):
    """Analysis results for a range of commits."""

    repo_path: str
    start_commit: CommitMetrics
    end_commit: CommitMetrics
    metric_changes: dict = Field(default_factory=dict)
    quality_improved: bool
    quality_score_change: float


class GitCommitAnalyzer:
    """Analyze code quality changes across git commits."""

    def __init__(self, repo_path: str | Path) -> None:
        """Initialize the git commit analyzer."""
        self.repo_path = Path(repo_path)
        try:
            self.repo = git.Repo(self.repo_path)
        except git.InvalidGitRepositoryError as e:
            msg = f"Invalid git repository: {repo_path}"
            raise ValueError(msg) from e

    def extract_metrics_at_commit(
        self,
        commit: git.Commit,
    ) -> CommitMetrics | None:
        """Extract metrics for a specific commit."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            try:
                commit.repo.git.checkout(commit.hexsha, "--", ".")
                for item in self.repo_path.iterdir():
                    if item.name == ".git":
                        continue
                    if item.is_dir():
                        shutil.copytree(
                            item,
                            tmpdir_path / item.name,
                            ignore=shutil.ignore_patterns(".git"),
                        )
                    else:
                        shutil.copy2(item, tmpdir_path / item.name)

                extractor = MetricsExtractor(tmpdir_path)
                metrics = extractor.extract_repository_metrics()

                return CommitMetrics(
                    commit_hash=commit.hexsha,
                    commit_date=datetime.fromtimestamp(
                        commit.committed_date,
                        tz=UTC,
                    ),
                    author=commit.author.name or "unknown",
                    message=str(commit.message.strip()),
                    metrics=metrics,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to extract metrics for commit %s: %s",
                    commit.hexsha,
                    exc,
                )
                return None
            finally:
                try:
                    self.repo.git.checkout("HEAD", "--", ".")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to reset repository: %s", exc)

    def get_commit_by_ref(self, ref: str) -> git.Commit:
        """Get a commit by reference (SHA, branch name, tag, etc.)."""
        try:
            return self.repo.commit(ref)
        except git.BadName as e:
            msg = f"Invalid git reference: {ref}"
            raise ValueError(msg) from e

    def get_commits_before_date(
        self, date: datetime, limit: int = 1
    ) -> list[git.Commit]:
        """Get the latest commit(s) before a specific date."""
        commits = []
        for commit in self.repo.iter_commits():
            commit_date = datetime.fromtimestamp(commit.committed_date, tz=UTC)
            if commit_date < date:
                commits.append(commit)
                if len(commits) >= limit:
                    break
        return commits

    def get_first_commit_on_or_after_date(
        self,
        date: datetime,
    ) -> git.Commit | None:
        """Return the chronologically first commit on or after *date*.

        iter_commits() yields newest-first.  We keep updating a pointer while
        commits are >= date; the last update before hitting an older commit is
        the oldest commit that still satisfies the condition.
        """
        result: git.Commit | None = None
        for commit in self.repo.iter_commits():
            if datetime.fromtimestamp(commit.committed_date, tz=UTC) >= date:
                result = commit
            else:
                break
        return result

    def compare_commits(
        self,
        old_ref: str,
        new_ref: str = "HEAD",
        old_date: datetime | None = None,
        new_date: datetime | None = None,
    ) -> CommitRange:
        """Compare code quality metrics between two commits."""
        if old_date and not old_ref:
            old_commits = self.get_commits_before_date(old_date, limit=1)
            if not old_commits:
                msg = f"No commits found before date {old_date}"
                raise ValueError(msg)
            old_commit = old_commits[0]
        else:
            old_commit = self.get_commit_by_ref(old_ref)

        if new_date and new_ref == "HEAD":
            new_commits = self.get_commits_before_date(new_date, limit=1)
            if not new_commits:
                msg = f"No commits found before date {new_date}"
                raise ValueError(msg)
            new_commit = new_commits[0]
        else:
            new_commit = self.get_commit_by_ref(new_ref)

        logger.info(
            "Comparing commits: %s -> %s",
            old_commit.hexsha[:8],
            new_commit.hexsha[:8],
        )

        old_metrics = self.extract_metrics_at_commit(old_commit)
        new_metrics = self.extract_metrics_at_commit(new_commit)

        if not old_metrics or not new_metrics:
            msg = "Failed to extract metrics for one or both commits"
            raise ValueError(msg)

        metric_changes = self._calculate_metric_changes(
            old_metrics.metrics,
            new_metrics.metrics,
        )
        quality_improved = self._assess_quality_improvement(metric_changes)
        quality_score_change = self._calculate_quality_score(metric_changes)

        return CommitRange(
            repo_path=str(self.repo_path),
            start_commit=old_metrics,
            end_commit=new_metrics,
            metric_changes=metric_changes,
            quality_improved=quality_improved,
            quality_score_change=quality_score_change,
        )

    def _calculate_metric_changes(
        self,
        old_metrics: RepositoryMetrics,
        new_metrics: RepositoryMetrics,
    ) -> dict:
        """Calculate percentage changes for all metrics."""
        changes = {}

        for field, field_info in RepositoryMetrics.model_fields.items():
            if field_info.annotation not in (int, float):
                continue
            old_val = getattr(old_metrics, field, 0)
            new_val = getattr(new_metrics, field, 0)

            if old_val == 0:
                changes[field] = 0.0 if new_val == 0 else float("inf")
            else:
                changes[field] = ((new_val - old_val) / abs(old_val)) * 100

        return changes

    def _assess_quality_improvement(self, metric_changes: dict) -> bool:
        """Assess if code quality has improved based on metric changes."""
        lower_is_better = [
            "avg_cyclomatic_complexity",
            "avg_halstead_difficulty",
            "avg_halstead_effort",
        ]
        higher_is_better = [
            "avg_maintainability_index",
            "avg_comment_ratio",
        ]

        improvement_score = 0
        total_weighted = 0

        for metric, change in metric_changes.items():
            if metric in lower_is_better:
                improvement_score += max(0, -change)
                total_weighted += 100
            elif metric in higher_is_better:
                improvement_score += max(0, change)
                total_weighted += 100

        if total_weighted == 0:
            return False

        average_improvement = improvement_score / (total_weighted / 100)
        return average_improvement > 0

    def _calculate_quality_score(self, metric_changes: dict) -> float:
        """Calculate an overall quality score change."""
        weights = {
            "avg_cyclomatic_complexity": -2.0,
            "avg_maintainability_index": 2.0,
            "avg_halstead_difficulty": -1.5,
            "avg_halstead_effort": -1.0,
            "avg_comment_ratio": 1.5,
            "avg_function_length": -1.0,
        }

        weighted_sum = 0.0
        total_weight = 0.0

        for metric, weight in weights.items():
            if metric in metric_changes:
                change = metric_changes[metric]
                change = max(-100, min(100, change))
                weighted_sum += change * weight
                total_weight += abs(weight)

        if total_weight == 0:
            return 0.0

        return weighted_sum / total_weight

    def find_quality_regression_point(
        self,
        start_ref: str,
        end_ref: str = "HEAD",
    ) -> git.Commit | None:
        """Use binary search to find when code quality started degrading."""
        start_commit = self.get_commit_by_ref(start_ref)
        end_commit = self.get_commit_by_ref(end_ref)  # noqa: F841

        commits_to_check = list(
            self.repo.iter_commits(f"{start_ref}..{end_ref}")
        )
        if not commits_to_check:
            logger.info("No commits found in the specified range")
            return None

        logger.info("Found %d commits to analyze", len(commits_to_check))

        start_metrics = self.extract_metrics_at_commit(start_commit)
        if not start_metrics:
            logger.error("Failed to extract metrics for start commit")
            return None

        baseline_quality = self._calculate_quality_score(
            self._calculate_metric_changes(
                start_metrics.metrics, start_metrics.metrics
            ),
        )

        left, right = 0, len(commits_to_check) - 1
        regression_point = None

        while left <= right:
            mid = (left + right) // 2
            mid_commit = commits_to_check[mid]

            logger.info(
                "Checking commit %d/%d: %s",
                mid,
                len(commits_to_check),
                mid_commit.hexsha[:8],
            )

            mid_metrics = self.extract_metrics_at_commit(mid_commit)
            if not mid_metrics:
                right = mid - 1
                continue

            quality_score = self._calculate_quality_score(
                self._calculate_metric_changes(
                    start_metrics.metrics, mid_metrics.metrics
                ),
            )

            if quality_score < baseline_quality:
                regression_point = mid_commit
                right = mid - 1
            else:
                left = mid + 1

        return regression_point
