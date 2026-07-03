"""Code metrics extraction using radon and lizard libraries."""

import logging
from pathlib import Path

import lizard
from pydantic import BaseModel, Field
from radon.complexity import average_complexity, cc_visit
from radon.metrics import h_visit, mi_compute, mi_parameters
from radon.raw import analyze as analyze_raw

logger = logging.getLogger(__name__)

_HIGH_COMPLEXITY_THRESHOLD = 10
_LOG_INTERVAL = 100


class ComplexityMetrics(BaseModel):
    """Cyclomatic complexity metrics."""

    average_complexity: float
    max_complexity: float
    functions_count: int
    high_complexity_count: int


class MaintainabilityMetrics(BaseModel):
    """Maintainability index and related metrics."""

    maintainability_index: float
    halstead_volume: float
    halstead_difficulty: float
    halstead_effort: float


class RawMetrics(BaseModel):
    """Raw code metrics."""

    lines_of_code: int
    logical_lines: int
    comments: int
    comment_ratio: float
    blank_lines: int


class LizardMetrics(BaseModel):
    """Lizard-based code metrics."""

    average_function_length: float
    max_function_length: int
    average_cyclomatic_complexity: float
    max_cyclomatic_complexity: int
    functions_count: int
    token_count: int


class FileMetrics(BaseModel):
    """Complete metrics for a single file."""

    filepath: str
    complexity: ComplexityMetrics
    maintainability: MaintainabilityMetrics
    raw: RawMetrics
    lizard: LizardMetrics
    errors: list = Field(default_factory=list)


class RepositoryMetrics(BaseModel):
    """Aggregated metrics for a repository."""

    repo_path: str
    total_files: int
    python_files: int
    analysis_errors: int

    avg_cyclomatic_complexity: float
    max_cyclomatic_complexity: float
    total_functions: int
    high_complexity_functions: int

    avg_maintainability_index: float
    avg_halstead_volume: float
    avg_halstead_difficulty: float
    avg_halstead_effort: float

    total_lines_of_code: int
    total_logical_lines: int
    total_comments: int
    avg_comment_ratio: float

    avg_function_length: float
    max_function_length: int
    avg_token_count: float

    files_analyzed: int = Field(default=0)


class MetricsExtractor:
    """Extract code quality metrics from Python files."""

    def __init__(self, repo_path: str | Path) -> None:
        """Initialize metrics extractor."""
        self.repo_path = Path(repo_path)
        if not self.repo_path.exists():
            msg = f"Repository path does not exist: {repo_path}"
            raise ValueError(msg)

    def _extract_complexity_metrics(
        self, code: str
    ) -> ComplexityMetrics | None:
        """Extract cyclomatic complexity metrics."""
        try:
            complexity_results = cc_visit(code)
            if not complexity_results:
                return ComplexityMetrics(
                    average_complexity=0.0,
                    max_complexity=0,
                    functions_count=0,
                    high_complexity_count=0,
                )
            complexities = [r.complexity for r in complexity_results]
            high = sum(
                1 for c in complexities if c > _HIGH_COMPLEXITY_THRESHOLD
            )
            return ComplexityMetrics(
                average_complexity=average_complexity(complexity_results),
                max_complexity=max(complexities) if complexities else 0,
                functions_count=len(complexity_results),
                high_complexity_count=high,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Error extracting complexity metrics: %s", exc)
            return None

    def _extract_maintainability_metrics(
        self,
        code: str,
        raw_result: object,  # noqa: ARG002 (kept for API compatibility)
    ) -> MaintainabilityMetrics | None:
        """Extract maintainability index and Halstead metrics."""
        try:
            halstead_volume, complexity, logical_loc, comments = mi_parameters(
                code, count_multi=False
            )
            mi_result = mi_compute(
                halstead_volume, complexity, logical_loc, comments
            )
            halstead_data = h_visit(code)
            return MaintainabilityMetrics(
                maintainability_index=float(mi_result),
                halstead_volume=halstead_volume,
                halstead_difficulty=halstead_data.total.difficulty,
                halstead_effort=halstead_data.total.effort,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Error extracting maintainability metrics: %s", exc)
            return None

    def _extract_raw_metrics(
        self, code: str
    ) -> tuple[RawMetrics, object] | None:
        """Extract raw code metrics; returns (metrics, radon_result) or None."""
        try:
            raw_result = analyze_raw(code)
            loc = raw_result.loc
            comment_ratio = raw_result.comments / loc if loc > 0 else 0.0
            raw = RawMetrics(
                lines_of_code=loc,
                logical_lines=raw_result.lloc,
                comments=raw_result.comments,
                comment_ratio=comment_ratio,
                blank_lines=raw_result.blank,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Error extracting raw metrics: %s", exc)
            return None
        else:
            return raw, raw_result

    def _extract_lizard_metrics(self, filepath: str) -> LizardMetrics | None:
        """Extract lizard-based metrics."""
        try:
            result = lizard.analyze_file(filepath)
            if not result.function_list:
                return LizardMetrics(
                    average_function_length=0.0,
                    max_function_length=0,
                    average_cyclomatic_complexity=0.0,
                    max_cyclomatic_complexity=0,
                    functions_count=0,
                    token_count=0,
                )
            return LizardMetrics(
                average_function_length=result.average_nloc,
                max_function_length=max(f.length for f in result.function_list),
                average_cyclomatic_complexity=result.average_cyclomatic_complexity,
                max_cyclomatic_complexity=max(
                    f.cyclomatic_complexity for f in result.function_list
                ),
                functions_count=len(result.function_list),
                token_count=int(result.average_token_count),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Error extracting lizard metrics: %s", exc)
            return None

    def extract_file_metrics(self, filepath: str) -> FileMetrics | None:
        """Extract all metrics for a single file."""
        errors: list[str] = []
        code = Path(filepath).read_text()

        raw_pair = self._extract_raw_metrics(code)
        if raw_pair is None:
            errors.append("Failed to extract raw metrics")
            raw = RawMetrics(
                lines_of_code=0,
                logical_lines=0,
                comments=0,
                comment_ratio=0.0,
                blank_lines=0,
            )
            raw_result = None
        else:
            raw, raw_result = raw_pair

        complexity = self._extract_complexity_metrics(code)
        if complexity is None:
            errors.append("Failed to extract complexity metrics")
            complexity = ComplexityMetrics(
                average_complexity=0.0,
                max_complexity=0,
                functions_count=0,
                high_complexity_count=0,
            )

        maintainability = self._extract_maintainability_metrics(
            code, raw_result
        )
        if maintainability is None:
            errors.append("Failed to extract maintainability metrics")
            maintainability = MaintainabilityMetrics(
                maintainability_index=0.0,
                halstead_volume=0.0,
                halstead_difficulty=0.0,
                halstead_effort=0.0,
            )

        lizard_result = self._extract_lizard_metrics(filepath)
        if lizard_result is None:
            errors.append("Failed to extract lizard metrics")
            lizard_result = LizardMetrics(
                average_function_length=0.0,
                max_function_length=0,
                average_cyclomatic_complexity=0.0,
                max_cyclomatic_complexity=0,
                functions_count=0,
                token_count=0,
            )

        return FileMetrics(
            filepath=str(filepath),
            complexity=complexity,
            maintainability=maintainability,
            raw=raw,
            lizard=lizard_result,
            errors=errors,
        )

    def extract_repository_metrics(self) -> RepositoryMetrics:
        """Extract aggregated metrics for the entire repository."""
        python_files = list(self.repo_path.rglob("*.py"))
        file_metrics_list: list[FileMetrics] = []
        analysis_errors = 0

        logger.info("Found %d Python files", len(python_files))

        for idx, py_file in enumerate(python_files):
            if (idx + 1) % _LOG_INTERVAL == 0:
                logger.info("Processing file %d/%d", idx + 1, len(python_files))
            try:
                file_m = self.extract_file_metrics(str(py_file))
                if file_m:
                    file_metrics_list.append(file_m)
                    if file_m.errors:
                        analysis_errors += len(file_m.errors)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Error processing %s: %s", py_file, exc)
                analysis_errors += 1

        if not file_metrics_list:
            logger.warning("No files were successfully analyzed")
            return RepositoryMetrics(
                repo_path=str(self.repo_path),
                total_files=len(python_files),
                python_files=len(python_files),
                analysis_errors=analysis_errors,
                avg_cyclomatic_complexity=0.0,
                max_cyclomatic_complexity=0,
                total_functions=0,
                high_complexity_functions=0,
                avg_maintainability_index=0.0,
                avg_halstead_volume=0.0,
                avg_halstead_difficulty=0.0,
                avg_halstead_effort=0.0,
                total_lines_of_code=0,
                total_logical_lines=0,
                total_comments=0,
                avg_comment_ratio=0.0,
                avg_function_length=0.0,
                max_function_length=0,
                avg_token_count=0.0,
                files_analyzed=0,
            )

        def _avg(vals: list[float]) -> float:
            return sum(vals) / len(vals) if vals else 0.0

        complexities = [
            m.complexity.average_complexity for m in file_metrics_list
        ]
        max_complexities = [
            m.complexity.max_complexity for m in file_metrics_list
        ]
        mi_vals = [
            m.maintainability.maintainability_index for m in file_metrics_list
        ]
        h_vols = [m.maintainability.halstead_volume for m in file_metrics_list]
        h_diffs = [
            m.maintainability.halstead_difficulty for m in file_metrics_list
        ]
        h_effs = [m.maintainability.halstead_effort for m in file_metrics_list]
        fn_lens = [m.lizard.average_function_length for m in file_metrics_list]
        fn_lens_max = [m.lizard.max_function_length for m in file_metrics_list]
        tok_counts = [float(m.lizard.token_count) for m in file_metrics_list]
        c_ratios = [m.raw.comment_ratio for m in file_metrics_list]

        return RepositoryMetrics(
            repo_path=str(self.repo_path),
            total_files=len(python_files),
            python_files=len(python_files),
            analysis_errors=analysis_errors,
            avg_cyclomatic_complexity=_avg(complexities),
            max_cyclomatic_complexity=max(max_complexities)
            if max_complexities
            else 0,
            total_functions=sum(
                m.complexity.functions_count for m in file_metrics_list
            ),
            high_complexity_functions=sum(
                m.complexity.high_complexity_count for m in file_metrics_list
            ),
            avg_maintainability_index=_avg(mi_vals),
            avg_halstead_volume=_avg(h_vols),
            avg_halstead_difficulty=_avg(h_diffs),
            avg_halstead_effort=_avg(h_effs),
            total_lines_of_code=sum(
                m.raw.lines_of_code for m in file_metrics_list
            ),
            total_logical_lines=sum(
                m.raw.logical_lines for m in file_metrics_list
            ),
            total_comments=sum(m.raw.comments for m in file_metrics_list),
            avg_comment_ratio=_avg(c_ratios),
            avg_function_length=_avg(fn_lens),
            max_function_length=max(fn_lens_max) if fn_lens_max else 0,
            avg_token_count=_avg(tok_counts),
            files_analyzed=len(file_metrics_list),
        )

    def export_metrics_json(self, output_path: str | Path) -> None:
        """Export repository metrics to JSON file."""
        repo_metrics = self.extract_repository_metrics()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(repo_metrics.model_dump_json(indent=2))
        logger.info("Metrics exported to %s", output_path)
