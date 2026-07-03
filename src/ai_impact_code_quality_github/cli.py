"""Command-line interface for AI impact code quality analysis."""

import concurrent.futures
import contextlib
import csv as csv_mod
import io
import json
import logging
import statistics
from collections import defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from ai_impact_code_quality_github.api.search import GitHubAPIClient
from ai_impact_code_quality_github.commit_analyzer import (
    CommitRange,
    GitCommitAnalyzer,
)
from ai_impact_code_quality_github.crawler import AgentRepoCrawler
from ai_impact_code_quality_github.metrics import (
    MetricsExtractor,
    RepositoryMetrics,
)
from ai_impact_code_quality_github.pipeline import run_repo_pipeline
from ai_impact_code_quality_github.signal import (
    AI_TOOL_MARKER_MAP,
    ALL_TOOLS,
    S1_SEARCH_DIR_PATHS,
    S1_SEARCH_MARKERS,
)
from ai_impact_code_quality_github.snapshot import RepoRecord

console = Console()
app = typer.Typer(
    help="Analyze code quality changes with AI coding tools",
    no_args_is_help=True,
)


def setup_logging(log_level: str = "INFO") -> None:
    """Configure logging with Rich formatting."""
    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


@app.callback()
def main(
    debug: Annotated[
        bool,
        typer.Option("-d", "--debug", help="Enable debug logging"),
    ] = False,
) -> None:
    """AI Impact: Analyze code quality changes with AI coding tools."""
    setup_logging("DEBUG" if debug else "INFO")
    logger = logging.getLogger(__name__)
    if debug:
        logger.debug("Debug mode enabled")


@app.command()
def search(
    output: Annotated[
        str,
        typer.Option("-o", "--output", help="Output JSON file for repo list"),
    ] = "repos.json",
    max_results: Annotated[
        int,
        typer.Option("-m", "--max", help="Maximum repos per marker file"),
    ] = 1000,
) -> None:
    """Search GitHub for repos containing AI tool marker files (S1 signals).

    Queries all known S1 marker filenames via GitHub code search and writes a
    deduplicated JSON list of candidate repository full_names.  Language
    qualifiers are intentionally omitted here: .md files are never classified
    as Python/TypeScript by GitHub's indexer, so language filtering is done
    in the filter-repos step via the metadata API.
    """
    logger = logging.getLogger(__name__)
    client = GitHubAPIClient()

    found: set[str] = set()
    for marker in S1_SEARCH_MARKERS:
        logger.info("Searching: filename:%s …", marker)
        repos = client.search_repos_by_filename(marker, max_results=max_results)
        logger.info("  → %d repos", len(repos))
        found.update(repos)
    for dir_path in S1_SEARCH_DIR_PATHS:
        logger.info("Searching: path:%s …", dir_path)
        repos = client.search_repos_by_path(dir_path, max_results=max_results)
        logger.info("  → %d repos", len(repos))
        found.update(repos)

    repo_list = sorted(found)
    output_path = Path(output)
    output_path.write_text(json.dumps(repo_list, indent=2), encoding="utf-8")

    console.print("\n[green]Search finished.[/green]")
    console.print(f"Total unique repos found: {len(repo_list)}")
    console.print(f"Written to: {output_path}")


@app.command(name="filter-repos")
def filter_repos(  # noqa: C901
    input_file: Annotated[
        str,
        typer.Option("-i", "--input", help="JSON repo list from `search`"),
    ] = "repos.json",
    output_file: Annotated[
        str,
        typer.Option(
            "-o", "--output", help="Output JSON with filtered metadata"
        ),
    ] = "filtered_repos.json",
    min_stars: Annotated[
        int,
        typer.Option("--min-stars", help="Minimum GitHub stars (0 = no limit)"),
    ] = 0,
    created_before: Annotated[
        str,
        typer.Option(
            "--created-before", help="Repo must predate this date (YYYY-MM-DD)"
        ),
    ] = "2026-01-01",
    workers: Annotated[
        int,
        typer.Option("-w", "--workers", help="Parallel API workers"),
    ] = 5,
) -> None:
    """Filter a candidate repo list against study inclusion criteria.

    Checks stars, creation date, language (Python/TypeScript), and S1 AI
    markers via GitHub API only, no cloning required.  Writes a JSON list
    of passing repos with metadata and detected signal tier.

    Each worker creates its own API client to avoid shared connection-pool
    state under concurrent load.
    """
    logger = logging.getLogger(__name__)

    cutoff = date.fromisoformat(created_before)
    candidates: list[str] = json.loads(Path(input_file).read_text())
    logger.info("Loaded %d candidates from %s", len(candidates), input_file)

    def _check(repo_name: str) -> dict | None:
        # Each invocation gets its own client so threads don't share httpx
        # connection pools or rate-limit state.
        local_client = GitHubAPIClient()
        meta = local_client.get_repo_metadata(repo_name)
        if meta is None:
            return None
        if meta.get("archived") or meta.get("fork"):
            return None
        if meta.get("stars", 0) < min_stars:
            return None
        lang = (meta.get("language") or "").lower()
        if lang not in ("python", "typescript"):
            return None
        created = meta.get("created_at", "")
        if created and date.fromisoformat(created[:10]) >= cutoff:
            return None

        signal_tier: str | None = None
        for marker in (m for t in ALL_TOOLS for m in t.file_markers):
            if local_client.has_file(repo_name, marker):
                signal_tier = "S1"
                break

        return {**meta, "signal_tier": signal_tier}

    passing: list[dict] = []
    total = len(candidates)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_check, r): r for r in candidates}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            repo = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Error checking %s: %s", repo, exc)
                continue
            if result:
                passing.append(result)
            if i % 100 == 0:
                logger.info(
                    "Progress: %d / %d checked, %d passing",
                    i,
                    total,
                    len(passing),
                )
                # Write intermediate results so the run is resumable.
                _write_results(passing, output_file)

    passing.sort(key=lambda r: r["stars"], reverse=True)
    _write_results(passing, output_file)

    console.print("\n[green]Filter done.[/green]")
    console.print(f"Checked:  {total}")
    console.print(f"Passing:  {len(passing)}")
    s1_count = sum(1 for r in passing if r.get("signal_tier") == "S1")
    console.print(f"With S1:  {s1_count}")
    console.print(f"Written to: {output_file}")


def _write_results(results: list[dict], path: str) -> None:
    sorted_results = sorted(results, key=lambda r: r["stars"], reverse=True)
    Path(path).write_text(
        json.dumps(sorted_results, indent=2), encoding="utf-8"
    )


@app.command(name="run-pipeline")
def run_pipeline(
    input_file: Annotated[
        str,
        typer.Option(
            "-i", "--input", help="JSON from filter-repos (list of repo dicts)"
        ),
    ] = "filtered_all.json",
    output_file: Annotated[
        str,
        typer.Option(
            "-o", "--output", help="Output NDJSON with RepoRecord results"
        ),
    ] = "pipeline_results.ndjson",
    max_repos: Annotated[
        int,
        typer.Option(
            "-n", "--max-repos", help="Maximum repos to process (0 = all)"
        ),
    ] = 0,
    workers: Annotated[
        int,
        typer.Option("-w", "--workers", help="Parallel repo pipelines"),
    ] = 3,
    include_s3: Annotated[
        bool,
        typer.Option(
            "--include-s3/--no-s3", help="Fall back to S3 keyword signals"
        ),
    ] = False,
) -> None:
    """Run the full ITS pipeline on a filtered repo list.

    Reads the JSON produced by filter-repos, clones each repo, detects the
    AI adoption signal, extracts snapshot metrics, and appends each result as
    a JSON line to the output NDJSON file.  Results are written incrementally
    so the run can be interrupted and resumed.
    """
    logger = logging.getLogger(__name__)

    entries: list[dict] = json.loads(Path(input_file).read_text())
    if max_repos:
        entries = entries[:max_repos]

    logger.info(
        "Running pipeline on %d repos with %d workers …", len(entries), workers
    )

    # Re-open output in append mode to support resuming interrupted runs.
    done_ids: set[str] = set()
    output_path = Path(output_file)
    if output_path.exists():
        for line in output_path.read_text().splitlines():
            with contextlib.suppress(Exception):
                done_ids.add(json.loads(line)["repo_id"])
    remaining = [e for e in entries if e["full_name"] not in done_ids]
    logger.info(
        "Already done: %d; remaining: %d", len(done_ids), len(remaining)
    )

    def _run(entry: dict) -> str:
        repo_id = entry["full_name"]
        repo_url = f"https://github.com/{repo_id}.git"
        language = (entry.get("language") or "python").lower()
        signal_tier = entry.get("signal_tier")
        is_control = bool(entry.get("is_control", False))
        treatment_date_raw = entry.get("treatment_date")
        treatment_date: datetime | None = None
        if treatment_date_raw:
            treatment_date = datetime.fromisoformat(treatment_date_raw)
        record = run_repo_pipeline(
            repo_url=repo_url,
            repo_id=repo_id,
            language=language,
            is_control=is_control,
            treatment_date=treatment_date,
            signal_tier=signal_tier,
            include_s3=include_s3,
        )
        return record.model_dump_json()

    completed = 0
    failed = 0
    with (
        output_path.open("a", encoding="utf-8") as fh,
        concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = {pool.submit(_run, e): e for e in remaining}
        for fut in concurrent.futures.as_completed(futures):
            entry = futures[fut]
            repo_id = entry["full_name"]
            try:
                line = fut.result()
                fh.write(line + "\n")
                fh.flush()
                completed += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pipeline failed for %s: %s", repo_id, exc)
                failed += 1
            if (completed + failed) % 10 == 0:
                logger.info(
                    "Done: %d / %d (failed: %d)",
                    completed + failed,
                    len(remaining),
                    failed,
                )

    console.print("\n[green]Pipeline run complete.[/green]")
    console.print(f"Processed: {completed}")
    console.print(f"Failed:    {failed}")
    console.print(f"Written to: {output_path}")


def _synthetic_cutoffs_by_language(
    pipeline_path: Path,
) -> tuple[dict[str, str], dict[str, int]]:
    """Return per-language (cutoffs, counts) from a pipeline NDJSON.

    cutoffs maps language → ISO-format median treatment date.
    counts  maps language → number of treated repos contributing to the median.
    Raises SystemExit via typer if no treated records are found.
    """
    logger = logging.getLogger(__name__)
    timestamps: dict[str, list[float]] = {}
    for raw in pipeline_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()  # noqa: PLW2901
        if not raw:
            continue
        try:
            rec = RepoRecord.model_validate_json(raw)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping malformed pipeline line: %s", exc)
            continue
        if not rec.is_control and rec.treatment_date is not None:
            lang = rec.language.lower()
            timestamps.setdefault(lang, []).append(
                rec.treatment_date.timestamp()
            )
    if not timestamps:
        console.print(
            "[red]Error: no treated repos with treatment_date found.[/red]"
        )
        raise typer.Exit(1)
    cutoffs = {
        lang: datetime.fromtimestamp(statistics.median(ts), tz=UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        for lang, ts in timestamps.items()
    }
    counts = {lang: len(ts) for lang, ts in timestamps.items()}
    return cutoffs, counts


def _repo_has_ai_signal(client: GitHubAPIClient, repo_name: str) -> bool:
    """Return True if any S1 AI-tool marker is present in *repo_name*."""
    return any(
        client.has_directory(repo_name, m)
        if m.endswith("/")
        else client.has_file(repo_name, m)
        for m in AI_TOOL_MARKER_MAP
    )


def _check_candidate(
    repo_name: str,
    min_stars: int,
    creation_cutoff: date,
    cutoffs: dict[str, str],
) -> dict | None:
    """Fetch metadata and apply inclusion criteria; return entry or None.

    Uses the per-language synthetic cutoff so that python controls get
    the python-treated median and typescript controls get the typescript
    median.  Skips repos whose language has no cutoff (no treated repos
    in that stratum).  Re-verifies that no S1 AI markers are present so
    the control group stays clean regardless of the candidate source.
    """
    client = GitHubAPIClient()
    meta = client.get_repo_metadata(repo_name)
    if (
        meta is None
        or meta.get("archived")
        or meta.get("fork")
        or meta.get("stars", 0) < min_stars
    ):
        return None
    lang = (meta.get("language") or "").lower()
    if lang not in ("python", "typescript") or lang not in cutoffs:
        return None
    created_raw = meta.get("created_at") or ""
    if created_raw:
        with contextlib.suppress(ValueError):
            if date.fromisoformat(created_raw[:10]) >= creation_cutoff:
                return None
    if _repo_has_ai_signal(client, repo_name):
        return None
    return {
        "full_name": repo_name,
        "language": lang,
        "treatment_date": cutoffs[lang],
        "is_control": True,
    }


@app.command(name="select-controls")
def select_controls(
    candidates: Annotated[
        str,
        typer.Option(
            "-c",
            "--candidates",
            help="JSON list of control-candidate repo names",
        ),
    ],
    pipeline_results: Annotated[
        str,
        typer.Option(
            "-p",
            "--pipeline-results",
            help="NDJSON of RepoRecord output from run-pipeline",
        ),
    ],
    output: Annotated[
        str,
        typer.Option("-o", "--output", help="Output JSON path"),
    ] = "control_repos.json",
    min_stars: Annotated[
        int,
        typer.Option("--min-stars", help="Minimum GitHub stars for inclusion"),
    ] = 500,
    max_workers: Annotated[
        int,
        typer.Option("-w", "--max-workers", help="Parallel API workers"),
    ] = 5,
) -> None:
    """Select a balanced control group from candidate repos.

    Reads a JSON list of candidate repo names (repos with no detected AI
    signal), applies the same study inclusion criteria as treated repos
    (created before 2020-01-01, >= min_stars stars, Python or TypeScript),
    and assigns them the synthetic treatment cutoff: the median
    treatment_date across all non-control RepoRecord entries in the
    pipeline results NDJSON.

    Output is a JSON array ready to feed into run-pipeline:
        [{"repo": "owner/repo", "language": "python",
          "treatment_date": "YYYY-MM-DDTHH:MM:SSZ", "is_control": true}, ...]
    """
    logger = logging.getLogger(__name__)

    candidates_path = Path(candidates)
    if not candidates_path.exists():
        console.print(
            f"[red]Error: candidates file not found: {candidates}[/red]"
        )
        raise typer.Exit(1)
    candidate_repos: list[str] = json.loads(
        candidates_path.read_text(encoding="utf-8")
    )
    logger.info(
        "Loaded %d candidates from %s", len(candidate_repos), candidates
    )

    pipeline_path = Path(pipeline_results)
    if not pipeline_path.exists():
        console.print(
            f"[red]Error: pipeline-results not found: {pipeline_results}[/red]"
        )
        raise typer.Exit(1)

    cutoffs, counts = _synthetic_cutoffs_by_language(pipeline_path)
    for lang, cutoff_iso in sorted(cutoffs.items()):
        logger.info(
            "Synthetic cutoff for %s (median of %d treated): %s",
            lang,
            counts[lang],
            cutoff_iso,
        )

    creation_cutoff = date(2020, 1, 1)
    passing: list[dict] = []
    total = len(candidate_repos)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _check_candidate, r, min_stars, creation_cutoff, cutoffs
            ): r
            for r in candidate_repos
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            repo = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Error checking %s: %s", repo, exc)
                continue
            if result:
                passing.append(result)
            if i % 50 == 0:
                logger.info(
                    "Progress: %d/%d checked, %d passing",
                    i,
                    total,
                    len(passing),
                )

    passing.sort(key=lambda r: r["repo"])
    Path(output).write_text(json.dumps(passing, indent=2), encoding="utf-8")

    console.print("\n[green]Control selection done.[/green]")
    console.print(f"Candidates checked:  {total}")
    console.print(f"Controls selected:   {len(passing)}")
    for lang, cutoff_iso in sorted(cutoffs.items()):
        console.print(f"Cutoff ({lang}):      {cutoff_iso}")
    console.print(f"Written to:          {output}")


@app.command(name="summarize")
def summarize(  # noqa: C901, PLR0912
    pipeline_results: Annotated[
        str,
        typer.Option(
            "-p",
            "--pipeline-results",
            help="NDJSON of RepoRecord output from run-pipeline",
        ),
    ],
    csv_output: Annotated[
        str | None,
        typer.Option("--csv", help="Write CSV summary to this path"),
    ] = None,
) -> None:
    """Print per-language summary statistics from pipeline NDJSON output.

    Groups records by language, then treated vs. control, then snapshot label.
    Lint warnings per kloc are shown per-language only. They are NOT
    comparable across Python (ruff) and TypeScript (eslint).
    """
    pipeline_path = Path(pipeline_results)
    if not pipeline_path.exists():
        console.print(
            f"[red]Error: pipeline-results not found: {pipeline_results}[/red]"
        )
        raise typer.Exit(1)

    logger = logging.getLogger(__name__)

    # language -> group_label -> snapshot_label -> metric_name -> values
    groups: dict[str, dict[str, dict[str, dict[str, list[float | None]]]]] = (
        defaultdict(
            lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        )
    )

    snapshot_metrics = [
        "avg_cyclomatic_complexity",
        "loc_total",
        "lint_warnings_per_kloc",
        "test_file_ratio",
        "test_count_per_kloc",
        "test_density",
    ]

    for raw in pipeline_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()  # noqa: PLW2901
        if not raw:
            continue
        try:
            rec = RepoRecord.model_validate_json(raw)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping malformed line: %s", exc)
            continue
        lang = rec.language.lower()
        group = "control" if rec.is_control else "treated"
        for snap in rec.snapshots:
            label = snap.label.value
            bucket = groups[lang][group][label]
            for col in snapshot_metrics:
                bucket[col].append(getattr(snap, col))

    def _mean(vals: list[float | None]) -> str:
        nums = [v for v in vals if v is not None]
        return f"{statistics.mean(nums):.3f}" if nums else "—"

    def _n(vals: list[float | None]) -> int:
        return sum(1 for v in vals if v is not None)

    snap_labels = ["T-6", "T-1", "T+1", "T+6"]
    headers = [
        "language",
        "group",
        "snapshot",
        "N",
        "CC",
        "LOC",
        "lint/kloc†",
        "test_ratio",
        "test/kloc",
        "test_dens",
    ]

    rows: list[list[str]] = []
    for lang in sorted(groups):
        for group in ("treated", "control"):
            if group not in groups[lang]:
                continue
            for label in snap_labels:
                if label not in groups[lang][group]:
                    continue
                bucket = groups[lang][group][label]
                rows.append(
                    [
                        lang,
                        group,
                        label,
                        str(_n(bucket["avg_cyclomatic_complexity"])),
                        _mean(bucket["avg_cyclomatic_complexity"]),
                        _mean(bucket["loc_total"]),
                        _mean(bucket["lint_warnings_per_kloc"]),
                        _mean(bucket["test_file_ratio"]),
                        _mean(bucket["test_count_per_kloc"]),
                        _mean(bucket["test_density"]),
                    ]
                )

    table = Table(title="Per-language snapshot summary", show_lines=False)
    for h in headers:
        table.add_column(h, no_wrap=True)
    prev_lang = ""
    for row in rows:
        if row[0] != prev_lang and prev_lang:
            table.add_section()
        prev_lang = row[0]
        table.add_row(*row)
    console.print(table)
    console.print(
        "[dim]† lint/kloc: Python = ruff, TypeScript = eslint, "
        "not comparable across languages[/dim]"
    )

    if csv_output:
        buf = io.StringIO()
        writer = csv_mod.writer(buf)
        writer.writerow(headers)
        writer.writerows(rows)
        Path(csv_output).write_text(buf.getvalue(), encoding="utf-8")
        console.print(f"CSV written to: {csv_output}")


@app.command()
def crawl(
    seed_repo: Annotated[
        str,
        typer.Option("-s", "--seed", help="Seed repository"),
    ],
    max_repos: Annotated[
        int,
        typer.Option("-m", "--max-repos", help="Maximum repositories to visit"),
    ] = 1000,
    control_output: Annotated[
        str | None,
        typer.Option(
            "--control-output",
            help="Output JSON file for control-candidate repos",
        ),
    ] = None,
) -> None:
    """Crawl GitHub repositories using a seed repository."""
    logger = logging.getLogger(__name__)
    client = GitHubAPIClient()
    crawler = AgentRepoCrawler(api_client=client)
    crawler.max_repos = max_repos

    logger.info(
        "Starting snowball crawl from %s (max %d repos)", seed_repo, max_repos
    )

    try:
        crawler.parallel_crawl(seed_repo)
    except KeyboardInterrupt:
        logger.info("Crawl interrupted by user.")

    console.print("\n[green]Crawl Finished.[/green]")
    console.print(f"Total Repos Visited: {len(crawler.visited_repos)}")
    console.print(f"Agent-Specific Repos Found: {len(crawler.agent_repos)}")
    console.print(f"Control Candidates:  {len(crawler.control_candidates)}")
    if control_output:
        Path(control_output).write_text(
            json.dumps(sorted(crawler.control_candidates), indent=2),
            encoding="utf-8",
        )
        console.print(f"Control candidates written to: {control_output}")


@app.command()
def metrics(
    repo_path: Annotated[
        str,
        typer.Option("-p", "--path", help="Path to repository to analyze"),
    ] = ".",
    output: Annotated[
        str | None,
        typer.Option(
            "-o", "--output", help="Output file for JSON metrics (optional)"
        ),
    ] = None,
) -> None:
    """Extract and display code quality metrics from a repository."""
    logger = logging.getLogger(__name__)

    repo_path_obj = Path(repo_path)
    if not repo_path_obj.exists():
        console.print(
            f"[red]Error: Repository path does not exist: {repo_path}[/red]"
        )
        raise typer.Exit(1)

    console.print(f"[bold]Analyzing repository:[/bold] {repo_path_obj}")

    try:
        extractor = MetricsExtractor(repo_path_obj)
        repo_metrics = extractor.extract_repository_metrics()

        if output:
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(repo_metrics.model_dump(), indent=2),
                encoding="utf-8",
            )
            console.print(f"[green]✓[/green] Metrics exported to {output_path}")

        _display_repository_metrics(repo_metrics)

    except Exception as exc:
        console.print(f"[red]Error analyzing repository: {exc}[/red]")
        logger.exception("Detailed error:")
        raise typer.Exit(1) from exc


@app.command()
def analyze_commits(  # noqa: PLR0913
    repo_path: Annotated[
        str,
        typer.Option("-p", "--path", help="Path to git repository to analyze"),
    ] = ".",
    old_commit: Annotated[
        str | None,
        typer.Option(
            "-o", "--old-commit", help="Old commit reference (SHA, branch, tag)"
        ),
    ] = None,
    new_commit: Annotated[
        str | None,
        typer.Option(
            "-n", "--new-commit", help="New commit reference (default: HEAD)"
        ),
    ] = None,
    old_date: Annotated[
        str | None,
        typer.Option(
            "-od",
            "--old-date",
            help="Find commit before this date (YYYY-MM-DD)",
        ),
    ] = None,
    new_date: Annotated[
        str | None,
        typer.Option(
            "-nd",
            "--new-date",
            help="Find commit before this date (YYYY-MM-DD)",
        ),
    ] = None,
    output: Annotated[
        str | None,
        typer.Option(
            "-out", "--output", help="Output file for JSON results (optional)"
        ),
    ] = None,
) -> None:
    """Compare code quality metrics between two git commits.

    Examples:
        ai-impact analyze-commits -p . -o abc123 -n def456
        ai-impact analyze-commits -p . -od 2022-06-20 -n HEAD
        ai-impact analyze-commits -p . -o main -n feature/branch

    """
    logger = logging.getLogger(__name__)

    repo_path_obj = Path(repo_path)
    if not repo_path_obj.exists():
        console.print(
            f"[red]Error: Repository path does not exist: {repo_path}[/red]"
        )
        raise typer.Exit(1)

    try:
        analyzer = GitCommitAnalyzer(repo_path_obj)

        old_datetime: datetime | None = None
        new_datetime: datetime | None = None
        if old_date:
            try:
                old_datetime = datetime.fromisoformat(old_date)
            except ValueError:
                console.print(
                    f"[red]Invalid date format for --old-date: {old_date}[/red]"
                )
                raise typer.Exit(1) from None
        if new_date:
            try:
                new_datetime = datetime.fromisoformat(new_date)
            except ValueError:
                console.print(
                    f"[red]Invalid date format for --new-date: {new_date}[/red]"
                )
                raise typer.Exit(1) from None

        old_ref = old_commit or ""
        new_ref = new_commit or "HEAD"

        console.print(
            "[bold]Analyzing code quality changes across commits...[/bold]"
        )
        console.print()

        comparison = analyzer.compare_commits(
            old_ref=old_ref,
            new_ref=new_ref,
            old_date=old_datetime,
            new_date=new_datetime,
        )

        if output:
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(comparison.model_dump(mode="json"), indent=2),
                encoding="utf-8",
            )
            console.print(
                f"[green]✓[/green] Analysis exported to {output_path}"
            )

        _display_commit_comparison(comparison)

    except ValueError as exc:
        console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(1) from exc
    except Exception as exc:
        console.print(f"[red]Error analyzing commits: {exc}[/red]")
        logger.exception("Detailed error:")
        raise typer.Exit(1) from exc


@app.command()
def find_regression(
    repo_path: Annotated[
        str,
        typer.Option("-p", "--path", help="Path to git repository to analyze"),
    ] = ".",
    start_commit: Annotated[
        str,
        typer.Option("-s", "--start", help="Starting commit reference (older)"),
    ] = "HEAD~100",
    end_commit: Annotated[
        str,
        typer.Option(
            "-e", "--end", help="Ending commit reference (newer, default: HEAD)"
        ),
    ] = "HEAD",
) -> None:
    """Find when code quality started degrading using binary search.

    Example:
        ai-impact find-regression -p . -s v1.0.0 -e HEAD

    """
    logger = logging.getLogger(__name__)

    repo_path_obj = Path(repo_path)
    if not repo_path_obj.exists():
        console.print(
            f"[red]Error: Repository path does not exist: {repo_path}[/red]"
        )
        raise typer.Exit(1)

    try:
        analyzer = GitCommitAnalyzer(repo_path_obj)

        console.print("[bold]Searching for quality regression point...[/bold]")
        console.print(f"Range: {start_commit} -> {end_commit}")
        console.print()

        regression_commit = analyzer.find_quality_regression_point(
            start_ref=start_commit,
            end_ref=end_commit,
        )

        if regression_commit:
            console.print("[yellow]Quality regression point found:[/yellow]")
            console.print(f"  Commit: {regression_commit.hexsha[:12]}")
            console.print(f"  Author:  {regression_commit.author.name}")
            console.print(f"  Date:    {regression_commit.committed_date}")
            msg_text = str(regression_commit.message).split("\n")[0]
            console.print(f"  Message: {msg_text}")
        else:
            console.print("[green]No quality regression found in range[/green]")

    except ValueError as exc:
        console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(1) from exc
    except Exception as exc:
        console.print(f"[red]Error finding regression: {exc}[/red]")
        logger.exception("Detailed error:")
        raise typer.Exit(1) from exc


def _display_repository_metrics(metrics: RepositoryMetrics) -> None:
    """Display repository metrics in a formatted table."""
    summary_table = Table(title="Repository Metrics Summary")
    summary_table.add_column("Metric", style="cyan", no_wrap=True)
    summary_table.add_column("Value", style="magenta")

    summary_data = [
        ("Repository Path", metrics.repo_path),
        ("Total Python Files", str(metrics.python_files)),
        ("Files Analyzed", str(metrics.files_analyzed)),
        ("Analysis Errors", str(metrics.analysis_errors)),
        ("", ""),
        ("Total Lines of Code", f"{metrics.total_lines_of_code:,}"),
        ("Total Logical Lines", f"{metrics.total_logical_lines:,}"),
        ("Total Comments", f"{metrics.total_comments:,}"),
        ("Avg Comment Ratio", f"{metrics.avg_comment_ratio:.2%}"),
        ("", ""),
        (
            "Avg Cyclomatic Complexity",
            f"{metrics.avg_cyclomatic_complexity:.2f}",
        ),
        ("Max Cyclomatic Complexity", str(metrics.max_cyclomatic_complexity)),
        ("Total Functions", str(metrics.total_functions)),
        ("High Complexity Functions", str(metrics.high_complexity_functions)),
        ("", ""),
        (
            "Avg Maintainability Index",
            f"{metrics.avg_maintainability_index:.2f}",
        ),
        ("Avg Halstead Volume", f"{metrics.avg_halstead_volume:.2f}"),
        ("Avg Halstead Difficulty", f"{metrics.avg_halstead_difficulty:.2f}"),
        ("Avg Halstead Effort", f"{metrics.avg_halstead_effort:.2f}"),
        ("", ""),
        ("Avg Function Length", f"{metrics.avg_function_length:.2f}"),
        ("Max Function Length", str(metrics.max_function_length)),
        ("Avg Token Count", f"{metrics.avg_token_count:.2f}"),
    ]

    for metric, value in summary_data:
        if metric == "":
            summary_table.add_section()
        else:
            summary_table.add_row(metric, value)

    console.print()
    console.print(summary_table)


def _display_commit_comparison(comparison: CommitRange) -> None:
    """Display commit comparison results."""
    commit_table = Table(title="Commit Information")
    commit_table.add_column("Commit", style="cyan", no_wrap=True)
    commit_table.add_column("Hash", style="green")
    commit_table.add_column("Date", style="yellow")
    commit_table.add_column("Author", style="magenta")

    old_commit = comparison.start_commit
    new_commit = comparison.end_commit

    commit_table.add_row(
        "Old",
        old_commit.commit_hash[:12],
        old_commit.commit_date.strftime("%Y-%m-%d %H:%M:%S"),
        old_commit.author,
    )
    commit_table.add_row(
        "New",
        new_commit.commit_hash[:12],
        new_commit.commit_date.strftime("%Y-%m-%d %H:%M:%S"),
        new_commit.author,
    )

    console.print()
    console.print(commit_table)

    quality_status = (
        "[green]✓ Improved[/green]"
        if comparison.quality_improved
        else "[red]✗ Degraded[/red]"
    )
    console.print()
    console.print(f"Overall Quality: {quality_status}")
    console.print(
        f"Quality Score Change: {comparison.quality_score_change:+.2f}"
    )
    console.print()

    _display_comparison_metrics(
        comparison.start_commit.metrics, comparison.end_commit.metrics
    )

    if comparison.metric_changes:
        changes_table = Table(title="Detailed Metric Changes (%)")
        changes_table.add_column("Metric", style="cyan", no_wrap=True)
        changes_table.add_column("Change", style="magenta")
        changes_table.add_column("Trend", style="yellow")

        lower_is_better = {
            "avg_cyclomatic_complexity",
            "avg_halstead_difficulty",
            "avg_halstead_effort",
        }
        for metric, change in sorted(comparison.metric_changes.items()):
            if metric in lower_is_better:
                trend = "[green]↓[/green]" if change < 0 else "[red]↑[/red]"
            else:
                trend = "[green]↑[/green]" if change > 0 else "[red]↓[/red]"
            formatted_metric = metric.replace("_", " ").title()
            changes_table.add_row(formatted_metric, f"{change:+.1f}%", trend)

        console.print(changes_table)


def _display_comparison_metrics(
    metrics1: RepositoryMetrics,
    metrics2: RepositoryMetrics,
) -> None:
    """Display side-by-side comparison of two repository metric snapshots."""
    comparison_table = Table(title="Repository Comparison")
    comparison_table.add_column("Metric", style="cyan", no_wrap=True)
    comparison_table.add_column("Repository 1", style="green")
    comparison_table.add_column("Repository 2", style="yellow")
    comparison_table.add_column("Difference", style="magenta")

    def fmt(value: float, is_percentage: bool = False) -> str:
        if isinstance(value, float):
            return f"{value:.2%}" if is_percentage else f"{value:.2f}"
        return str(value)

    def diff(val1: float, val2: float) -> str:
        if val1 == 0:
            return "N/A"
        pct = ((val2 - val1) / val1) * 100
        symbol = "↑" if pct > 0 else "↓" if pct < 0 else "→"
        return f"{symbol} {abs(pct):.1f}%"

    rows: list[tuple] = [
        (
            "Total Lines of Code",
            metrics1.total_lines_of_code,
            metrics2.total_lines_of_code,
            False,
        ),
        (
            "Total Logical Lines",
            metrics1.total_logical_lines,
            metrics2.total_logical_lines,
            False,
        ),
        (
            "Total Comments",
            metrics1.total_comments,
            metrics2.total_comments,
            False,
        ),
        (
            "Avg Comment Ratio",
            metrics1.avg_comment_ratio,
            metrics2.avg_comment_ratio,
            True,
        ),
        ("", None, None, False),
        (
            "Avg Cyclomatic Complexity",
            metrics1.avg_cyclomatic_complexity,
            metrics2.avg_cyclomatic_complexity,
            False,
        ),
        (
            "Max Cyclomatic Complexity",
            metrics1.max_cyclomatic_complexity,
            metrics2.max_cyclomatic_complexity,
            False,
        ),
        (
            "Total Functions",
            metrics1.total_functions,
            metrics2.total_functions,
            False,
        ),
        (
            "High Complexity Functions",
            metrics1.high_complexity_functions,
            metrics2.high_complexity_functions,
            False,
        ),
        ("", None, None, False),
        (
            "Avg Maintainability Index",
            metrics1.avg_maintainability_index,
            metrics2.avg_maintainability_index,
            False,
        ),
        (
            "Avg Halstead Volume",
            metrics1.avg_halstead_volume,
            metrics2.avg_halstead_volume,
            False,
        ),
        (
            "Avg Halstead Difficulty",
            metrics1.avg_halstead_difficulty,
            metrics2.avg_halstead_difficulty,
            False,
        ),
        (
            "Avg Halstead Effort",
            metrics1.avg_halstead_effort,
            metrics2.avg_halstead_effort,
            False,
        ),
        ("", None, None, False),
        (
            "Avg Function Length",
            metrics1.avg_function_length,
            metrics2.avg_function_length,
            False,
        ),
        (
            "Max Function Length",
            metrics1.max_function_length,
            metrics2.max_function_length,
            False,
        ),
        (
            "Avg Token Count",
            metrics1.avg_token_count,
            metrics2.avg_token_count,
            False,
        ),
    ]

    for name, v1, v2, is_pct in rows:
        if v1 is None:
            comparison_table.add_row()
        else:
            comparison_table.add_row(
                name, fmt(v1, is_pct), fmt(v2, is_pct), diff(v1, v2)
            )

    console.print()
    console.print(comparison_table)


@app.command()
def discover(
    limit: Annotated[int, typer.Option("-n", "--limit")] = 0,
    snowball_budget: Annotated[int, typer.Option("--snowball-budget")] = 1000,
) -> None:
    """Discover candidate repos (search + snowball) → data/tables/repos."""
    from ai_impact_code_quality_github.discover import run_discovery
    from ai_impact_code_quality_github.study_config import load_study_config

    df = run_discovery(
        load_study_config(),
        limit=limit or None,
        snowball_queue_budget=snowball_budget,
    )
    console.print(f"[green]Discovered {len(df)} candidates[/green]")


@app.command(name="filter")
def filter_cmd(
    workers: Annotated[int, typer.Option("-w", "--workers")] = 5,
) -> None:
    """Apply cheap inclusion filter → enrich data/tables/repos."""
    from ai_impact_code_quality_github.filtering import run_filter
    from ai_impact_code_quality_github.study_config import load_study_config

    df = run_filter(load_study_config(), workers=workers)
    n_incl = int(df.included.sum())
    console.print(f"[green]Included {n_incl} / {len(df)}[/green]")


@app.command(name="run-all")
def run_all_cmd(
    limit: Annotated[int, typer.Option("-n", "--limit", help="0=full")] = 0,
    workers: Annotated[int, typer.Option("-w", "--workers")] = 3,
) -> None:
    """Run the full pipeline: discover → filter → measure → stats → report."""
    from ai_impact_code_quality_github.orchestrate import run_all
    from ai_impact_code_quality_github.study_config import load_study_config

    run_all(load_study_config(), limit=limit or None, workers=workers)


def _all_records() -> list[RepoRecord]:
    """Return valid analysis records: real-signal treated + all controls.

    The treated NDJSON also holds measured candidates that had no in-window
    signal (no snapshots); those are excluded so cohort counts are correct.
    """
    from ai_impact_code_quality_github.orchestrate import (
        CONTROL_NDJSON,
        TREATED_NDJSON,
        _is_treated,
        _is_valid_control,
        load_records,
    )

    treated = [r for r in load_records(TREATED_NDJSON) if _is_treated(r)]
    controls = [r for r in load_records(CONTROL_NDJSON) if _is_valid_control(r)]
    return treated + controls


@app.command(name="stats")
def stats_cmd() -> None:
    """Compute statistics from measured records → data/tables/stats."""
    from ai_impact_code_quality_github.stats import run_stats
    from ai_impact_code_quality_github.storage import write_table
    from ai_impact_code_quality_github.study_config import load_study_config

    df = run_stats(_all_records(), load_study_config())
    write_table(df, "stats")
    console.print(f"[green]Wrote stats: {len(df)} rows[/green]")


@app.command(name="report")
def report_cmd() -> None:
    """Generate LaTeX tables, figures, and RESULTS.md in data/out."""
    from ai_impact_code_quality_github.report import generate_report
    from ai_impact_code_quality_github.storage import read_table
    from ai_impact_code_quality_github.study_config import load_study_config

    generate_report(
        _all_records(),
        read_table("stats"),
        read_table("repos"),
        load_study_config(),
    )
    console.print("[green]Report written to data/out[/green]")


@app.command(name="qa")
def qa_cmd() -> None:
    """Report NaN / parse_error rates from data/tables/snapshots."""
    from ai_impact_code_quality_github.orchestrate import qa_report

    df = qa_report()
    if not df.empty:
        console.print(df.to_string(index=False))
        console.print(f"parse_error %: {df.attrs.get('parse_error_pct')}")


@app.command(name="gate-report")
def gate_report_cmd() -> None:
    """Show per-gate value distributions and keep-all boundary thresholds."""
    from ai_impact_code_quality_github.orchestrate import gate_report

    df = gate_report()
    if df.empty:
        console.print("[yellow]No measured records to report.[/yellow]")
        return
    console.print(df.to_string(index=False))
    console.print(
        "[dim]Set each config min_* to its 'min_keeps_all' value for a fake "
        "gate: the criterion is applied and documented, but excludes no one. "
        "Fork divergence is in data/tables/repos.parquet "
        "(fork_diverging_commits).[/dim]"
    )


@app.command(name="validate-bugfix")
def validate_bugfix_cmd(
    sample_size: Annotated[int, typer.Option("--sample", help="0=cfg")] = 0,
    score: Annotated[bool, typer.Option("--score")] = False,
    adjudicate: Annotated[bool, typer.Option("--adjudicate")] = False,
) -> None:
    """Sample commits to label, --adjudicate disagreements, or --score."""
    from ai_impact_code_quality_github import validation
    from ai_impact_code_quality_github.study_config import load_study_config

    cfg = load_study_config()
    if adjudicate:
        n = validation.write_adjudication()
        console.print(f"[green]Wrote {n} disagreements to adjudicate[/green]")
    elif score:
        console.print(validation.score(base_rate=validation.cohort_base_rate()))
    else:
        n = validation.sample(
            n=sample_size or cfg.validation.bugfix_sample_size, seed=cfg.seed
        )
        console.print(f"[green]Wrote {n} commits to label[/green]")


def run() -> None:
    """Entry point for CLI."""
    app()


if __name__ == "__main__":
    run()
