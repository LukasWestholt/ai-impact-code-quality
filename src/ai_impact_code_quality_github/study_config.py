"""Study configuration loaded from ``config.yaml``.

All tunables for the mining study (observation window, inclusion thresholds,
discovery targets, signal lists, bug-fix tokens, stats params, tool settings)
live in one declarative file so the run is reproducible and self-documenting.
Secrets and infrastructure (GitHub token, Redis) stay in :mod:`config`.
"""

from __future__ import annotations

import shutil
from datetime import date
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "config.yaml"


class ObservationWindow(BaseModel):
    """Pre/post observation window bounds."""

    start: date
    end: date


class SnapshotCfg(BaseModel):
    """Snapshot half-window offset."""

    offset_days: int = 180


class InclusionCfg(BaseModel):
    """Repository inclusion thresholds (starting point; may be relaxed)."""

    created_before: date
    min_stars: int
    min_loc: int
    min_contributors: int
    min_commits_per_month: int
    languages: list[str]
    fork_min_diverging_commits: int
    # Doc/config-only repo exclusion (non-binding defaults keep all).
    doc_min_primary_share: float = 0.0  # paper: 0.25
    doc_max_non_code_ratio: float = 1.0  # paper: 0.60
    # Exclude repos whose dominant language flips T-6 -> T+6 (tooling switch).
    exclude_language_switch: bool = False  # paper: true


class SnowballCfg(BaseModel):
    """Snowball expansion settings."""

    max_depth: int = 2
    expand_by: list[str] = []


class DiscoveryCfg(BaseModel):
    """Discovery targets and snowball settings."""

    target_treated: int
    target_control: int
    snowball_min_share: float
    snowball: SnowballCfg = SnowballCfg()


class SignalsCfg(BaseModel):
    """Signal lists (documentation) and S3/sensitivity toggles."""

    s1_example_files: list[str] = []
    s2_trailers: list[str] = []
    s3_keywords: list[str] = []
    include_s3: bool = False
    shifted_treatment_days: list[int] = []


class BugfixCfg(BaseModel):
    """Two-tier bug-fix classifier tokens."""

    strong_tokens: list[str]
    contextual_tokens: list[str]


class StatsCfg(BaseModel):
    """Statistical-analysis parameters."""

    alpha: float = 0.05
    bootstrap_resamples: int = 10000
    fdr_method: str = "fdr_bh"
    primary_contrast: list[str]
    secondary_contrast: list[str]


class ToolsCfg(BaseModel):
    """Container runtime and pinned tool-image settings."""

    container_runtime: str = "auto"
    image_tag: str = "mining-tools:1"
    tool_timeout_seconds: int = 600
    # Repos larger than this (GitHub size_kb) are excluded at the measurement
    # stage (clone/measure cost). Single source of truth for the size cap.
    max_repo_size_kb: int = 300_000
    # Blobless detection (cheap) runs up to this larger cap, so big repos are
    # still classified treated/control even when too big to measure.
    detect_max_repo_size_kb: int = 10_000_000


class ValidationCfg(BaseModel):
    """Manual bug-fix validation settings."""

    bugfix_sample_size: int = 200


class StudyConfig(BaseModel):
    """Top-level study configuration mirroring ``config.yaml``."""

    observation_window: ObservationWindow
    snapshot: SnapshotCfg
    inclusion: InclusionCfg
    discovery: DiscoveryCfg
    signals: SignalsCfg
    bugfix: BugfixCfg
    stats: StatsCfg
    tools: ToolsCfg
    validation: ValidationCfg
    seed: int = 42


@lru_cache
def load_study_config(path: Path = DEFAULT_CONFIG_PATH) -> StudyConfig:
    """Load and validate the study configuration from ``config.yaml``."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return StudyConfig.model_validate(data)


def resolve_container_runtime(preference: str = "auto") -> str:
    """Return an available container runtime binary name (docker/podman).

    ``auto`` prefers docker, then podman. An explicit preference is honoured if
    present, else a RuntimeError is raised so the caller fails fast.
    """
    if preference in ("podman", "docker"):
        if shutil.which(preference):
            return preference
        msg = f"Requested container runtime {preference!r} not found on PATH"
        raise RuntimeError(msg)
    for runtime in ("docker", "podman"):
        if shutil.which(runtime):
            return runtime
    msg = "No container runtime found (need docker or podman on PATH)"
    raise RuntimeError(msg)
