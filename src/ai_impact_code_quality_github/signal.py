"""AI adoption signal detection from cloned git repositories.

Signal hierarchy:
  S1: explicit AI tool config file added to repo (strongest)
  S2: Co-authored-by trailer in commit message
  S3: keyword mention in commit message (weakest, use as fallback only)

Treatment date = earliest S1 or S2 signal.  S3 only when no S1/S2 found
and the caller explicitly requests it (sensitivity analysis path).
"""

import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from typing import ClassVar

import git

logger = logging.getLogger(__name__)

_MIN_LOG_PARTS = 2


class AITool:
    """Base class: detection configuration for one AI coding tool.

    file_markers: repo-relative paths for has_file / has_directory checks.
                  Trailing "/" denotes a directory marker.
    s2_patterns:  Co-authored-by regexes for S2 signal detection.
    """

    file_markers: ClassVar[list[str]] = []
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []

    _GENERIC_BASENAMES: ClassVar[frozenset[str]] = frozenset(
        {"config.json", "wiki.json"}
    )

    def s1_search_basenames(self) -> list[str]:
        """Basenames suitable for GitHub filename: code-search.

        Directory markers (trailing /) and generic filenames that produce
        massive false positives are excluded.
        Directory markers are covered by s1_search_dir_paths() instead.
        """
        return [
            Path(m).name
            for m in self.file_markers
            if not m.endswith("/")
            and Path(m).name not in self._GENERIC_BASENAMES
        ]

    def s1_search_dir_paths(self) -> list[str]:
        """Directory paths suitable for GitHub path: code-search.

        Returns stripped paths (no trailing /) for directory markers so the
        caller can issue "path:<dir>" queries, which find any file committed
        inside that directory.  This covers directory-only tools (e.g.
        Windsurf) that have no file basenames to search by.
        """
        return [m.rstrip("/") for m in self.file_markers if m.endswith("/")]


class Claude(AITool):
    """Anthropic Claude coding assistant."""

    file_markers: ClassVar[list[str]] = [
        "CLAUDE.md",
        "SKILL.md",
        "mcp-config.json",
        ".claude/skills/",
    ]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"Co-authored-by:.*\bClaude\b", re.IGNORECASE),
    ]


class Copilot(AITool):
    """GitHub Copilot coding assistant."""

    file_markers: ClassVar[list[str]] = [
        ".agents/skills/",
        ".github/skills/",
        ".github/copilot-instructions.md",
    ]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"Co-authored-by:.*GitHub Copilot", re.IGNORECASE),
        re.compile(r"Co-authored-by:.*\bCopilot\b", re.IGNORECASE),
    ]


class Cursor(AITool):
    """Cursor AI coding assistant."""

    file_markers: ClassVar[list[str]] = [
        ".cursorrules",
        ".cursorignore",
        ".cursor/rules/",
    ]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []


class Aider(AITool):
    """Aider AI pair programming tool."""

    file_markers: ClassVar[list[str]] = [
        ".aider.conf.yml",
        ".aider.chat.history.md",
    ]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"Co-authored-by:.*\bAider\b", re.IGNORECASE),
    ]


class Devin(AITool):
    """Devin autonomous AI software engineer."""

    file_markers: ClassVar[list[str]] = [
        ".devin/",  # directory (not a bare file)
        ".devin/config.json",
        ".devin/wiki.json",  # DeepWiki steering config
    ]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"Co-authored-by:.*\bDevin\b", re.IGNORECASE),
    ]


class Codeium(AITool):
    """Codeium AI coding assistant.

    Note: ~/.codeium is a home-directory artifact and never committed to a
    repo.  The only reliable in-repo signal is .codeiumignore at the root.
    """

    file_markers: ClassVar[list[str]] = [
        ".codeiumignore",
    ]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []


class Windsurf(AITool):
    """Windsurf AI IDE (Codeium rebranded 2024; acquired by Cognition 2025)."""

    file_markers: ClassVar[list[str]] = [
        ".windsurf/",
        ".windsurf/rules/",
    ]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"Co-authored-by:.*\bWindsurf\b", re.IGNORECASE),
    ]


class Tabnine(AITool):
    """Tabnine AI code completion tool."""

    file_markers: ClassVar[list[str]] = [
        ".tabnine",
        ".tabnine-config",
    ]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []


class UnknownAITool(AITool):
    """Tool-agnostic AI signal: AGENTS.md, the cross-tool standard.

    AGENTS.md is auto-detected by Cursor, Copilot, Codex, Gemini CLI, Roo Code,
    Cline, etc. (Linux Foundation / Agentic AI Foundation; ~60k+ public repos),
    so it marks AI adoption without identifying *which* tool.
    """

    file_markers: ClassVar[list[str]] = ["AGENTS.md"]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []


class Gemini(AITool):
    """Google Gemini CLI / Gemini Code Assist."""

    file_markers: ClassVar[list[str]] = ["GEMINI.md", ".gemini/"]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"Co-authored-by:.*\bGemini\b", re.IGNORECASE),
    ]


class Cline(AITool):
    """Cline (autonomous VS Code coding agent)."""

    file_markers: ClassVar[list[str]] = [".clinerules", ".clinerules/"]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []


class RooCode(AITool):
    """Roo Code (Roo Cline fork)."""

    file_markers: ClassVar[list[str]] = [".roomodes", ".roo/", ".roo/rules/"]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []


class KiloCode(AITool):
    """Kilo Code."""

    file_markers: ClassVar[list[str]] = [".kilocode/", ".kilocode/rules/"]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []


class Continue(AITool):
    """Continue (continue.dev)."""

    file_markers: ClassVar[list[str]] = [".continue/"]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []


class Goose(AITool):
    """Goose (Block's open-source CLI agent)."""

    file_markers: ClassVar[list[str]] = [".goosehints"]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []


class AmazonQ(AITool):
    """Amazon Q Developer."""

    file_markers: ClassVar[list[str]] = [".amazonq/"]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = []


class OpenHands(AITool):
    """OpenHands (formerly OpenDevin) autonomous agent."""

    file_markers: ClassVar[list[str]] = [".openhands/"]
    s2_patterns: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"Co-authored-by:.*\bopenhands\b", re.IGNORECASE),
    ]


ALL_TOOLS: list[AITool] = [
    Claude(),
    Copilot(),
    Cursor(),
    Aider(),
    Devin(),
    Codeium(),
    Windsurf(),
    Tabnine(),
    UnknownAITool(),
    Gemini(),
    Cline(),
    RooCode(),
    KiloCode(),
    Continue(),
    Goose(),
    AmazonQ(),
    OpenHands(),
]

# Derived from ALL_TOOLS: add a new tool there, not here.

AI_TOOL_MARKER_MAP: dict[str, type[AITool]] = {
    marker: type(tool) for tool in ALL_TOOLS for marker in tool.file_markers
}

# Basenames for GitHub code-search (filename: qualifier).
S1_SEARCH_MARKERS: list[str] = list(
    dict.fromkeys(
        chain.from_iterable(map(AITool.s1_search_basenames, ALL_TOOLS))
    )
)

# Directory paths for GitHub code-search (path: qualifier).
S1_SEARCH_DIR_PATHS: list[str] = list(
    dict.fromkeys(
        chain.from_iterable(map(AITool.s1_search_dir_paths, ALL_TOOLS))
    )
)


@dataclass
class AdoptionSignal:
    """A detected AI adoption signal with its date and reliability tier."""

    date: datetime
    description: str
    commit_hash: str | None = None
    tool: str | None = None


@dataclass
class S1Signal(AdoptionSignal):
    """Strongest signal: explicit AI tool config file added to repo."""


@dataclass
class S2Signal(AdoptionSignal):
    """Medium signal: Co-authored-by AI tool trailer in commit message."""


@dataclass
class S3Signal(AdoptionSignal):
    """Weak signal: keyword mention in commit message."""


def detect_s1_signal(repo: git.Repo) -> S1Signal | None:
    """Return the earliest commit that added any S1 marker file."""
    earliest: S1Signal | None = None
    for tool in ALL_TOOLS:
        tool_name = type(tool).__name__
        for marker in tool.file_markers:
            try:
                # %at = author timestamp (reflects when the work happened).
                raw = repo.git.log(
                    "--diff-filter=A",
                    "--format=%H %at",
                    "--",
                    marker,
                ).strip()
                if not raw:
                    continue
                oldest_line = raw.splitlines()[-1]
                parts = oldest_line.split()
                if len(parts) < _MIN_LOG_PARTS:
                    continue
                commit_hash, timestamp = parts[0], int(parts[1])
                date = datetime.fromtimestamp(timestamp, tz=UTC)
                if earliest is None or date < earliest.date:
                    earliest = S1Signal(
                        date=date,
                        description=f"file added: {marker}",
                        commit_hash=commit_hash,
                        tool=tool_name,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug("S1 check failed for %s: %s", marker, exc)
    return earliest


def _scan_commit_patterns(
    repo: git.Repo,
    patterns: list[tuple[re.Pattern[str], AITool]],
) -> S2Signal | None:
    """Return the earliest S2 commit matching any (pattern, tool) pair.

    The signal description is derived from the matched tool's class name.
    """
    earliest: S2Signal | None = None
    try:
        for commit in repo.iter_commits():
            message = str(commit.message)
            for pattern, tool in patterns:
                if pattern.search(message):
                    date = datetime.fromtimestamp(commit.authored_date, tz=UTC)
                    if earliest is None or date < earliest.date:
                        earliest = S2Signal(
                            date=date,
                            description=(
                                "Co-authored-by: " + type(tool).__name__
                            ),
                            commit_hash=commit.hexsha,
                            tool=type(tool).__name__,
                        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("S2Signal scan failed: %s", exc)
    return earliest


def detect_s2_signal(repo: git.Repo) -> S2Signal | None:
    """Return the earliest commit containing an AI co-author trailer."""
    return _scan_commit_patterns(
        repo,
        [(p, t) for t in ALL_TOOLS for p in t.s2_patterns],
    )


_S3_PATTERNS = [
    (re.compile(r"\bcopilot\b", re.IGNORECASE), "Copilot mention"),
    (re.compile(r"\bai[- ]generated\b", re.IGNORECASE), "AI-generated mention"),
    (
        re.compile(
            r"\bgenerated (by|with) (ai|claude|copilot|cursor)\b",
            re.IGNORECASE,
        ),
        "AI generation mention",
    ),
]


def detect_s3_signal(repo: git.Repo) -> S3Signal | None:
    """Return earliest commit with an S3 keyword match (low reliability)."""
    earliest: S3Signal | None = None
    try:
        for commit in repo.iter_commits():
            message = str(commit.message)
            for pattern, name in _S3_PATTERNS:
                if pattern.search(message):
                    date = datetime.fromtimestamp(commit.authored_date, tz=UTC)
                    if earliest is None or date < earliest.date:
                        earliest = S3Signal(
                            date=date,
                            description=f"keyword: {name}",
                            commit_hash=commit.hexsha,
                        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("S3Signal scan failed: %s", exc)
    return earliest


def detect_earliest_signal(
    repo: git.Repo,
    include_s3: bool = False,
) -> AdoptionSignal | None:
    """Return the earliest S1 or S2 signal.

    S3 is checked only when no stronger signal is found and include_s3=True.
    """
    s1 = detect_s1_signal(repo)
    s2 = detect_s2_signal(repo)

    candidates: list[AdoptionSignal] = [s for s in (s1, s2) if s is not None]
    if not candidates and include_s3:
        s3 = detect_s3_signal(repo)
        if s3:
            candidates.append(s3)

    if not candidates:
        return None
    return min(candidates, key=lambda s: s.date)
