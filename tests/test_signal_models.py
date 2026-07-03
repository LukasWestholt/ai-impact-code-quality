"""Tests for signal module data: enums, marker maps, and signal subclasses."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from ai_impact_code_quality_github.signal import (
    AI_TOOL_MARKER_MAP,
    ALL_TOOLS,
    S1_SEARCH_MARKERS,
    AdoptionSignal,
    AITool,
    Claude,
    Copilot,
    Cursor,
    S1Signal,
    S2Signal,
    S3Signal,
)

# ---------------------------------------------------------------------------
# AI tool classes
# ---------------------------------------------------------------------------


def test_all_tools_are_aitool_subclasses():
    assert all(isinstance(t, AITool) for t in ALL_TOOLS)


def test_tool_classes_have_expected_names():
    names = {type(t).__name__ for t in ALL_TOOLS}
    assert names >= {"Claude", "Copilot", "Cursor", "Aider", "Devin"}


# ---------------------------------------------------------------------------
# AI_TOOL_MARKER_MAP structure
# ---------------------------------------------------------------------------


def test_marker_map_keys_are_strings():
    assert all(isinstance(k, str) for k in AI_TOOL_MARKER_MAP)


def test_marker_map_values_are_aitool_classes():
    assert all(issubclass(v, AITool) for v in AI_TOOL_MARKER_MAP.values())


def test_cursorrules_maps_to_cursor():
    assert AI_TOOL_MARKER_MAP[".cursorrules"] is Cursor


def test_directory_markers_have_trailing_slash():
    dir_markers = [k for k in AI_TOOL_MARKER_MAP if k.endswith("/")]
    assert len(dir_markers) >= 3
    assert ".agents/skills/" in dir_markers
    assert ".github/skills/" in dir_markers
    assert ".claude/skills/" in dir_markers


def test_file_markers_have_no_trailing_slash():
    file_markers = [k for k in AI_TOOL_MARKER_MAP if not k.endswith("/")]
    assert len(file_markers) > 0


def test_claude_md_maps_to_claude():
    assert AI_TOOL_MARKER_MAP["CLAUDE.md"] is Claude


def test_copilot_instructions_maps_to_copilot():
    assert AI_TOOL_MARKER_MAP[".github/copilot-instructions.md"] is Copilot


# ---------------------------------------------------------------------------
# S1_MARKERS and S1_SEARCH_MARKERS
# ---------------------------------------------------------------------------


def test_s1_search_markers_excludes_generic_config():
    assert "config.json" not in S1_SEARCH_MARKERS


def test_s1_search_markers_are_basenames_only():
    for marker in S1_SEARCH_MARKERS:
        assert "/" not in marker, f"search marker has path separator: {marker}"


def test_s1_search_markers_derived_from_tool_file_markers():
    expected = {
        Path(m).name
        for t in ALL_TOOLS
        for m in t.file_markers
        if not m.endswith("/") and Path(m).name not in AITool._GENERIC_BASENAMES  # noqa: SLF001
    }
    assert set(S1_SEARCH_MARKERS) == expected


def test_s1_search_markers_no_duplicates():
    assert len(S1_SEARCH_MARKERS) == len(set(S1_SEARCH_MARKERS))


# ---------------------------------------------------------------------------
# AdoptionSignal subclasses
# ---------------------------------------------------------------------------


def test_adoption_signal_is_base_class_of_subclasses():
    assert issubclass(S1Signal, AdoptionSignal)
    assert issubclass(S2Signal, AdoptionSignal)
    assert issubclass(S3Signal, AdoptionSignal)


def test_s1_signal_is_s1():
    s = S1Signal(date=datetime.now(tz=UTC), description="file added: CLAUDE.md")
    assert isinstance(s, S1Signal)
    assert type(s).__name__.removesuffix("Signal") == "S1"


def test_s2_signal_is_s2():
    s = S2Signal(
        date=datetime.now(tz=UTC), description="Co-authored-by: Claude"
    )
    assert isinstance(s, S2Signal)


def test_s3_signal_is_s3():
    s = S3Signal(date=datetime.now(tz=UTC), description="keyword: copilot")
    assert isinstance(s, S3Signal)


def test_signal_commit_hash_defaults_to_none():
    s = S1Signal(date=datetime.now(tz=UTC), description="x")
    assert s.commit_hash is None


def test_signal_commit_hash_can_be_set():
    s = S1Signal(date=datetime.now(tz=UTC), description="x", commit_hash="abc")
    assert s.commit_hash == "abc"


def test_signal_subclasses_are_comparable():
    now = datetime.now(tz=UTC)
    s1 = S1Signal(date=now, description="early")
    s2 = S2Signal(date=now + timedelta(days=10), description="late")
    earliest = min([s1, s2], key=lambda s: s.date)
    assert earliest is s1


def test_s1_signal_is_instance_of_adoption_signal():
    s = S1Signal(date=datetime.now(tz=UTC), description="x")
    assert isinstance(s, AdoptionSignal)
