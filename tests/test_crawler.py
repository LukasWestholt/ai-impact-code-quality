"""Tests for AgentRepoCrawler and _github_repo_from_pypi."""

import json
from unittest.mock import MagicMock, patch

import pytest

from ai_impact_code_quality_github.crawler import (
    AgentRepoCrawler,
    _github_repo_from_pypi,
)
from ai_impact_code_quality_github.signal import (
    AI_TOOL_MARKER_MAP,
    Claude,
    Cursor,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_api():
    """Minimal mock GitHubAPIClient."""
    api = MagicMock()
    api.has_file.return_value = False
    api.has_directory.return_value = False
    return api


@pytest.fixture
def crawler(mock_api):
    """AgentRepoCrawler with a mocked API client."""
    return AgentRepoCrawler(api_client=mock_api, max_workers=1)


# ---------------------------------------------------------------------------
# _github_repo_from_pypi
# ---------------------------------------------------------------------------


def _pypi_response(home_page=None, project_urls=None):
    """Build a minimal PyPI JSON payload."""
    info: dict = {}
    if home_page is not None:
        info["home_page"] = home_page
    if project_urls is not None:
        info["project_urls"] = project_urls
    return json.dumps({"info": info}).encode()


def _mock_urlopen(body: bytes):
    """Return a context-manager mock that yields a readable response."""
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


def test_pypi_finds_github_url_in_home_page():
    payload = _pypi_response(home_page="https://github.com/owner/myrepo")
    with patch(
        "ai_impact_code_quality_github.crawler.urllib.request.urlopen",
        return_value=_mock_urlopen(payload),
    ):
        assert _github_repo_from_pypi("mypkg") == "owner/myrepo"


def test_pypi_finds_github_url_in_project_urls():
    payload = _pypi_response(
        project_urls={"Source": "https://github.com/owner/pkg.git"}
    )
    with patch(
        "ai_impact_code_quality_github.crawler.urllib.request.urlopen",
        return_value=_mock_urlopen(payload),
    ):
        result = _github_repo_from_pypi("mypkg")
    assert result == "owner/pkg"  # .git suffix stripped


def test_pypi_strips_git_suffix():
    payload = _pypi_response(home_page="https://github.com/foo/bar.git")
    with patch(
        "ai_impact_code_quality_github.crawler.urllib.request.urlopen",
        return_value=_mock_urlopen(payload),
    ):
        assert _github_repo_from_pypi("pkg") == "foo/bar"


def test_pypi_returns_none_when_no_github_url():
    payload = _pypi_response(home_page="https://example.com/project")
    with patch(
        "ai_impact_code_quality_github.crawler.urllib.request.urlopen",
        return_value=_mock_urlopen(payload),
    ):
        assert _github_repo_from_pypi("pkg") is None


def test_pypi_returns_none_on_http_error():
    with patch(
        "ai_impact_code_quality_github.crawler.urllib.request.urlopen",
        side_effect=OSError("network error"),
    ):
        assert _github_repo_from_pypi("pkg") is None


def test_pypi_returns_none_on_invalid_json():
    resp = _mock_urlopen(b"not-json")
    with patch(
        "ai_impact_code_quality_github.crawler.urllib.request.urlopen",
        return_value=resp,
    ):
        assert _github_repo_from_pypi("pkg") is None


# ---------------------------------------------------------------------------
# AgentRepoCrawler._is_ai: file vs directory routing
# ---------------------------------------------------------------------------


def _file_markers():
    return [k for k in AI_TOOL_MARKER_MAP if not k.endswith("/")]


def _dir_markers():
    return [k for k in AI_TOOL_MARKER_MAP if k.endswith("/")]


def test_is_ai_uses_has_file_for_file_markers(crawler, mock_api):
    file_marker = _file_markers()[0]
    mock_api.has_file.side_effect = lambda _repo, path: path == file_marker
    mock_api.has_directory.return_value = False

    result = crawler._is_ai("owner/repo")  # noqa: SLF001

    assert result is not None
    mock_api.has_file.assert_called()


def test_is_ai_uses_has_directory_for_dir_markers(crawler, mock_api):
    dir_marker = _dir_markers()[0]
    mock_api.has_file.return_value = False
    mock_api.has_directory.side_effect = lambda _repo, path: path == dir_marker

    result = crawler._is_ai("owner/repo")  # noqa: SLF001

    assert result is not None
    mock_api.has_directory.assert_called()


def test_is_ai_returns_unknown_when_no_markers_present(crawler, mock_api):
    mock_api.has_file.return_value = False
    mock_api.has_directory.return_value = False

    assert crawler._is_ai("owner/repo") is None  # noqa: SLF001


def test_is_ai_never_passes_file_marker_to_has_directory(crawler, mock_api):
    mock_api.has_file.return_value = False
    mock_api.has_directory.return_value = False

    crawler._is_ai("owner/repo")  # noqa: SLF001

    for call in mock_api.has_directory.call_args_list:
        path = call.args[1] if call.args else call.kwargs.get("dir_path", "")
        assert path.endswith("/"), (
            f"non-dir marker passed to has_directory: {path}"
        )


def test_is_ai_never_passes_dir_marker_to_has_file(crawler, mock_api):
    mock_api.has_file.return_value = False
    mock_api.has_directory.return_value = False

    crawler._is_ai("owner/repo")  # noqa: SLF001

    for call in mock_api.has_file.call_args_list:
        path = call.args[1] if call.args else call.kwargs.get("file_path", "")
        assert not path.endswith("/"), f"dir marker passed to has_file: {path}"


def test_is_ai_returns_correct_tool_type_for_cursorrules(crawler, mock_api):
    mock_api.has_file.side_effect = lambda _repo, path: path == ".cursorrules"
    assert crawler._is_ai("owner/repo") is Cursor  # noqa: SLF001


def test_is_ai_returns_correct_tool_type_for_claude_md(crawler, mock_api):
    mock_api.has_file.side_effect = lambda _repo, path: path == "CLAUDE.md"
    assert crawler._is_ai("owner/repo") is Claude  # noqa: SLF001


# ---------------------------------------------------------------------------
# AgentRepoCrawler.control_candidates
# ---------------------------------------------------------------------------


def test_control_candidates_populated_when_is_ai_unknown(crawler, mock_api):
    mock_api.has_file.return_value = False
    mock_api.has_directory.return_value = False

    crawler._forward_snowball = MagicMock(return_value=set())  # noqa: SLF001
    crawler._backward_snowball = MagicMock(return_value=set())  # noqa: SLF001

    crawler._process_single_repo("owner/notanai")  # noqa: SLF001

    assert "owner/notanai" in crawler.control_candidates


def test_control_candidates_not_populated_when_ai_detected(crawler, mock_api):
    mock_api.has_file.side_effect = lambda _repo, path: path == "CLAUDE.md"
    mock_api.has_directory.return_value = False

    crawler._forward_snowball = MagicMock(return_value=set())  # noqa: SLF001
    crawler._backward_snowball = MagicMock(return_value=set())  # noqa: SLF001
    crawler._analyze_agent_evolution = MagicMock(return_value=None)  # noqa: SLF001

    crawler._process_single_repo("owner/aiproject")  # noqa: SLF001

    assert "owner/aiproject" not in crawler.control_candidates


def test_agent_repos_populated_when_ai_detected(crawler, mock_api):
    mock_api.has_file.side_effect = lambda _repo, path: path == "CLAUDE.md"
    mock_api.has_directory.return_value = False

    crawler._forward_snowball = MagicMock(return_value=set())  # noqa: SLF001
    crawler._backward_snowball = MagicMock(return_value=set())  # noqa: SLF001
    crawler._analyze_agent_evolution = MagicMock(  # noqa: SLF001
        return_value={"signal_tier": "S1"}
    )

    crawler._process_single_repo("owner/aiproject")  # noqa: SLF001

    assert any(r["repo"] == "owner/aiproject" for r in crawler.agent_repos)


# ---------------------------------------------------------------------------
# AgentRepoCrawler._resolve_pypi_repo: in-memory cache
# ---------------------------------------------------------------------------


def test_resolve_pypi_repo_calls_pypi_once_and_caches(crawler):
    with patch(
        "ai_impact_code_quality_github.crawler._github_repo_from_pypi",
        return_value="owner/pkg",
    ) as mock_pypi:
        r1 = crawler._resolve_pypi_repo("somepkg")  # noqa: SLF001
        r2 = crawler._resolve_pypi_repo("somepkg")  # noqa: SLF001

    assert r1 == r2 == "owner/pkg"
    mock_pypi.assert_called_once_with("somepkg")


def test_resolve_pypi_repo_caches_none_result(crawler):
    with patch(
        "ai_impact_code_quality_github.crawler._github_repo_from_pypi",
        return_value=None,
    ) as mock_pypi:
        crawler._resolve_pypi_repo("nopkg")  # noqa: SLF001
        result = crawler._resolve_pypi_repo("nopkg")  # noqa: SLF001

    assert result is None
    mock_pypi.assert_called_once_with("nopkg")
