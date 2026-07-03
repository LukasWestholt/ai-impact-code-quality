"""Tests for GitHubAPIClient: caching helpers, has_file, has_directory."""

import base64
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from githubkit.exception import RequestFailed

from ai_impact_code_quality_github.api.search import GitHubAPIClient


def _make_request_failed(status_code: int) -> RequestFailed:
    """Build a RequestFailed with a given status code, bypassing __init__."""
    exc = RequestFailed.__new__(RequestFailed)
    exc.response = MagicMock()
    exc.response.status_code = status_code
    return exc


@pytest.fixture
def client():
    """Bare GitHubAPIClient with github and cache mocked."""
    c = GitHubAPIClient.__new__(GitHubAPIClient)
    c.github = MagicMock()
    c.cache = None
    # Permanent store mocked as a miss so calls fall through to the Redis layer.
    c.store = MagicMock()
    c.store.get.return_value = None
    c.settings = MagicMock()
    return c


# ---------------------------------------------------------------------------
# _cache_get / _cache_set helpers
# ---------------------------------------------------------------------------


def test_cache_get_returns_none_when_cache_disabled(client):
    assert client._cache_get("any-key") is None  # noqa: SLF001


def test_cache_get_delegates_to_cache(client):
    client.cache = MagicMock()
    client.cache.get.return_value = "hit"
    assert client._cache_get("k") == "hit"  # noqa: SLF001
    client.cache.get.assert_called_once_with("k")


def test_cache_set_no_op_when_cache_disabled(client):
    client._cache_set("k", "v", timedelta(days=1))  # noqa: SLF001  # must not raise


def test_cache_set_stores_with_ttl(client):
    client.cache = MagicMock()
    client._cache_set("k", "v", timedelta(seconds=60))  # noqa: SLF001
    client.cache.set.assert_called_once_with("k", "v", ex=timedelta(seconds=60))


def test_cache_set_silently_swallows_errors(client):
    client.cache = MagicMock()
    client.cache.set.side_effect = RuntimeError("redis down")
    client._cache_set("k", "v", timedelta(days=1))  # noqa: SLF001  # must not raise


# ---------------------------------------------------------------------------
# has_file
# ---------------------------------------------------------------------------


def test_has_file_negative_cache_hit_returns_false_without_api_call(client):
    client.cache = MagicMock()
    client.cache.get.side_effect = lambda key: (
        "404" if key.startswith("negative_cache") else None
    )
    assert client.has_file("owner/repo", "CLAUDE.md") is False
    client.github.rest.repos.get_content.assert_not_called()


def test_has_file_positive_cache_hit_returns_true_without_api_call(client):
    client.cache = MagicMock()
    client.cache.get.side_effect = lambda key: (
        "1" if key.startswith("positive_cache") else None
    )
    assert client.has_file("owner/repo", "CLAUDE.md") is True
    client.github.rest.repos.get_content.assert_not_called()


def test_has_file_returns_true_and_writes_positive_cache(client):
    client.cache = MagicMock()
    client.cache.get.return_value = None
    client.github.rest.repos.get_content.return_value = MagicMock()

    assert client.has_file("owner/repo", "CLAUDE.md") is True

    written_keys = [c.args[0] for c in client.cache.set.call_args_list]
    assert any(k.startswith("positive_cache") for k in written_keys)


def test_has_file_returns_false_and_writes_negative_cache_on_404(client):
    client.cache = MagicMock()
    client.cache.get.return_value = None
    client.github.rest.repos.get_content.side_effect = _make_request_failed(404)

    assert client.has_file("owner/repo", "missing.md") is False

    written_keys = [c.args[0] for c in client.cache.set.call_args_list]
    assert any(k.startswith("negative_cache") for k in written_keys)


def test_has_file_reraises_non_404_request_failed(client):
    client.cache = MagicMock()
    client.cache.get.return_value = None
    client.github.rest.repos.get_content.side_effect = _make_request_failed(403)

    with pytest.raises(RequestFailed):
        client.has_file("owner/repo", "secret.md")


# ---------------------------------------------------------------------------
# has_directory
# ---------------------------------------------------------------------------


def test_has_directory_returns_true_for_list_response(client):
    client.github.rest.repos.get_content.return_value = MagicMock(
        parsed_data=[MagicMock(), MagicMock()]
    )
    assert client.has_directory("owner/repo", ".agents/skills/") is True


def test_has_directory_returns_false_for_file_response(client):
    client.github.rest.repos.get_content.return_value = MagicMock(
        parsed_data=MagicMock()  # single object, not a list
    )
    assert client.has_directory("owner/repo", "some/file") is False


def test_has_directory_returns_false_on_404(client):
    client.github.rest.repos.get_content.side_effect = _make_request_failed(404)
    assert client.has_directory("owner/repo", ".nonexistent/") is False


def test_has_directory_strips_trailing_slash(client):
    client.github.rest.repos.get_content.return_value = MagicMock(
        parsed_data=[]
    )
    client.has_directory("owner/repo", ".agents/skills/")

    call_kwargs = client.github.rest.repos.get_content.call_args.kwargs
    assert call_kwargs["path"] == ".agents/skills"


def test_has_directory_negative_cache_hit_skips_api(client):
    client.cache = MagicMock()
    client.cache.get.side_effect = lambda key: (
        "404" if key.startswith("negative_cache") else None
    )
    assert client.has_directory("owner/repo", ".claude/skills/") is False
    client.github.rest.repos.get_content.assert_not_called()


def test_has_directory_positive_cache_hit_skips_api(client):
    client.cache = MagicMock()
    client.cache.get.side_effect = lambda key: (
        "1" if key.startswith("dir_cache") else None
    )
    assert client.has_directory("owner/repo", ".claude/skills/") is True
    client.github.rest.repos.get_content.assert_not_called()


def test_has_directory_writes_dir_cache_on_success(client):
    client.cache = MagicMock()
    client.cache.get.return_value = None
    client.github.rest.repos.get_content.return_value = MagicMock(
        parsed_data=[MagicMock()]
    )

    client.has_directory("owner/repo", ".agents/skills/")

    written_keys = [c.args[0] for c in client.cache.set.call_args_list]
    assert any(k.startswith("dir_cache") for k in written_keys)


def test_has_directory_does_not_cache_file_response(client):
    client.cache = MagicMock()
    client.cache.get.return_value = None
    client.github.rest.repos.get_content.return_value = MagicMock(
        parsed_data=MagicMock()  # not a list
    )

    client.has_directory("owner/repo", "some/path/")

    client.cache.set.assert_not_called()


def test_has_directory_reraises_non_404_request_failed(client):
    client.github.rest.repos.get_content.side_effect = _make_request_failed(500)
    with pytest.raises(RequestFailed):
        client.has_directory("owner/repo", ".agents/skills/")


# ---------------------------------------------------------------------------
# fetch_file
# ---------------------------------------------------------------------------


def test_fetch_file_returns_cache_hit_without_api_call(client):
    client.cache = MagicMock()
    client.cache.get.return_value = "cached content"

    result = client.fetch_file("owner/repo", "README.md")

    assert result == "cached content"
    client.github.rest.repos.get_content.assert_not_called()


def test_fetch_file_decodes_base64_and_caches(client):
    raw = base64.b64encode(b"file content\n").decode()
    client.cache = MagicMock()
    client.cache.get.return_value = None
    client.github.rest.repos.get_content.return_value = MagicMock(
        parsed_data=MagicMock(content=raw)
    )

    result = client.fetch_file("owner/repo", "pyproject.toml")

    assert result == "file content\n"
    client.cache.set.assert_called_once()


# ---------------------------------------------------------------------------
# get_repo_metadata
# ---------------------------------------------------------------------------


def test_get_repo_metadata_returns_cache_hit(client):
    cached = {"full_name": "owner/repo", "stars": 42}
    client.cache = MagicMock()
    client.cache.get.return_value = json.dumps(cached)

    result = client.get_repo_metadata("owner/repo")

    assert result == cached
    client.github.rest.repos.get.assert_not_called()


def test_get_repo_metadata_returns_none_on_request_failed(client):
    client.cache = MagicMock()
    client.cache.get.return_value = None
    client.github.rest.repos.get.side_effect = _make_request_failed(404)

    assert client.get_repo_metadata("owner/repo") is None


def test_get_repo_metadata_returns_expected_keys(client):
    client.cache = MagicMock()
    client.cache.get.return_value = None
    mock_repo = MagicMock()
    mock_repo.full_name = "owner/repo"
    mock_repo.stargazers_count = 100
    mock_repo.language = "Python"
    mock_repo.created_at = datetime(2020, 1, 1, tzinfo=UTC)
    mock_repo.archived = False
    mock_repo.fork = False
    mock_repo.size = 512
    mock_repo.default_branch = "main"
    mock_repo.parent = None
    client.github.rest.repos.get.return_value = MagicMock(parsed_data=mock_repo)

    result = client.get_repo_metadata("owner/repo")

    assert result is not None
    assert result["stars"] == 100
    assert result["language"] == "Python"
    assert result["archived"] is False
    assert "created_at" in result
    assert result["parent_full_name"] is None


# ---------------------------------------------------------------------------
# get_repo_forks
# ---------------------------------------------------------------------------


def test_get_repo_forks_returns_full_names(client):
    fork1 = MagicMock(full_name="fork-user/repo")
    fork2 = MagicMock(full_name="another/repo")
    client.github.rest.repos.list_forks.return_value = MagicMock(
        parsed_data=[fork1, fork2]
    )

    result = client.get_repo_forks("owner/repo", limit=5)

    assert result == ["fork-user/repo", "another/repo"]


def test_get_repo_forks_cache_hit_skips_api(client):
    cached = ["fork-user/repo"]
    client.cache = MagicMock()
    client.cache.get.return_value = json.dumps(cached)

    result = client.get_repo_forks("owner/repo", limit=5)

    assert result == cached
    client.github.rest.repos.list_forks.assert_not_called()


def test_get_repo_forks_returns_empty_on_request_failed(client):
    client.github.rest.repos.list_forks.side_effect = _make_request_failed(404)
    assert client.get_repo_forks("owner/repo") == []
