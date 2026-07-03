"""Tests for star history GitHub API functions."""

import os
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from ai_impact_code_quality_github.api.search import (
    GitHubAPIClient,
    StarRecord,
    _parse_last_page,
    _sample_pages,
)

# ---------------------------------------------------------------------------
# _parse_last_page
# ---------------------------------------------------------------------------


def test_parse_last_page_valid():
    header = (
        '<https://api.github.com/repos/o/r/stargazers?page=2>; rel="next", '
        '<https://api.github.com/repos/o/r/stargazers?page=42>; rel="last"'
    )
    assert _parse_last_page(header) == 42


def test_parse_last_page_no_link():
    assert _parse_last_page("") is None


def test_parse_last_page_only_next():
    header = '<https://api.github.com/repos/o/r/stargazers?page=2>; rel="next"'
    assert _parse_last_page(header) is None


def test_parse_last_page_per_page_param():
    header = (
        '<https://api.github.com/repos/o/r/stargazers?per_page=100&page=5>; rel="next", '
        '<https://api.github.com/repos/o/r/stargazers?per_page=100&page=99>; rel="last"'
    )
    assert _parse_last_page(header) == 99


# ---------------------------------------------------------------------------
# _sample_pages
# ---------------------------------------------------------------------------


def test_sample_pages_within_budget():
    assert _sample_pages(5, 16) == [1, 2, 3, 4, 5]


def test_sample_pages_exact_budget():
    pages = _sample_pages(16, 16)
    assert pages == list(range(1, 17))


def test_sample_pages_over_budget_count():
    pages = _sample_pages(100, 16)
    assert len(pages) == 16


def test_sample_pages_over_budget_includes_first_and_last():
    pages = _sample_pages(100, 16)
    assert pages[0] == 1
    assert pages[-1] == 100


def test_sample_pages_sorted():
    pages = _sample_pages(200, 8)
    assert pages == sorted(pages)


def test_sample_pages_single_page():
    assert _sample_pages(1, 16) == [1]


# ---------------------------------------------------------------------------
# get_star_history, mocked
# ---------------------------------------------------------------------------


def _starred(ts: str) -> dict:
    return {"starred_at": ts, "user": {"login": "u"}}


def _link(last: int) -> str:
    return (
        f'<https://api.github.com/repos/o/r/stargazers?page=2>; rel="next", '
        f'<https://api.github.com/repos/o/r/stargazers?page={last}>; rel="last"'
    )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        "ai_impact_code_quality_github.api.search.get_settings",
        lambda: MagicMock(github=MagicMock(token="tok")),  # noqa: S106
    )
    monkeypatch.setattr(
        "ai_impact_code_quality_github.api.search.create_cache_strategy",
        lambda _: None,
    )
    c = GitHubAPIClient.__new__(GitHubAPIClient)
    c.github = MagicMock()
    c.cache = None
    c.store = MagicMock()
    c.store.get.return_value = None
    c.settings = MagicMock()
    return c


def test_star_history_empty_response(client):
    client._fetch_stargazers_page = MagicMock(return_value=([], ""))  # noqa: SLF001
    assert client.get_star_history("owner/repo") == []


def test_star_history_single_page(client):
    items = [_starred(f"2024-0{i + 1}-01T00:00:00Z") for i in range(5)]
    client._fetch_stargazers_page = MagicMock(return_value=(items, ""))  # noqa: SLF001
    client.get_repo_metadata = MagicMock(
        return_value={"stars": 5, "full_name": "owner/repo"}
    )

    records = client.get_star_history("owner/repo")

    assert len(records) >= 2
    assert all(isinstance(r, StarRecord) for r in records)
    assert records[-1].count == 5
    assert records[-1].date.tzinfo is not None


def test_star_history_multi_page_fetches_all(client):
    items_p1 = [_starred(f"2024-01-{i + 1:02d}T00:00:00Z") for i in range(5)]
    items_p2 = [_starred(f"2024-02-{i + 1:02d}T00:00:00Z") for i in range(5)]

    def fetch_page(_owner, _repo, page):
        if page == 1:
            return items_p1, _link(2)
        return items_p2, ""

    client._fetch_stargazers_page = MagicMock(side_effect=fetch_page)  # noqa: SLF001
    client.get_repo_metadata = MagicMock(return_value={"stars": 10})

    records = client.get_star_history("owner/repo", max_requests=16)

    assert records[-1].count == 10
    counts = [r.count for r in records[:-1]]
    assert counts[0] == 1


def test_star_history_many_pages_samples(client):
    base = "2024-01-01T00:00:00Z"

    def fetch_page(_owner, _repo, page):
        link = _link(50) if page == 1 else ""
        return [_starred(base)], link

    client._fetch_stargazers_page = MagicMock(side_effect=fetch_page)  # noqa: SLF001
    client.get_repo_metadata = MagicMock(return_value={"stars": 5000})

    records = client.get_star_history("owner/repo", max_requests=16)

    page_calls = client._fetch_stargazers_page.call_count  # noqa: SLF001
    assert page_calls <= 16
    assert records[-1].count == 5000


def test_star_history_dates_are_timezone_aware(client):
    items = [_starred("2023-06-15T12:00:00Z")]
    client._fetch_stargazers_page = MagicMock(return_value=(items, ""))  # noqa: SLF001
    client.get_repo_metadata = MagicMock(return_value={"stars": 1})

    records = client.get_star_history("owner/repo")

    for r in records:
        assert r.date.tzinfo is not None


def test_star_history_no_metadata_omits_current(client):
    items = [_starred("2023-01-01T00:00:00Z")]
    client._fetch_stargazers_page = MagicMock(return_value=(items, ""))  # noqa: SLF001
    client.get_repo_metadata = MagicMock(return_value=None)

    records = client.get_star_history("owner/repo")

    assert all(r.count != 0 for r in records)
    last_ts = records[-1].date
    assert last_ts < datetime.now(tz=UTC)


# ---------------------------------------------------------------------------
# Integration test: hits real GitHub API, skipped without GITHUB_TOKEN
# ---------------------------------------------------------------------------

_INTEGRATION_REPO = "star-history/star-history"

pytestmark_integration = pytest.mark.skipif(
    not os.environ.get("GITHUB_TOKEN"),
    reason="GITHUB_TOKEN not set",
)


@pytestmark_integration
def test_star_history_real_api():
    """Fetch real star history and verify structure and ordering."""
    client = GitHubAPIClient()
    records = client.get_star_history(_INTEGRATION_REPO)

    assert len(records) >= 2, "expected at least 2 data points"
    assert all(isinstance(r, StarRecord) for r in records)

    dates = [r.date for r in records]
    assert dates == sorted(dates), "records must be chronologically ordered"

    counts = [r.count for r in records]
    assert counts == sorted(counts), "star counts must be non-decreasing"

    assert all(r.date.tzinfo is not None for r in records)
    assert records[-1].count > 0
