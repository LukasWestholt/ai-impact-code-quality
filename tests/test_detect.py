"""Tests for blobless detect-cohort routing + in-window/at-creation validation."""

from datetime import UTC, datetime, time

from ai_impact_code_quality_github import orchestrate
from ai_impact_code_quality_github.signal import S1Signal
from ai_impact_code_quality_github.study_config import load_study_config


def test_detect_cohort_routes_and_validates(tmp_path, monkeypatch):
    cfg = load_study_config()
    win = cfg.observation_window
    start = datetime.combine(win.start, time.min, tzinfo=UTC)
    end = datetime.combine(win.end, time.min, tzinfo=UTC)
    mid = start + (end - start) / 2
    before = datetime(2010, 1, 1, tzinfo=UTC)
    old_created = "2015-01-01T00:00:00Z"

    # repo_id -> (fake signal or None, created_at)
    cases = {
        "a/valid_s1": (S1Signal(date=mid, description="f"), old_created),
        "a/at_creation": (S1Signal(date=mid, description="f"), mid.isoformat()),
        "a/out_window": (S1Signal(date=before, description="f"), old_created),
        "a/no_signal": (None, old_created),
    }

    class FakeClient:
        def get_repo_metadata(self, rid):
            return {"created_at": cases[rid][1]}

    monkeypatch.setattr(orchestrate, "GitHubAPIClient", FakeClient)
    monkeypatch.setattr(
        orchestrate,
        "detect_signal_blobless",
        lambda url, rid, include_s3=True: cases[rid][0],  # noqa: ARG005
    )
    monkeypatch.setattr(
        orchestrate, "DETECT_NDJSON", tmp_path / "detect.ndjson"
    )

    entries = [{"full_name": r, "language": "python"} for r in cases]
    res = orchestrate.detect_cohort(entries, cfg, workers=1)

    assert res["a/valid_s1"]["valid"] is True
    assert res["a/valid_s1"]["signal_tier"] == "S1"
    assert res["a/at_creation"]["valid"] is False  # signal == creation date
    assert res["a/out_window"]["valid"] is False  # before observation window
    assert res["a/no_signal"]["valid"] is False  # no signal at all

    # Resumable: a second call reads the cache, detects nothing new.
    called = []
    monkeypatch.setattr(
        orchestrate,
        "detect_signal_blobless",
        lambda url, rid, include_s3=True: called.append(rid),  # noqa: ARG005
    )
    res2 = orchestrate.detect_cohort(entries, cfg, workers=1)
    assert called == []  # all served from detect.ndjson
    assert res2.keys() == res.keys()
