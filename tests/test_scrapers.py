from __future__ import annotations

import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import JobRecord, JobStatus, PipelineStage, WorkModality
from ats_platform.scrapers import ats_boards, collector, expired_sweeper, resilient_extractor


def _mock_response(
    status_code: int = 200,
    json_data: Any = None,
    text: str = "",
    headers: dict[str, str] | None = None,
    encoding: str = "utf-8",
    json_error: Exception | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.headers = headers or {}
    resp.encoding = encoding
    if json_error is not None:
        resp.json.side_effect = json_error
    else:
        resp.json.return_value = json_data
    raw_bytes = text.encode(encoding, errors="replace")
    resp.iter_content.return_value = [
        raw_bytes[i : i + 1024] for i in range(0, len(raw_bytes), 1024)
    ]
    resp.close.return_value = None
    return resp


def _public_addrinfo(host: str, port: int, type: int = 0) -> list[tuple[Any, ...]]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


# ---------------------------------------------------------------------------
# ats_boards.py tests
# ---------------------------------------------------------------------------


def test_fetch_greenhouse_board_filters_and_handles_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MagicMock()
    session.get.return_value = _mock_response(
        200,
        json_data={
            "jobs": [
                {
                    "title": "Office Manager",
                    "location": {"name": "Porto, Portugal"},
                    "absolute_url": "https://boards.greenhouse.io/acme/1",
                    "content": "<p>Manage office supplies.</p>",
                },
                {
                    "title": "Junior Software Engineer",
                    "location": {"name": "Remote - Portugal"},
                    "absolute_url": "https://boards.greenhouse.io/acme/2",
                    "content": "<p>Build Python &amp; SQL APIs in a collaborative team.</p>",
                    "first_published": "2026-10-01T10:00:00Z",
                },
            ]
        },
    )
    monkeypatch.setattr(ats_boards, "get_thread_http_session", lambda: session)

    jobs = ats_boards.fetch_greenhouse_board("acme-tech")
    assert len(jobs) == 1
    assert jobs[0].company == "Acme Tech"
    assert jobs[0].country == "Portugal"
    assert jobs[0].work_modality == WorkModality.REMOTE
    assert jobs[0].incomplete_description is True
    assert jobs[0].publication_date == "2026-10-01 10:00:00"

    session.get.return_value = _mock_response(500)
    assert ats_boards.fetch_greenhouse_board("acme-tech") == []

    session.get.side_effect = requests.Timeout("timed out")
    assert ats_boards.fetch_greenhouse_board("acme-tech") == []

    session.get.side_effect = None
    session.get.return_value = _mock_response(200, json_error=ValueError("bad json"))
    assert ats_boards.fetch_greenhouse_board("acme-tech") == []


def test_fetch_lever_board_parses_and_handles_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MagicMock()
    long_desc = "Build reliable backend services with C#, .NET, and SQL Server. " * 5
    session.get.return_value = _mock_response(
        200,
        json_data=[
            {
                "text": "Junior Backend Developer",
                "categories": {"location": "Zurich, Switzerland"},
                "hostedUrl": "https://jobs.lever.co/acme/1",
                "descriptionPlain": long_desc,
                "lists": [{"text": "Requirements", "content": "<li>C# and SQL</li>"}],
                "workplaceType": "hybrid",
                "createdAt": 1760000000000,
            }
        ],
    )
    monkeypatch.setattr(ats_boards, "get_thread_http_session", lambda: session)

    jobs = ats_boards.fetch_lever_board("acme")
    assert len(jobs) == 1
    assert jobs[0].country == "Switzerland"
    assert jobs[0].work_modality == WorkModality.HYBRID
    assert jobs[0].incomplete_description is False
    assert "Requirements" in jobs[0].description

    session.get.return_value = _mock_response(200, json_data={"not": "a list"})
    assert ats_boards.fetch_lever_board("acme") == []

    session.get.side_effect = requests.ConnectionError("boom")
    assert ats_boards.fetch_lever_board("acme") == []


def test_fetch_ashby_and_workable_boards_and_collect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MagicMock()

    def _fake_get(url: str, timeout: float = 10.0) -> MagicMock:
        if "ashbyhq" in url:
            return _mock_response(
                200,
                json_data={
                    "jobs": [
                        {
                            "title": "Graduate Python Engineer",
                            "location": "Berlin, Germany",
                            "jobUrl": "https://jobs.ashbyhq.com/acme/1",
                            "descriptionHtml": "<p>Python FastAPI systems.</p>",
                            "isRemote": True,
                            "publishedAt": "2026-10-05T08:00:00Z",
                        }
                    ]
                },
            )
        return _mock_response(404)

    session.get.side_effect = _fake_get
    session.post.return_value = _mock_response(
        200,
        json_data={
            "results": [
                {
                    "title": "Junior Data Engineer",
                    "shortcode": "ABC123",
                    "location": {"city": "Porto", "country": "Portugal"},
                    "remote": False,
                    "published": "2026-10-06",
                }
            ]
        },
    )
    monkeypatch.setattr(ats_boards, "get_thread_http_session", lambda: session)

    ashby_jobs = ats_boards.fetch_ashby_board("acme")
    assert len(ashby_jobs) == 1
    assert ashby_jobs[0].work_modality == WorkModality.REMOTE
    assert ashby_jobs[0].country == "Germany"

    workable_jobs = ats_boards.fetch_workable_board("acme")
    assert len(workable_jobs) == 1
    assert workable_jobs[0].url == "https://apply.workable.com/acme/j/ABC123/"

    session.get.side_effect = requests.Timeout("timeout")
    assert ats_boards.fetch_ashby_board("acme") == []
    session.post.side_effect = requests.RequestException("err")
    assert ats_boards.fetch_workable_board("acme") == []

    monkeypatch.setattr(ats_boards, "fetch_greenhouse_board", lambda s: [ashby_jobs[0]])
    monkeypatch.setattr(ats_boards, "fetch_lever_board", lambda s: [])
    monkeypatch.setattr(ats_boards, "fetch_ashby_board", lambda s: [workable_jobs[0]])
    combined = ats_boards.collect_from_ats_boards(("g",), ("l",), ("a",))
    assert len(combined) == 2


# ---------------------------------------------------------------------------
# resilient_extractor.py tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "https:///no-host",
        "http://localhost/admin",
        "http://sub.localhost/test",
        "http://printer.local/",
        "http://metadata.internal/",
        "http://127.0.0.1:8080/",
        "http://10.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.10/",
        "http://[::1]/",
    ],
)
def test_validate_public_http_url_blocks_ssrf(bad_url: str) -> None:
    with pytest.raises(ValueError):
        resilient_extractor.validate_public_http_url(bad_url)


def test_validate_public_http_url_dns_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
    assert (
        resilient_extractor.validate_public_http_url("https://example.com/jobs")
        == "https://example.com/jobs"
    )

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", port))
        ],
    )
    with pytest.raises(ValueError, match="Blocked non-public resolved IP"):
        resilient_extractor.validate_public_http_url("https://evil-rebind.example.com/")

    def _raise_gai(host: str, port: int, type: int = 0) -> list[Any]:
        raise socket.gaierror("DNS failed")

    monkeypatch.setattr(socket, "getaddrinfo", _raise_gai)
    with pytest.raises(ValueError, match="Unable to resolve"):
        resilient_extractor.validate_public_http_url("https://nonexistent.example.com/")


def test_safe_http_get_truncates_redirects_and_blocks_internal_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
    session = MagicMock()
    monkeypatch.setattr(resilient_extractor, "get_thread_http_session", lambda: session)

    # Truncation by max_bytes
    session.get.return_value = _mock_response(200, text="A" * 5000)
    resp = resilient_extractor.safe_http_get("https://example.com/big", max_bytes=100)
    assert resp.status_code == 200
    assert len(resp.text) == 100

    # Valid public redirect followed
    session.get.side_effect = [
        _mock_response(302, headers={"Location": "/final"}),
        _mock_response(200, text="ok"),
    ]
    redir = resilient_extractor.safe_http_get("https://example.com/start")
    assert redir.status_code == 200
    assert redir.url == "https://example.com/final"
    assert redir.text == "ok"

    # Redirect to loopback blocked
    session.get.side_effect = [
        _mock_response(302, headers={"Location": "http://127.0.0.1/secret"}),
    ]
    with pytest.raises(ValueError, match="Blocked non-public IP"):
        resilient_extractor.safe_http_get("https://example.com/ssrf")

    # Exceeds max_redirects
    session.get.side_effect = None
    session.get.return_value = _mock_response(302, headers={"Location": "/loop"})
    with pytest.raises(ValueError, match="Exceeded maximum redirects"):
        resilient_extractor.safe_http_get("https://example.com/loop", max_redirects=2)

    # Timeout propagates
    session.get.side_effect = requests.Timeout("slow")
    with pytest.raises(requests.Timeout):
        resilient_extractor.safe_http_get("https://example.com/slow")


def test_extract_job_details_jsonld_dom_and_reextract(
    monkeypatch: pytest.MonkeyPatch,
    job_factory: Callable[..., JobRecord],
) -> None:
    assert resilient_extractor.extract_job_details_from_url("") == ("", "", "")
    assert resilient_extractor.extract_job_details_from_url("ftp://example.com") == ("", "", "")

    long_body = "Build distributed Python and SQL services with strong automated testing. " * 6
    jsonld_html = (
        '<html><head><script type="application/ld+json">'
        f'{{"@graph": [{{"@type": "Organization", "name": "Ignored"}}, '
        f'{{"@type": "JobPosting", "title": "Junior Python Dev", '
        f'"hiringOrganization": {{"name": "GraphCorp"}}, "description": "<p>{long_body}</p>"}}]}}'
        "</script></head><body></body></html>"
    )
    monkeypatch.setattr(
        resilient_extractor,
        "safe_http_get",
        lambda url, timeout=15.0, max_bytes=2_000_000: _mock_response(200, text=jsonld_html),
    )
    title, company, desc = resilient_extractor.extract_job_details_from_url(
        "https://example.com/j1"
    )
    assert title == "Junior Python Dev"
    assert company == "GraphCorp"
    assert "distributed Python" in desc

    # DOM fallback
    dom_html = (
        f"<html><body><h1>Graduate C# Engineer</h1><article>{long_body}</article></body></html>"
    )
    monkeypatch.setattr(
        resilient_extractor,
        "safe_http_get",
        lambda url, timeout=15.0, max_bytes=2_000_000: _mock_response(200, text=dom_html),
    )
    t2, c2, d2 = resilient_extractor.extract_job_details_from_url("https://example.com/j2")
    assert t2 == "Graduate C# Engineer"
    assert c2 == ""
    assert len(d2) >= 180

    # HTTP error raises
    monkeypatch.setattr(
        resilient_extractor,
        "safe_http_get",
        lambda url, timeout=15.0, max_bytes=2_000_000: _mock_response(404, text="missing"),
    )
    with pytest.raises(requests.HTTPError):
        resilient_extractor.extract_job_details_from_url("https://example.com/404")

    # reextract resolves QUARANTINE -> TODO
    monkeypatch.setattr(
        resilient_extractor,
        "extract_job_details_from_url",
        lambda url, timeout=15.0: ("Junior C# Dev", "RealCo", long_body),
    )
    quar = job_factory(
        title="Untitled Role",
        company="Unknown Company",
        description="Too short.",
        incomplete_description=True,
    ).resolve_lifecycle_state()
    assert quar.pipeline_stage == PipelineStage.QUARANTINE
    enriched = resilient_extractor.reextract_job_from_url(quar)
    assert enriched.title == "Junior C# Dev"
    assert enriched.company == "RealCo"
    assert enriched.incomplete_description is False
    assert enriched.pipeline_stage == PipelineStage.TODO


# ---------------------------------------------------------------------------
# expired_sweeper.py tests
# ---------------------------------------------------------------------------


def test_probe_job_url_variants(
    monkeypatch: pytest.MonkeyPatch,
    job_factory: Callable[..., JobRecord],
) -> None:
    non_http = job_factory(url="mailto:hr@example.com")
    assert expired_sweeper._probe_job_url(non_http) == (non_http.id, False, "")

    job = job_factory(url="https://example.com/job/99")

    monkeypatch.setattr(
        expired_sweeper,
        "safe_http_get",
        lambda url, timeout=10.0, max_bytes=65536: _mock_response(404),
    )
    _, expired, reason = expired_sweeper._probe_job_url(job)
    assert expired is True
    assert "404" in reason

    monkeypatch.setattr(
        expired_sweeper,
        "safe_http_get",
        lambda url, timeout=10.0, max_bytes=65536: _mock_response(410),
    )
    assert expired_sweeper._probe_job_url(job)[1] is True

    monkeypatch.setattr(
        expired_sweeper,
        "safe_http_get",
        lambda url, timeout=10.0, max_bytes=65536: _mock_response(
            200, text="Sorry, this job is no longer accepting applications."
        ),
    )
    assert expired_sweeper._probe_job_url(job)[1] is True

    monkeypatch.setattr(
        expired_sweeper,
        "safe_http_get",
        lambda url, timeout=10.0, max_bytes=65536: _mock_response(200, text="Apply today!"),
    )
    assert expired_sweeper._probe_job_url(job)[1] is False

    monkeypatch.setattr(
        expired_sweeper,
        "safe_http_get",
        lambda url, timeout=10.0, max_bytes=65536: (_ for _ in ()).throw(requests.Timeout("t")),
    )
    assert expired_sweeper._probe_job_url(job)[1] is False


def test_run_expired_sweeper_updates_db_and_supports_cancel(
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live = job_factory(id="live1", url="https://example.com/live", status=JobStatus.APPROVED)
    dead = job_factory(id="dead1", url="https://example.com/dead", status=JobStatus.APPROVED)
    tmp_db.upsert_job(live, deduplicate=False)
    tmp_db.upsert_job(dead, deduplicate=False)

    def _fake_get(url: str, timeout: float = 10.0, max_bytes: int = 65536) -> MagicMock:
        if "dead" in url:
            return _mock_response(404)
        return _mock_response(200, text="Still hiring!")

    monkeypatch.setattr(expired_sweeper, "safe_http_get", _fake_get)
    progress_events: list[dict[str, Any]] = []

    stats = expired_sweeper.run_expired_sweeper(
        tmp_db,
        limit=10,
        max_workers=2,
        on_progress=progress_events.append,
    )
    assert stats == {"checked": 2, "expired_archived": 1, "still_live": 1}
    assert progress_events

    dead_after = tmp_db.get_job_by_id("dead1")
    assert dead_after is not None
    assert dead_after.status == JobStatus.REJECTED
    assert dead_after.archived is True
    assert dead_after.pipeline_stage == PipelineStage.ARCHIVED

    live_after = tmp_db.get_job_by_id("live1")
    assert live_after is not None
    assert live_after.status == JobStatus.APPROVED

    cancelled_stats = expired_sweeper.run_expired_sweeper(
        tmp_db,
        limit=10,
        max_workers=1,
        should_cancel=lambda: True,
    )
    assert cancelled_stats["checked"] == 0

    # Sweeper survives unexpected probe exceptions without crashing the worker loop.
    monkeypatch.setattr(
        expired_sweeper,
        "_probe_job_url",
        lambda job: (_ for _ in ()).throw(RuntimeError("unexpected parser crash")),
    )
    resilient_stats = expired_sweeper.run_expired_sweeper(tmp_db, limit=10, max_workers=1)
    assert resilient_stats["checked"] >= 1
    assert resilient_stats["expired_archived"] == 0


# ---------------------------------------------------------------------------
# collector.py tests
# ---------------------------------------------------------------------------


def test_collect_manual_links_preserves_comments_and_handles_failure(
    tmp_path: Path,
    tmp_db: DatabaseManager,
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    links_file = tmp_path / "links_to_process.txt"
    links_file.write_text(
        "# Header comment\nhttps://example.com/ok?utm_source=test\nhttps://example.com/fail\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(collector, "LINKS_FILE_PATH", links_file)

    def _fake_extract(url: str, timeout: float = 15.0) -> tuple[str, str, str]:
        if "fail" in url:
            raise requests.Timeout("timeout")
        return (
            "Junior Python Developer",
            "ManualCorp",
            "Build FastAPI Python and SQL services in Porto, Portugal. " * 5,
        )

    monkeypatch.setattr(collector, "extract_job_details_from_url", _fake_extract)

    processed, inserted = collector.collect_manual_links(tmp_db, demo_profile, demo_criteria)
    assert processed == 2
    assert inserted == 2

    remaining = links_file.read_text(encoding="utf-8")
    assert "# Header comment" in remaining
    assert "https://example.com/" not in remaining


def test_run_collection_cycle_deduplicates_and_tolerates_board_error(
    tmp_path: Path,
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(collector, "LINKS_FILE_PATH", tmp_path / "no_links.txt")
    monkeypatch.setattr(collector, "DEFAULT_GREENHOUSE_BOARDS", ("gh1",))
    monkeypatch.setattr(collector, "DEFAULT_LEVER_BOARDS", ("lv1",))
    monkeypatch.setattr(collector, "DEFAULT_ASHBY_BOARDS", ("as1",))

    primary = job_factory(
        id="c1", company="Acme Corp", title="Junior .NET Developer", source="Greenhouse"
    )
    duplicate = job_factory(
        id="c2",
        company="Acme Corp",
        title="Junior .NET Developer",
        source="Lever",
        url="https://lever.co/acme/dup",
    )
    monkeypatch.setattr(collector, "fetch_greenhouse_board", lambda slug: [primary])
    monkeypatch.setattr(collector, "fetch_lever_board", lambda slug: [duplicate])
    monkeypatch.setattr(
        collector,
        "fetch_ashby_board",
        lambda slug: (_ for _ in ()).throw(requests.Timeout("ashby down")),
    )

    progress_events: list[dict[str, Any]] = []
    stats = collector.run_collection_cycle(
        tmp_db,
        include_jobspy=False,
        demo_mode=True,
        on_progress=progress_events.append,
    )
    assert stats["collected_raw"] == 2
    assert stats["inserted_new"] == 1
    assert stats["merged_duplicates"] == 1
    assert len(progress_events) == 3

    cancelled = collector.run_collection_cycle(
        tmp_db,
        include_jobspy=False,
        demo_mode=True,
        should_cancel=lambda: True,
    )
    assert cancelled["collected_raw"] == 0
