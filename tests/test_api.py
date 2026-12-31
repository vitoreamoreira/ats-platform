from __future__ import annotations

import importlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import requests
from fastapi.testclient import TestClient

from ats_platform.ai.scoring_engine import HybridEvaluationResult
from ats_platform.api import server, workers
from ats_platform.core import config as ats_config
from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import JobRecord, JobStatus, PipelineStage, WorkModality
from ats_platform.latex.generator import ApplicationArtifacts


def _build_client(tmp_db: DatabaseManager, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(server, "get_cached_ollama_status", lambda model="": (False, False))
    monkeypatch.setattr(server, "GEMINI_API_KEY", "")
    app = server.create_app(db_manager=tmp_db, demo_mode=True)
    return TestClient(app)


def test_root_status_kpis_and_security_middleware(
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tmp_db.upsert_job(job_factory(id="k1", status=JobStatus.APPROVED, compatibility_score=80))
    client = _build_client(tmp_db, monkeypatch)

    root = client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers["content-type"]

    status = client.get("/api/status", headers={"Origin": "http://127.0.0.1:5050"})
    assert status.status_code == 200
    body = status.json()
    assert body["status"] == "ok"
    assert body["version"] == "2.0.0"
    assert body["ollama_online"] is False
    assert body["gemini_configured"] is False
    assert "workers" in body
    assert body["kpis"]["total_jobs"] == 1

    kpis = client.get("/api/kpis")
    assert kpis.status_code == 200
    assert kpis.json()["approved_active"] == 1

    bad_origin = client.get("/api/status", headers={"Origin": "https://evil.example.com"})
    assert bad_origin.status_code == 403

    bad_host = client.get("/api/status", headers={"Host": "evil.example.com"})
    assert bad_host.status_code == 403


def test_jobs_list_get_update_and_archive(
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    j1 = job_factory(
        id="api1",
        title="Junior C# Developer",
        status=JobStatus.APPROVED,
        compatibility_score=86,
        work_modality=WorkModality.HYBRID,
    )
    j2 = job_factory(
        id="api2",
        title="Junior Python Engineer",
        company="OtherCorp",
        status=JobStatus.APPROVED,
        compatibility_score=64,
        work_modality=WorkModality.REMOTE,
    )
    tmp_db.upsert_job(j1, deduplicate=False)
    tmp_db.upsert_job(j2, deduplicate=False)
    client = _build_client(tmp_db, monkeypatch)

    resp = client.get(
        "/api/jobs",
        params={"tab": "active", "min_score": 70, "modality": "HYBRID", "include_kpis": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 1
    assert data["items"][0]["id"] == "api1"
    assert "description" not in data["items"][0]
    assert data["kpis"]["total_jobs"] == 2

    assert client.get("/api/job/does-not-exist").status_code == 404
    detail = client.get("/api/job/api1")
    assert detail.status_code == 200
    assert "description" in detail.json()

    upd_missing = client.post("/api/job/missing/update", json={"notes": "x"})
    assert upd_missing.status_code == 404

    upd = client.post(
        "/api/job/api1/update",
        json={"notes": "Referred by friend", "pipeline_stage": "SENT"},
    )
    assert upd.status_code == 200
    assert upd.json()["pipeline_stage"] == "SENT"
    assert upd.json()["applied_at"] != ""

    assert client.post("/api/job/missing/archive", json={"archived": True}).status_code == 404
    arch = client.post("/api/job/api2/archive", json={"archived": True, "reason": "Closed"})
    assert arch.status_code == 200
    assert arch.json()["archived"] is True
    assert arch.json()["pipeline_stage"] == "ARCHIVED"

    unarch = client.post("/api/job/api2/archive", json={"archived": False})
    assert unarch.status_code == 200
    assert unarch.json()["archived"] is False
    assert unarch.json()["pipeline_stage"] == "TODO"


def test_revaluate_interview_prep_and_reextract(
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tmp_db.upsert_job(job_factory(id="ev1", status=JobStatus.APPROVED), deduplicate=False)
    client = _build_client(tmp_db, monkeypatch)

    # Deterministic fallback when Ollama is offline
    monkeypatch.setattr(server, "check_ollama_health", lambda timeout=1.5: False)
    rev = client.post("/api/job/ev1/revaluate", json={"engine": "auto"})
    assert rev.status_code == 200
    assert rev.json()["compatibility_score"] > 0

    # Fallback when forced Ollama raises
    def _boom(*args: Any, **kwargs: Any) -> JobRecord:
        raise requests.Timeout("ollama timeout")

    monkeypatch.setattr(server, "evaluate_job_with_ollama", _boom)
    rev_fb = client.post("/api/job/ev1/revaluate", json={"engine": "ollama"})
    assert rev_fb.status_code == 200

    # Explicit hybrid engine passes force flag through to evaluate_job_hybrid
    captured: dict[str, Any] = {}

    def _fake_hybrid(
        job: JobRecord,
        profile: dict[str, Any],
        criteria: dict[str, Any],
        **kwargs: Any,
    ) -> HybridEvaluationResult:
        captured.update(kwargs)
        updated = job.model_copy(
            update={"compatibility_score": 88, "evaluated_by_llm": True, "evaluated_by_cloud": True}
        )
        return HybridEvaluationResult(job=updated, layer_reached=3)

    monkeypatch.setattr(server, "evaluate_job_hybrid", _fake_hybrid)
    rev_hybrid = client.post("/api/job/ev1/revaluate", json={"engine": "hybrid", "force": True})
    assert rev_hybrid.status_code == 200
    assert rev_hybrid.json()["compatibility_score"] == 88
    assert captured["force"] is True
    assert captured["db"] is tmp_db

    # Offline interview prep dossier
    prep = client.post("/api/job/ev1/interview_prep")
    assert prep.status_code == 200
    assert "Interview Prep Dossier" in prep.json()["interview_prep_guide"]

    # Re-extract success & failure
    monkeypatch.setattr(
        server,
        "reextract_job_from_url",
        lambda job: job.model_copy(update={"description": "Updated enriched description. " * 10}),
    )
    rex_ok = client.post("/api/job/ev1/reextract")
    assert rex_ok.status_code == 200
    assert "Updated enriched description" in rex_ok.json()["description"]

    def _fail_extract(job: JobRecord) -> JobRecord:
        raise requests.HTTPError("503")

    monkeypatch.setattr(server, "reextract_job_from_url", _fail_extract)
    assert client.post("/api/job/ev1/reextract").status_code == 502


def test_generate_application_and_download_security(
    tmp_path: Path,
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apps_dir = tmp_path / "apps"
    apps_dir.mkdir()
    monkeypatch.setattr(server, "APPLICATIONS_DIR", apps_dir)

    tmp_db.upsert_job(job_factory(id="gen1", status=JobStatus.APPROVED), deduplicate=False)
    client = _build_client(tmp_db, monkeypatch)

    # Download before generation -> 404
    assert client.get("/api/job/gen1/download/cv").status_code == 404

    # Path traversal outside APPLICATIONS_DIR -> 403
    outside_pdf = tmp_path / "secret.pdf"
    outside_pdf.write_bytes(b"%PDF-1.4 secret")
    tmp_db.update_job("gen1", {"cv_path": str(outside_pdf)})
    assert client.get("/api/job/gen1/download/cv").status_code == 403

    # Mocked generation writes inside apps_dir and advances to READY_TO_APPLY
    def _fake_generate(job: JobRecord, demo_mode: bool = False) -> ApplicationArtifacts:
        out_dir = apps_dir / job.id
        out_dir.mkdir(parents=True, exist_ok=True)
        cv_pdf = out_dir / "cv.pdf"
        cl_pdf = out_dir / "cl.pdf"
        cv_pdf.write_bytes(b"%PDF-1.4 cv")
        cl_pdf.write_bytes(b"%PDF-1.4 cl")
        job.cv_path = str(cv_pdf)
        job.cover_letter_path = str(cl_pdf)
        job.application_dir = str(out_dir)
        job.pipeline_stage = PipelineStage.READY_TO_APPLY
        return ApplicationArtifacts(
            cv_tex_path=out_dir / "cv.tex",
            cv_pdf_path=cv_pdf,
            cv_pages=1,
            cover_letter_tex_path=out_dir / "cl.tex",
            cover_letter_pdf_path=cl_pdf,
            cover_letter_pages=1,
            output_dir=out_dir,
        )

    monkeypatch.setattr(server, "generate_application_documents", _fake_generate)
    gen = client.post("/api/job/gen1/generate_application")
    assert gen.status_code == 200
    assert gen.json()["cv_pages"] == 1
    assert gen.json()["job"]["pipeline_stage"] == "READY_TO_APPLY"

    dl = client.get("/api/job/gen1/download/cv")
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "application/pdf"
    assert dl.content.startswith(b"%PDF-1.4")
    # output_dir must expose only the folder basename, never the full local filesystem path.
    assert gen.json()["output_dir"] == "gen1"


def test_worker_endpoints_validation_and_mocked_sweep(
    tmp_db: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        workers,
        "run_expired_sweeper",
        lambda db, limit=50, should_cancel=None, on_progress=None: {
            "checked": 0,
            "expired_archived": 0,
            "still_live": 0,
        },
    )
    client = _build_client(tmp_db, monkeypatch)

    assert client.post("/api/workers/unknown_action/start").status_code == 400
    assert client.post("/api/workers/unknown_action/stop").status_code == 400

    start = client.post("/api/workers/sweep_expired/start?limit=50")
    assert start.status_code == 200
    assert start.json()["started"] is True

    # Wait briefly for mocked worker thread to finish cleanly before teardown.
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        status = client.get("/api/status").json()
        state = status["workers"]["sweep_expired"]["status"]
        if state in ("COMPLETED", "ERROR", "CANCELLED"):
            break
        time.sleep(0.05)

    assert client.get("/api/status").json()["workers"]["sweep_expired"]["status"] == "COMPLETED"
    stop = client.post("/api/workers/sweep_expired/stop")
    assert stop.status_code == 200


def test_importing_server_does_not_initialize_db_until_lifespan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lazy_db_path = tmp_path / "lazy_lifespan.db"
    init_calls: list[Path | str | None] = []
    ensure_calls: list[bool] = []
    orig_init = DatabaseManager.__init__
    orig_ensure = ats_config.ensure_runtime_directories

    def _spy_init(self: DatabaseManager, db_path: Path | str | None = None) -> None:
        init_calls.append(db_path)
        target = lazy_db_path if db_path is None else Path(db_path)
        orig_init(self, target)

    monkeypatch.setattr(DatabaseManager, "__init__", _spy_init)
    monkeypatch.setattr(
        ats_config,
        "ensure_runtime_directories",
        lambda: ensure_calls.append(True),
    )

    reloaded = importlib.reload(server)
    try:
        assert init_calls == []
        assert ensure_calls == []
        assert not lazy_db_path.exists()
        assert getattr(reloaded.app.state, "db", None) is None

        explicit_app = reloaded.create_app()
        assert init_calls == []
        assert ensure_calls == []
        assert not lazy_db_path.exists()

        with TestClient(reloaded.app) as client:
            assert len(init_calls) == 1
            assert len(ensure_calls) == 1
            assert lazy_db_path.is_file()
            assert getattr(reloaded.app.state, "db", None) is not None
            assert client.get("/api/kpis").status_code == 200

        client_no_lifespan = TestClient(explicit_app)
        assert len(init_calls) == 1
        assert client_no_lifespan.get("/api/kpis").status_code == 200
        assert len(init_calls) == 2
    finally:
        reloaded.ensure_runtime_directories = orig_ensure
