from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from ats_platform.ai.gemini_evaluator import evaluate_job_with_gemini, generate_interview_prep
from ats_platform.ai.ollama_evaluator import (
    check_ollama_health,
    evaluate_job_with_ollama,
    get_cached_ollama_status,
)
from ats_platform.ai.scoring_engine import apply_evaluation_to_job, evaluate_job_hybrid
from ats_platform.ai.semantic_matcher import compute_semantic_match
from ats_platform.api.workers import VALID_WORKER_ACTIONS, SSEBroadcaster, WorkerManager
from ats_platform.core.config import (
    APPLICATIONS_DIR,
    ATS_HOST,
    ATS_PORT,
    GEMINI_API_KEY,
    OLLAMA_MODEL,
    WEB_DIR,
    ensure_runtime_directories,
    get_logger,
    load_candidate_profile,
    load_evaluation_criteria,
)
from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import (
    DashboardKPIs,
    JobArchiveRequest,
    JobStatus,
    JobUpdateRequest,
    PaginatedJobsResponse,
    PipelineStage,
)
from ats_platform.latex.generator import generate_application_documents
from ats_platform.scrapers.resilient_extractor import reextract_job_from_url

logger = get_logger("ats_platform.api")

_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})


def _is_allowed_origin(origin: str) -> bool:
    clean = origin.strip().lower().rstrip("/")
    if not clean:
        return True
    for host in ("127.0.0.1", "localhost", "[::1]"):
        if clean in (f"http://{host}", f"https://{host}") or clean.startswith(
            (f"http://{host}:", f"https://{host}:")
        ):
            return True
    return False


class ReevaluateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    engine: str = "auto"
    force: bool = True


def create_app(db_manager: DatabaseManager | None = None, demo_mode: bool = False) -> FastAPI:
    ensure_runtime_directories()
    db = db_manager or DatabaseManager()
    broadcaster = SSEBroadcaster()
    worker_manager = WorkerManager(db=db, broadcaster=broadcaster)

    app = FastAPI(
        title="Autonomous ATS Platform v2.0",
        version="2.0.0",
        description="Local-first recruitment intelligence and 1-page LaTeX CV Control Center.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            f"http://127.0.0.1:{ATS_PORT}",
            f"http://localhost:{ATS_PORT}",
            "http://127.0.0.1:5050",
            "http://localhost:5050",
        ],
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def localhost_origin_lockdown(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        origin = request.headers.get("origin", "")
        if origin and not _is_allowed_origin(origin):
            return JSONResponse(
                status_code=403,
                content={"detail": f"Forbidden external origin: {origin}"},
            )

        host_header = request.headers.get("host", "")
        parsed_host = (urlsplit(f"//{host_header}").hostname or "").strip().lower()
        if host_header and parsed_host not in _ALLOWED_HOSTS:
            return JSONResponse(
                status_code=403,
                content={"detail": f"Forbidden host header: {host_header}"},
            )

        return await call_next(request)

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        index_path = WEB_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="web/index.html not found.")
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        kpis = db.get_dashboard_kpis()
        gemini_configured = bool(GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here")
        ollama_online, ollama_model_ok = get_cached_ollama_status(model=OLLAMA_MODEL)
        return {
            "status": "ok",
            "version": "2.0.0",
            "host": ATS_HOST,
            "port": ATS_PORT,
            "ollama_online": ollama_online,
            "ollama_model_installed": ollama_model_ok,
            "ollama_model": OLLAMA_MODEL,
            "gemini_configured": gemini_configured,
            "workers": worker_manager.get_all_states(),
            "kpis": kpis.model_dump(),
        }

    @app.get("/api/kpis", response_model=DashboardKPIs)
    def get_kpis() -> DashboardKPIs:
        return db.get_dashboard_kpis()

    @app.get("/api/jobs", response_model=PaginatedJobsResponse)
    def list_jobs(
        tab: str = Query(default="ALL_ACTIVE"),
        search: str = Query(default=""),
        min_score: int = Query(default=0, ge=0, le=100),
        modality: str = Query(default="ALL"),
        region: str = Query(default="ALL"),
        archetype: str = Query(default="ALL"),
        ai_status: str = Query(default="ALL"),
        country: str = Query(default=""),
        source: str = Query(default=""),
        sort_by: str = Query(default="date_desc"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=25, ge=1, le=100),
        include_kpis: bool = Query(default=False),
    ) -> PaginatedJobsResponse:
        return db.query_jobs_paginated(
            tab=tab,
            search=search,
            min_score=min_score,
            modality=modality,
            region=region,
            archetype=archetype,
            ai_status=ai_status,
            country=country,
            source=source,
            sort_by=sort_by,
            page=page,
            page_size=page_size,
            include_kpis=include_kpis,
        )

    @app.get("/api/job/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = db.get_job_by_id(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job.model_dump()

    @app.post("/api/job/{job_id}/update")
    def update_job(job_id: str, payload: JobUpdateRequest) -> dict[str, Any]:
        updates = payload.model_dump(exclude_none=True)
        updated = db.update_job(job_id, updates)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        broadcaster.publish(
            "job_updated", {"id": updated.id, "pipeline_stage": updated.pipeline_stage.value}
        )
        broadcaster.publish("kpis_updated", db.get_dashboard_kpis().model_dump())
        return updated.model_dump()

    @app.post("/api/job/{job_id}/archive")
    def archive_job(job_id: str, payload: JobArchiveRequest) -> dict[str, Any]:
        existing = db.get_job_by_id(job_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        updates: dict[str, Any] = {"archived": payload.archived}
        if payload.archived:
            updates["pipeline_stage"] = PipelineStage.ARCHIVED
            if payload.reason:
                updates["rejection_reason"] = payload.reason
        else:
            updates["pipeline_stage"] = PipelineStage.TODO
            if existing.status == JobStatus.REJECTED:
                updates["status"] = JobStatus.PENDING
                updates["rejection_reason"] = ""
        updated = db.update_job(job_id, updates)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        broadcaster.publish("job_updated", {"id": updated.id, "archived": updated.archived})
        broadcaster.publish("kpis_updated", db.get_dashboard_kpis().model_dump())
        return updated.model_dump()

    @app.post("/api/job/{job_id}/generate_application")
    def generate_application(job_id: str) -> dict[str, Any]:
        job = db.get_job_by_id(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        try:
            artifacts = generate_application_documents(job, demo_mode=demo_mode)
            persisted, _ = db.upsert_job(job, deduplicate=False)
            broadcaster.publish(
                "job_updated",
                {"id": persisted.id, "pipeline_stage": persisted.pipeline_stage.value},
            )
            broadcaster.publish("kpis_updated", db.get_dashboard_kpis().model_dump())
            return {
                "job": persisted.model_dump(),
                "cv_pages": artifacts.cv_pages,
                "cover_letter_pages": artifacts.cover_letter_pages,
                "output_dir": str(artifacts.output_dir),
            }
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Application generation failed for %s: %s", job_id, exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/job/{job_id}/download/{doc_type}")
    def download_application_pdf(job_id: str, doc_type: str) -> FileResponse:
        job = db.get_job_by_id(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        target = (
            job.cv_path
            if doc_type == "cv"
            else job.cover_letter_path
            if doc_type == "cover_letter"
            else ""
        )
        if not target:
            raise HTTPException(status_code=404, detail="Document has not been generated yet.")
        path = Path(target).resolve()
        allowed_root = APPLICATIONS_DIR.resolve()
        if not path.is_relative_to(allowed_root):
            raise HTTPException(
                status_code=403,
                detail="Access denied: document path outside applications directory.",
            )
        if not path.is_file():
            raise HTTPException(status_code=404, detail="PDF file missing on disk.")
        return FileResponse(path=str(path), media_type="application/pdf", filename=path.name)

    @app.post("/api/job/{job_id}/reextract")
    def reextract_job(job_id: str) -> dict[str, Any]:
        job = db.get_job_by_id(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        try:
            enriched = reextract_job_from_url(job)
            persisted, _ = db.upsert_job(enriched, deduplicate=False)
            broadcaster.publish("job_updated", {"id": persisted.id})
            return persisted.model_dump()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to fetch URL: {exc}") from exc

    @app.post("/api/job/{job_id}/revaluate")
    def revaluate_job(job_id: str, payload: ReevaluateRequest | None = None) -> dict[str, Any]:
        job = db.get_job_by_id(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

        engine = (payload.engine if payload else "auto").lower()
        force_flag = payload.force if payload is not None else True
        profile = load_candidate_profile(demo_mode=demo_mode)
        criteria = load_evaluation_criteria(demo_mode=demo_mode)

        try:
            if engine == "hybrid" or (
                engine == "auto" and GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here"
            ):
                updated = evaluate_job_hybrid(
                    job,
                    profile,
                    criteria,
                    db=db,
                    force=force_flag,
                    allow_ollama=check_ollama_health(timeout=1.5),
                    allow_gemini=True,
                    gemini_api_key=GEMINI_API_KEY,
                ).job
            elif engine == "gemini":
                updated = evaluate_job_with_gemini(job, profile, criteria, db=db, force=force_flag)
            elif engine == "ollama" or (engine == "auto" and check_ollama_health(timeout=1.5)):
                updated = evaluate_job_with_ollama(job, profile, criteria, db=db, force=force_flag)
            else:
                sim, _ = compute_semantic_match(job.title, job.description)
                updated = apply_evaluation_to_job(job, profile, criteria, semantic_similarity=sim)
        except Exception as exc:
            logger.warning("LLM re-evaluation fallback for %s: %s", job_id, exc)
            sim, _ = compute_semantic_match(job.title, job.description)
            updated = apply_evaluation_to_job(job, profile, criteria, semantic_similarity=sim)

        persisted, _ = db.upsert_job(updated, deduplicate=False)
        broadcaster.publish("job_updated", {"id": persisted.id})
        broadcaster.publish("kpis_updated", db.get_dashboard_kpis().model_dump())
        return persisted.model_dump()

    @app.post("/api/job/{job_id}/interview_prep")
    def interview_prep(job_id: str) -> dict[str, Any]:
        job = db.get_job_by_id(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        profile = load_candidate_profile(demo_mode=demo_mode)
        guide = generate_interview_prep(job, profile)
        updated = db.update_job(job_id, {"interview_prep_guide": guide})
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        broadcaster.publish("job_updated", {"id": updated.id})
        return updated.model_dump()

    @app.post("/api/workers/{action}/start")
    def start_worker(action: str, limit: int = Query(default=30, ge=1, le=500)) -> dict[str, Any]:
        if action not in VALID_WORKER_ACTIONS:
            raise HTTPException(status_code=400, detail=f"Invalid worker action '{action}'.")
        started, state = worker_manager.start_worker(action, limit=limit)
        return {"started": started, "worker": state}

    @app.post("/api/workers/{action}/stop")
    def stop_worker(action: str) -> dict[str, Any]:
        if action not in VALID_WORKER_ACTIONS:
            raise HTTPException(status_code=400, detail=f"Invalid worker action '{action}'.")
        state = worker_manager.stop_worker(action)
        return {"worker": state}

    @app.get("/api/events/stream")
    async def stream_events() -> StreamingResponse:
        return StreamingResponse(
            broadcaster.subscribe(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
