from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

import requests

from ats_platform.ai.gemini_evaluator import (
    clear_last_gemini_usage,
    consume_last_gemini_usage,
    evaluate_job_with_gemini,
)
from ats_platform.ai.ollama_evaluator import check_ollama_model_ready, evaluate_job_with_ollama
from ats_platform.ai.scoring_engine import (
    GeminiRunBudget,
    evaluate_job_hybrid,
    get_valid_cached_extraction,
)
from ats_platform.core.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    OLLAMA_MODEL,
    get_logger,
    load_candidate_profile,
    load_evaluation_criteria,
)
from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import WorkerStatus
from ats_platform.scrapers.collector import run_collection_cycle
from ats_platform.scrapers.expired_sweeper import run_expired_sweeper

logger = get_logger("ats_platform.workers")

VALID_WORKER_ACTIONS: tuple[str, ...] = (
    "collect",
    "evaluate_local",
    "evaluate_cloud",
    "sweep_expired",
)


_WIN_ABS_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\"]+")
_POSIX_ABS_PATH_RE = re.compile(
    r"/(?:Users|home|var|tmp|private|etc|opt|root|srv|mnt|proc|sys)/[^\s'\"]+"
)


def sanitize_error_message(message: str) -> str:
    """Strip tracebacks and redact absolute local filesystem paths from error text."""
    text = str(message or "").strip()
    if not text:
        return ""
    if "Traceback (most recent call last)" in text:
        return "An internal error occurred."
    text = _WIN_ABS_PATH_RE.sub("<redacted-path>", text)
    text = _POSIX_ABS_PATH_RE.sub("<redacted-path>", text)
    return text.splitlines()[0][:300]


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


class SSEBroadcaster:
    """Thread-safe async pub/sub broadcaster for Server-Sent Events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue[str]] = set()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._loop = loop

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        payload = json.dumps(
            {"type": event_type, "timestamp": _utc_iso(), "data": data},
            ensure_ascii=False,
        )
        formatted = f"event: {event_type}\ndata: {payload}\n\n"
        with self._lock:
            loop = self._loop
            subs = list(self._subscribers)

        if not subs:
            return

        if loop is not None and loop.is_running():
            for q in subs:
                try:
                    loop.call_soon_threadsafe(self._safe_put, q, formatted)
                except RuntimeError:
                    # Event loop closed concurrently during shutdown or test teardown.
                    continue

    @staticmethod
    def _safe_put(queue: asyncio.Queue[str], item: str) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            pass

    async def subscribe(self) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        self.attach_loop(loop)
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=128)
        with self._lock:
            self._subscribers.add(queue)
        try:
            yield f"event: connected\ndata: {json.dumps({'timestamp': _utc_iso()})}\n\n"
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield msg
                except TimeoutError:
                    yield f"event: heartbeat\ndata: {json.dumps({'timestamp': _utc_iso()})}\n\n"
        finally:
            with self._lock:
                self._subscribers.discard(queue)


class WorkerManager:
    """Thread-safe background worker orchestrator with explicit WorkerStatus state machine."""

    def __init__(self, db: DatabaseManager, broadcaster: SSEBroadcaster) -> None:
        self.db = db
        self.broadcaster = broadcaster
        self._lock = threading.RLock()
        self._states: dict[str, dict[str, Any]] = {
            action: {
                "action": action,
                "status": WorkerStatus.IDLE.value,
                "message": "Ready",
                "progress": {},
                "started_at": None,
                "finished_at": None,
            }
            for action in VALID_WORKER_ACTIONS
        }
        self._cancel_flags: dict[str, threading.Event] = {
            action: threading.Event() for action in VALID_WORKER_ACTIONS
        }
        self._threads: dict[str, threading.Thread | None] = {
            action: None for action in VALID_WORKER_ACTIONS
        }
        self._run_ids: dict[str, int] = dict.fromkeys(VALID_WORKER_ACTIONS, 0)

    def _snapshot_locked(self, action: str) -> dict[str, Any]:
        state = self._states[action]
        snap = dict(state)
        snap["progress"] = dict(state.get("progress") or {})
        return snap

    def get_all_states(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: self._snapshot_locked(k) for k in self._states}

    def transition_worker_state(
        self,
        action: str,
        new_status: WorkerStatus,
        message: str = "",
        progress: dict[str, Any] | None = None,
        run_id: int | None = None,
    ) -> dict[str, Any]:
        """Thread-safe WorkerStatus state machine transition + SSE broadcast."""
        with self._lock:
            if run_id is not None and run_id != self._run_ids[action]:
                return self._snapshot_locked(action)

            state = self._states[action]
            current = WorkerStatus(state["status"])
            # Prevent in-flight progress callbacks from regressing CANCELLING back to RUNNING.
            if current == WorkerStatus.CANCELLING and new_status == WorkerStatus.RUNNING:
                if progress is not None:
                    state["progress"] = dict(progress)
                snapshot = self._snapshot_locked(action)
            else:
                state["status"] = new_status.value
                if message:
                    state["message"] = sanitize_error_message(message)
                if progress is not None:
                    state["progress"] = dict(progress)
                if new_status == WorkerStatus.RUNNING:
                    state["started_at"] = _utc_iso()
                    state["finished_at"] = None
                elif new_status in (
                    WorkerStatus.COMPLETED,
                    WorkerStatus.CANCELLED,
                    WorkerStatus.ERROR,
                ):
                    state["finished_at"] = _utc_iso()
                snapshot = self._snapshot_locked(action)

        self.broadcaster.publish("worker_state", snapshot)
        return snapshot

    def start_worker(self, action: str, limit: int = 30) -> tuple[bool, dict[str, Any]]:
        if action not in VALID_WORKER_ACTIONS:
            raise ValueError(f"Unknown worker action '{action}'.")

        with self._lock:
            current = WorkerStatus(self._states[action]["status"])
            existing_thread = self._threads[action]
            if current in (WorkerStatus.RUNNING, WorkerStatus.CANCELLING) or (
                existing_thread is not None and existing_thread.is_alive()
            ):
                return False, self._snapshot_locked(action)

            run_id = self._run_ids[action] + 1
            self._run_ids[action] = run_id
            cancel_evt = threading.Event()
            self._cancel_flags[action] = cancel_evt
            snapshot = self.transition_worker_state(
                action,
                WorkerStatus.RUNNING,
                message=f"Starting {action}...",
                progress={},
                run_id=run_id,
            )

            thread = threading.Thread(
                target=self._run_worker_thread,
                args=(action, limit, cancel_evt, run_id),
                daemon=True,
                name=f"worker-{action}",
            )
            self._threads[action] = thread
            thread.start()
            return True, snapshot

    def stop_worker(self, action: str) -> dict[str, Any]:
        if action not in VALID_WORKER_ACTIONS:
            raise ValueError(f"Unknown worker action '{action}'.")

        with self._lock:
            current = WorkerStatus(self._states[action]["status"])
            if current != WorkerStatus.RUNNING:
                return self._snapshot_locked(action)
            self._cancel_flags[action].set()
            run_id = self._run_ids[action]
            return self.transition_worker_state(
                action,
                WorkerStatus.CANCELLING,
                message="Cancellation requested...",
                run_id=run_id,
            )

    def _run_worker_thread(
        self,
        action: str,
        limit: int,
        cancel_evt: threading.Event,
        run_id: int,
    ) -> None:
        should_cancel: Callable[[], bool] = cancel_evt.is_set

        def _report_collect(prog: dict[str, Any]) -> None:
            self.transition_worker_state(
                action,
                WorkerStatus.RUNNING,
                message=f"Collecting from {prog.get('source', 'sources')}...",
                progress=prog,
                run_id=run_id,
            )

        def _report_sweep(prog: dict[str, Any]) -> None:
            self.transition_worker_state(
                action,
                WorkerStatus.RUNNING,
                message=f"Swept {prog.get('checked', 0)}/{prog.get('total', 0)} URLs...",
                progress=prog,
                run_id=run_id,
            )

        try:
            if action == "collect":
                result = run_collection_cycle(
                    self.db,
                    include_jobspy=True,
                    should_cancel=should_cancel,
                    on_progress=_report_collect,
                )
            elif action == "sweep_expired":
                result = run_expired_sweeper(
                    self.db,
                    limit=max(50, limit),
                    should_cancel=should_cancel,
                    on_progress=_report_sweep,
                )
            elif action in ("evaluate_local", "evaluate_cloud"):
                result = self._run_ai_batch(
                    action=action,
                    use_cloud=(action == "evaluate_cloud"),
                    limit=limit,
                    should_cancel=should_cancel,
                    run_id=run_id,
                )
            else:
                result = {}

            if cancel_evt.is_set():
                self.transition_worker_state(
                    action,
                    WorkerStatus.CANCELLED,
                    message="Cancelled by operator.",
                    progress=result,
                    run_id=run_id,
                )
            else:
                self.transition_worker_state(
                    action,
                    WorkerStatus.COMPLETED,
                    message="Completed successfully.",
                    progress=result,
                    run_id=run_id,
                )
            try:
                self.broadcaster.publish("kpis_updated", self.db.get_dashboard_kpis().model_dump())
            except Exception as kpi_exc:
                logger.warning("Failed to broadcast KPIs after worker '%s': %s", action, kpi_exc)
        except Exception as exc:
            logger.exception("Worker '%s' failed: %s", action, exc)
            safe_msg = sanitize_error_message(str(exc)) or f"Worker '{action}' failed."
            self.transition_worker_state(
                action,
                WorkerStatus.ERROR,
                message=safe_msg,
                run_id=run_id,
            )
        finally:
            current_thread = threading.current_thread()
            with self._lock:
                if self._threads[action] is current_thread:
                    self._threads[action] = None
                stale_status = WorkerStatus(self._states[action]["status"])
                still_active = self._run_ids[action] == run_id and stale_status in (
                    WorkerStatus.RUNNING,
                    WorkerStatus.CANCELLING,
                )
            if still_active:
                self.transition_worker_state(
                    action,
                    WorkerStatus.CANCELLED if cancel_evt.is_set() else WorkerStatus.ERROR,
                    message=(
                        "Cancelled by operator."
                        if cancel_evt.is_set()
                        else f"Worker '{action}' terminated unexpectedly."
                    ),
                    run_id=run_id,
                )

    def _run_ai_batch(
        self,
        action: str,
        use_cloud: bool,
        limit: int,
        should_cancel: Callable[[], bool],
        run_id: int,
    ) -> dict[str, int]:
        profile = load_candidate_profile(demo_mode=False)
        criteria = load_evaluation_criteria(demo_mode=False)
        pending = self.db.get_jobs_pending_ai(limit=limit)
        stats = {"processed": 0, "total": len(pending), "approved": 0, "rejected": 0, "errors": 0}

        if not pending:
            return stats

        if use_cloud and (not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here"):
            raise RuntimeError("GEMINI_API_KEY is not configured in .env.")
        if not use_cloud:
            daemon_ok, model_ok = check_ollama_model_ready()
            if not daemon_ok:
                raise RuntimeError("Local Ollama daemon is unreachable at configured OLLAMA_HOST.")
            if not model_ok:
                raise RuntimeError(
                    f"Ollama model '{OLLAMA_MODEL}' is not installed locally. "
                    f"Run 'ollama pull {OLLAMA_MODEL}' first."
                )

        budget = GeminiRunBudget.from_criteria(criteria) if use_cloud else None
        if use_cloud:
            stats["gemini_calls"] = 0
            stats["gemini_fallbacks"] = 0
            stats["gemini_tokens"] = 0

        for idx, job in enumerate(pending, start=1):
            if should_cancel():
                break
            try:
                if use_cloud and budget is not None:
                    cached_cloud = get_valid_cached_extraction(self.db, job, "gemini", GEMINI_MODEL)
                    if cached_cloud is not None:
                        updated = evaluate_job_with_gemini(
                            job, profile, criteria, db=self.db, force=False
                        )
                        budget.record_cache_hit()
                    elif budget.try_acquire():
                        clear_last_gemini_usage()
                        updated = evaluate_job_with_gemini(
                            job, profile, criteria, db=self.db, force=False
                        )
                        budget.record_usage(consume_last_gemini_usage())
                    else:
                        logger.warning(
                            "Gemini per-run budget cap reached in worker '%s'; "
                            "falling back to Layer 2 local evaluation | "
                            "job_id=%s calls_made=%d max_calls=%d",
                            action,
                            job.id,
                            budget.calls_made,
                            budget.max_calls,
                        )
                        updated = evaluate_job_hybrid(
                            job,
                            profile,
                            criteria,
                            db=self.db,
                            force=False,
                            allow_ollama=True,
                            allow_gemini=False,
                        ).job
                    stats["gemini_calls"] = budget.calls_made
                    stats["gemini_fallbacks"] = budget.fallback_count
                    stats["gemini_tokens"] = budget.total_tokens
                else:
                    updated = evaluate_job_with_ollama(
                        job, profile, criteria, db=self.db, force=False
                    )
                self.db.upsert_job(updated, deduplicate=False)
                stats["processed"] += 1
                if updated.status.value == "APPROVED":
                    stats["approved"] += 1
                elif updated.status.value == "REJECTED":
                    stats["rejected"] += 1
            except requests.HTTPError as exc:
                status_code = exc.response.status_code if exc.response is not None else 0
                if status_code in (401, 403, 404):
                    raise RuntimeError(
                        f"Fatal HTTP {status_code} from AI provider; aborting batch without modifying remaining jobs."
                    ) from exc
                logger.warning("AI evaluation HTTP error for %s (%s): %s", job.id, job.title, exc)
                stats["errors"] += 1
            except Exception as exc:
                logger.warning("AI evaluation failed for %s (%s): %s", job.id, job.title, exc)
                stats["errors"] += 1

            self.transition_worker_state(
                action,
                WorkerStatus.RUNNING,
                message=f"Evaluated {idx}/{len(pending)}: {job.company} - {job.title}",
                progress=dict(stats),
                run_id=run_id,
            )

        if use_cloud and budget is not None:
            logger.info(
                "Worker '%s' Gemini telemetry | calls=%d/%d cache_hits=%d fallbacks=%d "
                "prompt_tokens=%d candidates_tokens=%d total_tokens=%d",
                action,
                budget.calls_made,
                budget.max_calls,
                budget.cache_hits,
                budget.fallback_count,
                budget.prompt_tokens,
                budget.candidates_tokens,
                budget.total_tokens,
            )

        if stats["processed"] == 0 and stats["errors"] > 0:
            raise RuntimeError(f"All {stats['errors']} AI evaluations failed.")

        return stats
