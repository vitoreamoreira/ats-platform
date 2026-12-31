from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import requests

from ats_platform.core.config import get_logger
from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import JobRecord, JobStatus, PipelineStage
from ats_platform.scrapers.resilient_extractor import safe_http_get

logger = get_logger("ats_platform.sweeper")

_CLOSED_POSTING_RE = re.compile(
    r"\b(?:no longer accepting applications|this job has expired|"
    r"job is no longer available|position has been filled|"
    r"this posting has closed|vaga expirada|candidaturas encerradas)\b",
    re.IGNORECASE,
)


def _probe_job_url(job: JobRecord, timeout: float = 10.0) -> tuple[str, bool, str]:
    """Return `(job_id, is_expired, reason)` for a given JobRecord URL."""
    url = job.url.strip()
    if not url.lower().startswith(("http://", "https://")):
        return job.id, False, ""

    try:
        resp = safe_http_get(url, timeout=timeout, max_bytes=65536)
        if resp.status_code in (404, 410):
            return job.id, True, f"Expired Sweeper: HTTP {resp.status_code} Not Found/Gone."
        if resp.status_code == 200 and resp.text:
            snippet = resp.text[:15000]
            match = _CLOSED_POSTING_RE.search(snippet)
            if match:
                return (
                    job.id,
                    True,
                    f"Expired Sweeper: Closed posting signal ('{match.group(0)}').",
                )
        return job.id, False, ""
    except (requests.RequestException, ValueError):
        return job.id, False, ""


def run_expired_sweeper(
    db: DatabaseManager,
    limit: int = 200,
    max_workers: int = 8,
    should_cancel: Callable[[], bool] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, int]:
    """Concurrently check active unapplied job URLs for HTTP 404/410 expiration."""
    candidates = db.get_active_jobs_for_sweeper(limit=limit)
    stats = {"checked": 0, "expired_archived": 0, "still_live": 0}
    total = len(candidates)
    if total == 0:
        return stats

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_probe_job_url, job): job for job in candidates}
        for future in as_completed(futures):
            if should_cancel and should_cancel():
                for pending_future in futures:
                    pending_future.cancel()
                break
            stats["checked"] += 1
            try:
                job_id, is_expired, reason = future.result()
            except Exception as exc:
                logger.warning("Expired sweeper probe failed unexpectedly: %s", exc)
                stats["still_live"] += 1
                continue
            if is_expired:
                db.update_job(
                    job_id,
                    {
                        "status": JobStatus.REJECTED,
                        "archived": True,
                        "pipeline_stage": PipelineStage.ARCHIVED,
                        "rejection_reason": reason,
                    },
                )
                stats["expired_archived"] += 1
            else:
                stats["still_live"] += 1

            if on_progress and (stats["checked"] % 10 == 0 or stats["checked"] == total):
                on_progress(
                    {
                        "checked": stats["checked"],
                        "total": total,
                        "expired_archived": stats["expired_archived"],
                    }
                )

    return stats
