from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Final, TypedDict

from ats_platform.core.repositories.connection import (
    SQLiteConnectionFactory,
    row_get_float,
    row_get_int,
    row_get_str,
    utc_now_str,
)
from ats_platform.core.repositories.jobs_repo import (
    UPSERT_JOB_SQL,
    job_to_db_params,
    row_to_job_record,
)
from ats_platform.core.schemas import DashboardKPIs, JobRecord, PipelineStage

_DEFAULT_APPLICATION_STAGES: Final[tuple[PipelineStage, ...]] = (
    PipelineStage.READY_TO_APPLY,
    PipelineStage.SENT,
    PipelineStage.INTERVIEW,
    PipelineStage.OFFER,
)

_PROTECTED_APPLICATION_STAGES: Final[frozenset[PipelineStage]] = frozenset(
    {
        PipelineStage.SENT,
        PipelineStage.INTERVIEW,
        PipelineStage.OFFER,
    }
)

_DASHBOARD_KPIS_SQL: Final[str] = """
SELECT
    COUNT(*) AS total_jobs,
    SUM(CASE WHEN status = 'APPROVED' AND archived = 0 AND pipeline_stage != 'QUARANTINE' THEN 1 ELSE 0 END) AS approved_active,
    SUM(CASE WHEN status = 'APPROVED' AND archived = 0 AND pipeline_stage = 'TODO' THEN 1 ELSE 0 END) AS todo_count,
    SUM(CASE WHEN status = 'APPROVED' AND archived = 0 AND compatibility_score >= 70 THEN 1 ELSE 0 END) AS high_match_count,
    SUM(CASE WHEN pipeline_stage = 'READY_TO_APPLY' AND archived = 0 THEN 1 ELSE 0 END) AS ready_to_apply_count,
    SUM(CASE WHEN pipeline_stage = 'SENT' THEN 1 ELSE 0 END) AS sent_count,
    SUM(CASE WHEN pipeline_stage = 'INTERVIEW' THEN 1 ELSE 0 END) AS interview_count,
    SUM(CASE WHEN pipeline_stage = 'OFFER' THEN 1 ELSE 0 END) AS offer_count,
    SUM(CASE WHEN pipeline_stage = 'QUARANTINE' AND archived = 0 THEN 1 ELSE 0 END) AS quarantine_count,
    SUM(CASE WHEN archived = 1 THEN 1 ELSE 0 END) AS archived_count,
    SUM(CASE WHEN status = 'REJECTED' THEN 1 ELSE 0 END) AS rejected_count,
    SUM(CASE WHEN evaluated_by_llm = 0 AND status != 'REJECTED' AND archived = 0 AND incomplete_description = 0 THEN 1 ELSE 0 END) AS pending_ai_count,
    SUM(CASE WHEN evaluated_by_llm = 1 THEN 1 ELSE 0 END) AS evaluated_llm_count,
    COALESCE(AVG(CASE WHEN status = 'APPROVED' AND archived = 0 THEN compatibility_score END), 0.0) AS avg_compatibility_score
FROM jobs
"""

_FUNNEL_SUMMARY_SQL: Final[str] = """
SELECT
    SUM(CASE WHEN pipeline_stage IN ('READY_TO_APPLY', 'SENT', 'INTERVIEW', 'OFFER') THEN 1 ELSE 0 END) AS total_tracked_applications,
    SUM(CASE WHEN cv_path != '' OR cover_letter_path != '' THEN 1 ELSE 0 END) AS artifacts_generated_count,
    SUM(CASE WHEN pipeline_stage = 'READY_TO_APPLY' AND archived = 0 THEN 1 ELSE 0 END) AS ready_to_apply_count,
    SUM(CASE WHEN pipeline_stage = 'SENT' THEN 1 ELSE 0 END) AS sent_count,
    SUM(CASE WHEN pipeline_stage = 'INTERVIEW' THEN 1 ELSE 0 END) AS interview_count,
    SUM(CASE WHEN pipeline_stage = 'OFFER' THEN 1 ELSE 0 END) AS offer_count,
    SUM(CASE WHEN rejection_reason = 'Rejected by employer after application.' THEN 1 ELSE 0 END) AS employer_rejected_count
FROM jobs
"""


class ApplicationFunnelStats(TypedDict):
    """Aggregated application artifact and conversion funnel analytics."""

    total_tracked_applications: int
    artifacts_generated_count: int
    ready_to_apply_count: int
    sent_count: int
    interview_count: int
    offer_count: int
    employer_rejected_count: int
    interview_conversion_rate: float
    offer_conversion_rate: float
    by_archetype: dict[str, int]
    by_modality: dict[str, int]


class ApplicationsRepository:
    """Repository handling tailored application artifacts, lifecycle stages, and KPI analytics."""

    def __init__(self, conn_factory: SQLiteConnectionFactory) -> None:
        self._conn_factory = conn_factory

    def _compute_dashboard_kpis(self, conn: sqlite3.Connection) -> DashboardKPIs:
        row = conn.execute(_DASHBOARD_KPIS_SQL).fetchone()
        if not row:
            return DashboardKPIs()
        return DashboardKPIs(
            total_jobs=row_get_int(row, "total_jobs"),
            approved_active=row_get_int(row, "approved_active"),
            todo_count=row_get_int(row, "todo_count"),
            high_match_count=row_get_int(row, "high_match_count"),
            ready_to_apply_count=row_get_int(row, "ready_to_apply_count"),
            sent_count=row_get_int(row, "sent_count"),
            interview_count=row_get_int(row, "interview_count"),
            offer_count=row_get_int(row, "offer_count"),
            quarantine_count=row_get_int(row, "quarantine_count"),
            archived_count=row_get_int(row, "archived_count"),
            rejected_count=row_get_int(row, "rejected_count"),
            pending_ai_count=row_get_int(row, "pending_ai_count"),
            evaluated_llm_count=row_get_int(row, "evaluated_llm_count"),
            avg_compatibility_score=round(row_get_float(row, "avg_compatibility_score"), 1),
        )

    def get_dashboard_kpis(self, conn: sqlite3.Connection | None = None) -> DashboardKPIs:
        """Compute single-pass aggregated dashboard KPI counters."""
        if conn is not None:
            return self._compute_dashboard_kpis(conn)
        with self._conn_factory.read_connection() as read_conn:
            return self._compute_dashboard_kpis(read_conn)

    def record_artifacts(
        self,
        job_id: str,
        *,
        cv_path: str = "",
        cover_letter_path: str = "",
        application_dir: str = "",
        interview_prep_guide: str | None = None,
    ) -> JobRecord | None:
        """Attach generated CV/cover letter artifact paths and promote TODO jobs to READY_TO_APPLY."""
        with self._conn_factory.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ? LIMIT 1", (job_id,)).fetchone()
            if row is None:
                return None
            record = row_to_job_record(row)
            if cv_path:
                record.cv_path = cv_path
            if cover_letter_path:
                record.cover_letter_path = cover_letter_path
            if application_dir:
                record.application_dir = application_dir
            if interview_prep_guide is not None:
                record.interview_prep_guide = interview_prep_guide
            if (
                (cv_path or cover_letter_path)
                and record.pipeline_stage == PipelineStage.TODO
                and record.pipeline_stage not in _PROTECTED_APPLICATION_STAGES
            ):
                record.pipeline_stage = PipelineStage.READY_TO_APPLY
            record.updated_at = utc_now_str()
            record.resolve_lifecycle_state()
            conn.execute(UPSERT_JOB_SQL, job_to_db_params(record))
            return record

    def clear_artifacts(self, job_id: str) -> JobRecord | None:
        """Clear stored application artifact paths and revert READY_TO_APPLY jobs to TODO."""
        with self._conn_factory.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ? LIMIT 1", (job_id,)).fetchone()
            if row is None:
                return None
            record = row_to_job_record(row)
            record.cv_path = ""
            record.cover_letter_path = ""
            record.application_dir = ""
            if record.pipeline_stage == PipelineStage.READY_TO_APPLY:
                record.pipeline_stage = PipelineStage.TODO
            record.updated_at = utc_now_str()
            record.resolve_lifecycle_state()
            conn.execute(UPSERT_JOB_SQL, job_to_db_params(record))
            return record

    def transition_stage(
        self,
        job_id: str,
        stage: PipelineStage,
        *,
        notes: str | None = None,
        applied_at: str | None = None,
        rejection_reason: str | None = None,
    ) -> JobRecord | None:
        """Transition a job's pipeline stage while enforcing canonical lifecycle invariants."""
        with self._conn_factory.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ? LIMIT 1", (job_id,)).fetchone()
            if row is None:
                return None
            record = row_to_job_record(row)
            record.pipeline_stage = stage
            if notes is not None:
                record.notes = notes
            if applied_at is not None:
                record.applied_at = applied_at
            if rejection_reason is not None:
                record.rejection_reason = rejection_reason
            record.updated_at = utc_now_str()
            record.resolve_lifecycle_state()
            conn.execute(UPSERT_JOB_SQL, job_to_db_params(record))
            return record

    def list_applications(
        self,
        stages: Sequence[PipelineStage] | None = None,
        limit: int = 100,
    ) -> list[JobRecord]:
        """List tracked applications filtered by pipeline stage, ordered by latest update."""
        active_stages = _DEFAULT_APPLICATION_STAGES if stages is None else tuple(stages)
        if not active_stages:
            return []
        safe_limit = max(1, int(limit))
        placeholders = ", ".join("?" for _ in active_stages)
        sql = f"""
        SELECT * FROM jobs
        WHERE pipeline_stage IN ({placeholders})
        ORDER BY updated_at DESC
        LIMIT ?
        """
        params: list[object] = [stage.value for stage in active_stages]
        params.append(safe_limit)
        with self._conn_factory.read_connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [row_to_job_record(r) for r in rows]

    def get_funnel_analytics(self) -> ApplicationFunnelStats:
        """Compute application funnel counts, conversion rates, and archetype/modality breakdowns."""
        with self._conn_factory.read_connection() as conn:
            summary = conn.execute(_FUNNEL_SUMMARY_SQL).fetchone()
            arch_rows = conn.execute(
                """
                SELECT role_archetype, COUNT(*) AS cnt
                FROM jobs
                WHERE pipeline_stage IN ('READY_TO_APPLY', 'SENT', 'INTERVIEW', 'OFFER')
                GROUP BY role_archetype
                """
            ).fetchall()
            mod_rows = conn.execute(
                """
                SELECT work_modality, COUNT(*) AS cnt
                FROM jobs
                WHERE pipeline_stage IN ('READY_TO_APPLY', 'SENT', 'INTERVIEW', 'OFFER')
                GROUP BY work_modality
                """
            ).fetchall()

        total_tracked = row_get_int(summary, "total_tracked_applications") if summary else 0
        artifacts_count = row_get_int(summary, "artifacts_generated_count") if summary else 0
        ready_count = row_get_int(summary, "ready_to_apply_count") if summary else 0
        sent_count = row_get_int(summary, "sent_count") if summary else 0
        interview_count = row_get_int(summary, "interview_count") if summary else 0
        offer_count = row_get_int(summary, "offer_count") if summary else 0
        employer_rejected_count = row_get_int(summary, "employer_rejected_count") if summary else 0

        submitted_total = sent_count + interview_count + offer_count + employer_rejected_count
        interview_total = interview_count + offer_count
        interview_rate = round(interview_total / submitted_total, 4) if submitted_total > 0 else 0.0
        offer_rate = round(offer_count / submitted_total, 4) if submitted_total > 0 else 0.0

        by_archetype = {row_get_str(r, "role_archetype"): row_get_int(r, "cnt") for r in arch_rows}
        by_modality = {row_get_str(r, "work_modality"): row_get_int(r, "cnt") for r in mod_rows}

        return ApplicationFunnelStats(
            total_tracked_applications=total_tracked,
            artifacts_generated_count=artifacts_count,
            ready_to_apply_count=ready_count,
            sent_count=sent_count,
            interview_count=interview_count,
            offer_count=offer_count,
            employer_rejected_count=employer_rejected_count,
            interview_conversion_rate=interview_rate,
            offer_conversion_rate=offer_rate,
            by_archetype=by_archetype,
            by_modality=by_modality,
        )
