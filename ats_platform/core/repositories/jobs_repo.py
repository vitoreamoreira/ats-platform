from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Sequence
from typing import Any, Final

from ats_platform.core.config import load_candidate_profile, load_evaluation_criteria
from ats_platform.core.repositories.connection import (
    SQLiteConnectionFactory,
    escape_like_pattern,
    row_get_bool,
    row_get_int,
    row_to_dict,
    safe_json_loads_list,
    utc_now_str,
)
from ats_platform.core.schemas import (
    DashboardKPIs,
    JobRecord,
    JobStatus,
    PaginatedJobsResponse,
    PipelineStage,
    WorkModality,
)
from ats_platform.core.text_cleaner import (
    compute_job_fingerprint,
    compute_location_tier,
    generate_job_id,
    normalize_publication_date,
    normalize_url,
)

JSON_LIST_COLUMNS: Final[tuple[str, ...]] = (
    "sources",
    "matched_skills",
    "missing_skills",
    "mandatory_languages",
    "strengths",
    "weaknesses",
    "red_flags",
    "core_responsibilities",
)

BOOL_COLUMNS: Final[tuple[str, ...]] = (
    "archived",
    "incomplete_description",
    "evaluated_by_llm",
    "evaluated_by_cloud",
    "salary_disclosed",
    "is_entry_level_or_trainee",
)

FTS_SANITIZE_RE: Final[re.Pattern[str]] = re.compile(r"[^\w\s+#.-]+", re.UNICODE)

ALLOWED_SORT_CLAUSES: Final[dict[str, str]] = {
    "date_desc": "j.publication_date DESC, j.compatibility_score DESC, j.discovered_at DESC",
    "newest": "j.publication_date DESC, j.compatibility_score DESC, j.discovered_at DESC",
    "compatibility_desc": "j.compatibility_score DESC, j.strategic_score DESC, j.publication_date DESC",
    "score": "j.compatibility_score DESC, j.strategic_score DESC, j.publication_date DESC",
    "strategic_desc": "j.strategic_score DESC, j.compatibility_score DESC, j.publication_date DESC",
    "strategic": "j.strategic_score DESC, j.compatibility_score DESC, j.publication_date DESC",
    "semantic_desc": "j.semantic_similarity DESC, j.compatibility_score DESC, j.publication_date DESC",
    "company": "LOWER(j.company) ASC, j.compatibility_score DESC",
}

_PROTECTED_STAGES: Final[frozenset[str]] = frozenset(
    {
        PipelineStage.SENT.value,
        PipelineStage.INTERVIEW.value,
        PipelineStage.OFFER.value,
    }
)

_PROTECTED_DEDUP_STAGES: Final[frozenset[str]] = _PROTECTED_STAGES | {
    PipelineStage.READY_TO_APPLY.value,
}

UPSERT_JOB_SQL: Final[str] = """
INSERT INTO jobs (
    id, fingerprint_hash, title, company, location, country, location_tier, url, source, sources,
    work_modality, role_archetype, status, pipeline_stage, archived, incomplete_description,
    compatibility_score, strategic_score, semantic_similarity, evaluated_by_llm, evaluated_by_cloud,
    ai_model, primary_stack, salary_disclosed, salary_range, salary_benchmark, detected_min_years,
    is_entry_level_or_trainee, matched_skills, missing_skills, mandatory_languages, strengths,
    weaknesses, red_flags, core_responsibilities, rejection_reason, ai_reasoning,
    cover_letter_company_hook, cover_letter_technical_bridge, interview_prep_guide,
    description, notes, cv_path, cover_letter_path, application_dir, applied_at,
    publication_date, discovered_at, updated_at
) VALUES (
    :id, :fingerprint_hash, :title, :company, :location, :country, :location_tier, :url, :source, :sources,
    :work_modality, :role_archetype, :status, :pipeline_stage, :archived, :incomplete_description,
    :compatibility_score, :strategic_score, :semantic_similarity, :evaluated_by_llm, :evaluated_by_cloud,
    :ai_model, :primary_stack, :salary_disclosed, :salary_range, :salary_benchmark, :detected_min_years,
    :is_entry_level_or_trainee, :matched_skills, :missing_skills, :mandatory_languages, :strengths,
    :weaknesses, :red_flags, :core_responsibilities, :rejection_reason, :ai_reasoning,
    :cover_letter_company_hook, :cover_letter_technical_bridge, :interview_prep_guide,
    :description, :notes, :cv_path, :cover_letter_path, :application_dir, :applied_at,
    :publication_date, :discovered_at, :updated_at
)
ON CONFLICT(id) DO UPDATE SET
    fingerprint_hash = excluded.fingerprint_hash,
    title = excluded.title,
    company = excluded.company,
    location = excluded.location,
    country = excluded.country,
    location_tier = excluded.location_tier,
    url = excluded.url,
    source = excluded.source,
    sources = excluded.sources,
    work_modality = excluded.work_modality,
    role_archetype = excluded.role_archetype,
    status = excluded.status,
    pipeline_stage = excluded.pipeline_stage,
    archived = excluded.archived,
    incomplete_description = excluded.incomplete_description,
    compatibility_score = excluded.compatibility_score,
    strategic_score = excluded.strategic_score,
    semantic_similarity = excluded.semantic_similarity,
    evaluated_by_llm = excluded.evaluated_by_llm,
    evaluated_by_cloud = excluded.evaluated_by_cloud,
    ai_model = excluded.ai_model,
    primary_stack = excluded.primary_stack,
    salary_disclosed = excluded.salary_disclosed,
    salary_range = excluded.salary_range,
    salary_benchmark = excluded.salary_benchmark,
    detected_min_years = excluded.detected_min_years,
    is_entry_level_or_trainee = excluded.is_entry_level_or_trainee,
    matched_skills = excluded.matched_skills,
    missing_skills = excluded.missing_skills,
    mandatory_languages = excluded.mandatory_languages,
    strengths = excluded.strengths,
    weaknesses = excluded.weaknesses,
    red_flags = excluded.red_flags,
    core_responsibilities = excluded.core_responsibilities,
    rejection_reason = excluded.rejection_reason,
    ai_reasoning = excluded.ai_reasoning,
    cover_letter_company_hook = excluded.cover_letter_company_hook,
    cover_letter_technical_bridge = excluded.cover_letter_technical_bridge,
    interview_prep_guide = excluded.interview_prep_guide,
    description = excluded.description,
    notes = excluded.notes,
    cv_path = excluded.cv_path,
    cover_letter_path = excluded.cover_letter_path,
    application_dir = excluded.application_dir,
    applied_at = excluded.applied_at,
    publication_date = excluded.publication_date,
    updated_at = excluded.updated_at;
"""


def row_to_job_record(row: sqlite3.Row) -> JobRecord:
    """Deserialize a SQLite row into a validated JobRecord instance."""
    data = row_to_dict(row)
    for col in JSON_LIST_COLUMNS:
        data[col] = safe_json_loads_list(data.get(col))
    for bool_col in BOOL_COLUMNS:
        data[bool_col] = row_get_bool(row, bool_col, False)
    return JobRecord.model_validate(data)


def job_to_db_params(job: JobRecord) -> dict[str, Any]:
    """Serialize a JobRecord into normalized SQLite named parameters."""
    job.resolve_lifecycle_state()
    if not job.fingerprint_hash:
        job.fingerprint_hash = compute_job_fingerprint(
            job.company, job.title, job.country, job.location
        )
    if job.source and job.source not in job.sources:
        job.sources = [job.source, *[s for s in job.sources if s != job.source]]
    if not job.updated_at:
        job.updated_at = utc_now_str()
    job.publication_date = normalize_publication_date(
        job.publication_date or job.discovered_at,
        fallback_updated_at=job.updated_at,
    )

    return {
        "id": job.id,
        "fingerprint_hash": job.fingerprint_hash,
        "title": job.title,
        "company": job.company,
        "location": job.location,
        "country": job.country,
        "location_tier": compute_location_tier(job.country, job.location),
        "url": job.url,
        "source": job.source,
        "sources": json.dumps(job.sources, ensure_ascii=False),
        "work_modality": job.work_modality.value,
        "role_archetype": job.role_archetype.value,
        "status": job.status.value,
        "pipeline_stage": job.pipeline_stage.value,
        "archived": 1 if job.archived else 0,
        "incomplete_description": 1 if job.incomplete_description else 0,
        "compatibility_score": job.compatibility_score,
        "strategic_score": job.strategic_score,
        "semantic_similarity": job.semantic_similarity,
        "evaluated_by_llm": 1 if job.evaluated_by_llm else 0,
        "evaluated_by_cloud": 1 if job.evaluated_by_cloud else 0,
        "ai_model": job.ai_model,
        "primary_stack": job.primary_stack,
        "salary_disclosed": 1 if job.salary_disclosed else 0,
        "salary_range": job.salary_range,
        "salary_benchmark": job.salary_benchmark,
        "detected_min_years": job.detected_min_years,
        "is_entry_level_or_trainee": 1 if job.is_entry_level_or_trainee else 0,
        "matched_skills": json.dumps(job.matched_skills, ensure_ascii=False),
        "missing_skills": json.dumps(job.missing_skills, ensure_ascii=False),
        "mandatory_languages": json.dumps(job.mandatory_languages, ensure_ascii=False),
        "strengths": json.dumps(job.strengths, ensure_ascii=False),
        "weaknesses": json.dumps(job.weaknesses, ensure_ascii=False),
        "red_flags": json.dumps(job.red_flags, ensure_ascii=False),
        "core_responsibilities": json.dumps(job.core_responsibilities, ensure_ascii=False),
        "rejection_reason": job.rejection_reason,
        "ai_reasoning": job.ai_reasoning,
        "cover_letter_company_hook": job.cover_letter_company_hook,
        "cover_letter_technical_bridge": job.cover_letter_technical_bridge,
        "interview_prep_guide": job.interview_prep_guide,
        "description": job.description,
        "notes": job.notes,
        "cv_path": job.cv_path,
        "cover_letter_path": job.cover_letter_path,
        "application_dir": job.application_dir,
        "applied_at": job.applied_at,
        "publication_date": job.publication_date,
        "discovered_at": job.discovered_at,
        "updated_at": job.updated_at,
    }


def _survivor_rank(rec: JobRecord) -> tuple[int, int, int, int, int]:
    stage_prio = (
        2
        if rec.pipeline_stage.value in _PROTECTED_STAGES
        else (1 if rec.pipeline_stage.value == PipelineStage.READY_TO_APPLY.value else 0)
    )
    return (
        stage_prio,
        1 if rec.status == JobStatus.APPROVED else 0,
        1 if rec.evaluated_by_llm else 0,
        rec.compatibility_score,
        len(rec.description),
    )


def _merge_duplicate_cluster(records: list[JobRecord]) -> tuple[JobRecord, list[JobRecord]]:
    sorted_records = sorted(records, key=_survivor_rank, reverse=True)
    survivor = sorted_records[0]
    losers = sorted_records[1:]

    merged_sources: list[str] = []
    for src in [survivor.source, *survivor.sources]:
        if src and src not in merged_sources:
            merged_sources.append(src)

    for loser in losers:
        if (
            loser.pipeline_stage.value in _PROTECTED_DEDUP_STAGES
            and survivor.pipeline_stage.value not in _PROTECTED_DEDUP_STAGES
        ):
            survivor.pipeline_stage = loser.pipeline_stage
            survivor.status = loser.status
            survivor.archived = loser.archived
        for src in [loser.source, *loser.sources]:
            if src and src not in merged_sources:
                merged_sources.append(src)
        if not survivor.notes and loser.notes:
            survivor.notes = loser.notes
        if not survivor.cv_path and loser.cv_path:
            survivor.cv_path = loser.cv_path
        if not survivor.cover_letter_path and loser.cover_letter_path:
            survivor.cover_letter_path = loser.cover_letter_path
        if not survivor.application_dir and loser.application_dir:
            survivor.application_dir = loser.application_dir
        if not survivor.applied_at and loser.applied_at:
            survivor.applied_at = loser.applied_at
        if not survivor.interview_prep_guide and loser.interview_prep_guide:
            survivor.interview_prep_guide = loser.interview_prep_guide
        if len(loser.description) > len(survivor.description):
            survivor.description = loser.description

    survivor.sources = merged_sources
    survivor.updated_at = utc_now_str()
    return survivor, losers


class JobsRepository:
    """Repository handling job CRUD, deduplication, FTS5 search, expiry, and score recalibration."""

    def __init__(self, conn_factory: SQLiteConnectionFactory) -> None:
        self._conn_factory = conn_factory

    def get_by_id(self, job_id: str) -> JobRecord | None:
        with self._conn_factory.read_connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ? LIMIT 1", (job_id,)).fetchone()
            return row_to_job_record(row) if row else None

    def get_by_fingerprint(self, fingerprint_hash: str) -> JobRecord | None:
        if not fingerprint_hash:
            return None
        with self._conn_factory.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE fingerprint_hash = ? LIMIT 1",
                (fingerprint_hash,),
            ).fetchone()
            return row_to_job_record(row) if row else None

    def get_by_url(self, url: str) -> JobRecord | None:
        norm = normalize_url(url)
        if not norm:
            return None
        with self._conn_factory.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE url = ? OR url = ? LIMIT 1",
                (url, norm),
            ).fetchone()
            return row_to_job_record(row) if row else None

    def upsert(self, job: JobRecord, deduplicate: bool = True) -> tuple[JobRecord, bool]:
        """
        Insert or update a JobRecord with dual-layer deduplication (URL + fingerprint_hash).
        Returns (persisted_record, is_new_record).
        """
        job.url = normalize_url(job.url) or job.url
        if not job.fingerprint_hash:
            job.fingerprint_hash = compute_job_fingerprint(
                job.company, job.title, job.country, job.location
            )
        if not job.id:
            job.id = generate_job_id(job.url, job.fingerprint_hash)

        with self._conn_factory.transaction() as conn:
            existing: JobRecord | None = None
            if deduplicate:
                url_param: str | None = job.url if job.url else None
                fp_param: str | None = job.fingerprint_hash if job.fingerprint_hash else None
                row = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE id = ? OR url = ? OR fingerprint_hash = ?
                    ORDER BY CASE
                        WHEN id = ? THEN 0
                        WHEN url = ? THEN 1
                        ELSE 2
                    END
                    LIMIT 1
                    """,
                    (job.id, url_param, fp_param, job.id, url_param),
                ).fetchone()
                if row is not None:
                    existing = row_to_job_record(row)

            if existing is not None:
                merged_sources = list(existing.sources)
                for src in [existing.source, job.source, *job.sources]:
                    if src and src not in merged_sources:
                        merged_sources.append(src)

                job.id = existing.id
                job.sources = merged_sources
                if existing.discovered_at:
                    job.discovered_at = existing.discovered_at
                if existing.publication_date:
                    job.publication_date = existing.publication_date
                if existing.notes and not job.notes:
                    job.notes = existing.notes
                if existing.cv_path and not job.cv_path:
                    job.cv_path = existing.cv_path
                if existing.cover_letter_path and not job.cover_letter_path:
                    job.cover_letter_path = existing.cover_letter_path
                if existing.application_dir and not job.application_dir:
                    job.application_dir = existing.application_dir
                if existing.applied_at and not job.applied_at:
                    job.applied_at = existing.applied_at
                if existing.interview_prep_guide and not job.interview_prep_guide:
                    job.interview_prep_guide = existing.interview_prep_guide
                if len(existing.description) > len(job.description):
                    job.description = existing.description

                # Preserve existing LLM evaluations when a re-scrape produces heuristic-only scores
                if existing.evaluated_by_llm and not job.evaluated_by_llm:
                    job.evaluated_by_llm = True
                    job.evaluated_by_cloud = existing.evaluated_by_cloud
                    job.ai_model = existing.ai_model
                    job.compatibility_score = existing.compatibility_score
                    job.strategic_score = existing.strategic_score
                    job.semantic_similarity = existing.semantic_similarity
                    job.primary_stack = existing.primary_stack
                    job.salary_disclosed = existing.salary_disclosed
                    job.salary_range = existing.salary_range
                    job.salary_benchmark = existing.salary_benchmark
                    job.detected_min_years = existing.detected_min_years
                    job.is_entry_level_or_trainee = existing.is_entry_level_or_trainee
                    job.matched_skills = list(existing.matched_skills)
                    job.missing_skills = list(existing.missing_skills)
                    job.mandatory_languages = list(existing.mandatory_languages)
                    job.strengths = list(existing.strengths)
                    job.weaknesses = list(existing.weaknesses)
                    job.red_flags = list(existing.red_flags)
                    job.core_responsibilities = list(existing.core_responsibilities)
                    job.ai_reasoning = existing.ai_reasoning
                    job.cover_letter_company_hook = existing.cover_letter_company_hook
                    job.cover_letter_technical_bridge = existing.cover_letter_technical_bridge
                    job.status = existing.status
                    job.rejection_reason = existing.rejection_reason
                    job.archived = existing.archived
                    job.pipeline_stage = existing.pipeline_stage
                    job.role_archetype = existing.role_archetype
                    if existing.work_modality != WorkModality.UNKNOWN:
                        job.work_modality = existing.work_modality

                # Preserve active user application stages across re-scrapes
                if existing.pipeline_stage in (
                    PipelineStage.SENT,
                    PipelineStage.INTERVIEW,
                    PipelineStage.OFFER,
                ):
                    job.pipeline_stage = existing.pipeline_stage
                    job.status = JobStatus.APPROVED
                    job.archived = False
                elif existing.pipeline_stage == PipelineStage.READY_TO_APPLY and (
                    job.pipeline_stage in (PipelineStage.TODO, PipelineStage.QUARANTINE)
                ):
                    job.pipeline_stage = PipelineStage.READY_TO_APPLY
                    job.archived = False

                is_new = False
            else:
                is_new = True

            job.updated_at = utc_now_str()
            params = job_to_db_params(job)
            conn.execute(UPSERT_JOB_SQL, params)
            return job, is_new

    def update(self, job_id: str, updates: dict[str, Any]) -> JobRecord | None:
        """Atomically patch mutable fields on a JobRecord and enforce lifecycle invariants."""
        with self._conn_factory.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ? LIMIT 1", (job_id,)).fetchone()
            if not row:
                return None
            record = row_to_job_record(row)
            merged_data = record.model_dump()
            for key, value in updates.items():
                if value is not None and key in merged_data:
                    merged_data[key] = value
            merged_data["updated_at"] = utc_now_str()
            updated = JobRecord.model_validate(merged_data).resolve_lifecycle_state()
            conn.execute(UPSERT_JOB_SQL, job_to_db_params(updated))
            return updated

    def transition_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        rejection_reason: str | None = None,
        archived: bool | None = None,
    ) -> JobRecord | None:
        """Transition a job's status while enforcing lifecycle state machine invariants."""
        updates: dict[str, Any] = {"status": status}
        if rejection_reason is not None:
            updates["rejection_reason"] = rejection_reason
        if archived is not None:
            updates["archived"] = archived
        return self.update(job_id, updates)

    def delete(self, job_id: str) -> bool:
        with self._conn_factory.transaction() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0

    def deduplicate_fingerprints(self) -> int:
        """
        Merge duplicate rows sharing the same non-empty fingerprint_hash.
        Preserves active user pipeline stages (SENT, INTERVIEW, OFFER, READY_TO_APPLY),
        LLM evaluations, notes, PDF paths, and longest descriptions.
        Returns the number of duplicate rows removed.
        """
        removed_total = 0
        with self._conn_factory.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE fingerprint_hash IN (
                    SELECT fingerprint_hash FROM jobs
                    WHERE fingerprint_hash != ''
                    GROUP BY fingerprint_hash HAVING COUNT(*) > 1
                )
                """
            ).fetchall()
            clusters: dict[str, list[JobRecord]] = {}
            for row in rows:
                record = row_to_job_record(row)
                clusters.setdefault(record.fingerprint_hash, []).append(record)

            survivor_params: list[dict[str, Any]] = []
            all_loser_ids: list[tuple[str]] = []
            for records in clusters.values():
                if len(records) < 2:
                    continue
                survivor, losers = _merge_duplicate_cluster(records)
                survivor_params.append(job_to_db_params(survivor))
                all_loser_ids.extend((loser.id,) for loser in losers)

            if survivor_params:
                conn.executemany(UPSERT_JOB_SQL, survivor_params)
            if all_loser_ids:
                conn.executemany("DELETE FROM jobs WHERE id = ?", all_loser_ids)
                removed_total = len(all_loser_ids)

        return removed_total

    def get_pending_ai_count(self) -> int:
        sql = """
        SELECT COUNT(*) FROM jobs
        WHERE evaluated_by_llm = 0
          AND archived = 0
          AND incomplete_description = 0
          AND status != 'REJECTED'
        """
        with self._conn_factory.read_connection() as conn:
            row = conn.execute(sql).fetchone()
            return int(row[0]) if row else 0

    def get_pending_ai(
        self,
        limit: int = 50,
        include_rejected: bool = False,
    ) -> list[JobRecord]:
        safe_limit = max(1, int(limit))
        if include_rejected:
            sql = """
            SELECT * FROM jobs
            WHERE evaluated_by_llm = 0 AND incomplete_description = 0
            ORDER BY discovered_at DESC
            LIMIT ?
            """
        else:
            sql = """
            SELECT * FROM jobs
            WHERE evaluated_by_llm = 0
              AND archived = 0
              AND incomplete_description = 0
              AND status != 'REJECTED'
            ORDER BY compatibility_score DESC, discovered_at DESC
            LIMIT ?
            """
        with self._conn_factory.read_connection() as conn:
            rows = conn.execute(sql, (safe_limit,)).fetchall()
            return [row_to_job_record(r) for r in rows]

    def get_active_for_sweeper(self, limit: int = 250) -> list[JobRecord]:
        safe_limit = max(1, int(limit))
        sql = """
        SELECT * FROM jobs
        WHERE archived = 0
          AND status != 'REJECTED'
          AND pipeline_stage NOT IN ('SENT', 'INTERVIEW', 'OFFER')
          AND url LIKE 'http%'
        ORDER BY updated_at ASC
        LIMIT ?
        """
        with self._conn_factory.read_connection() as conn:
            rows = conn.execute(sql, (safe_limit,)).fetchall()
            return [row_to_job_record(r) for r in rows]

    def mark_expired(
        self,
        job_id: str,
        reason: str = "Expired Sweeper: Listing closed.",
    ) -> JobRecord | None:
        """Archive an expired posting unless it is in a protected application stage."""
        with self._conn_factory.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ? LIMIT 1", (job_id,)).fetchone()
            if row is None:
                return None
            record = row_to_job_record(row)
            if record.pipeline_stage.value in _PROTECTED_STAGES:
                return record
            record.status = JobStatus.REJECTED
            record.archived = True
            record.pipeline_stage = PipelineStage.ARCHIVED
            record.rejection_reason = reason
            record.updated_at = utc_now_str()
            record.resolve_lifecycle_state()
            conn.execute(UPSERT_JOB_SQL, job_to_db_params(record))
            return record

    def mark_expired_batch(self, expirations: Sequence[tuple[str, str]]) -> int:
        """Batch-archive expired postings while protecting SENT, INTERVIEW, and OFFER rows."""
        if not expirations:
            return 0
        now_str = utc_now_str()
        params = [(reason, now_str, job_id) for job_id, reason in expirations if job_id]
        if not params:
            return 0
        sql = """
        UPDATE jobs
        SET status = 'REJECTED',
            archived = 1,
            pipeline_stage = 'ARCHIVED',
            rejection_reason = ?,
            updated_at = ?
        WHERE id = ?
          AND pipeline_stage NOT IN ('SENT', 'INTERVIEW', 'OFFER')
        """
        with self._conn_factory.transaction() as conn:
            cur = conn.executemany(sql, params)
            return max(0, cur.rowcount)

    def recalibrate_all_scores(
        self,
        demo_mode: bool = False,
        pre_hook: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """
        Recalculate compatibility_score and strategic_score across all jobs in SQLite
        using the calibrated deductive scoring engine (cap 92 LLM / 78 heuristic-only).
        Preserves user lifecycle stages (SENT, INTERVIEW, OFFER, ARCHIVED, REJECTED).
        """
        from ats_platform.ai.scoring_engine import compute_deterministic_scores
        from ats_platform.ai.semantic_matcher import compute_semantic_match_batch
        from ats_platform.domain.rules import evaluate_domain_gates

        if pre_hook is not None:
            pre_hook()
        profile = load_candidate_profile(demo_mode=demo_mode)
        criteria = load_evaluation_criteria(demo_mode=demo_mode)
        max_years = float(criteria.get("max_experience_years", 3.0))

        updated_rows: list[tuple[int, int, float, str, str, str, str]] = []
        with self._conn_factory.transaction() as conn:
            rows = conn.execute("SELECT * FROM jobs").fetchall()
            jobs = [row_to_job_record(r) for r in rows]

            active_indices = [
                i
                for i, j in enumerate(jobs)
                if (j.semantic_similarity <= 0.0 or j.semantic_similarity >= 0.999)
                and j.status != JobStatus.REJECTED
            ]
            rejected_indices = [
                i
                for i, j in enumerate(jobs)
                if (j.semantic_similarity <= 0.0 or j.semantic_similarity >= 0.999)
                and j.status == JobStatus.REJECTED
            ]

            if active_indices:
                active_res = compute_semantic_match_batch(
                    [(jobs[i].title, jobs[i].description) for i in active_indices],
                    use_embeddings=True,
                )
                for idx, (sem_val, _) in zip(active_indices, active_res, strict=True):
                    jobs[idx].semantic_similarity = sem_val

            if rejected_indices:
                rej_res = compute_semantic_match_batch(
                    [(jobs[i].title, jobs[i].description) for i in rejected_indices],
                    use_embeddings=False,
                )
                for idx, (sem_val, _) in zip(rejected_indices, rej_res, strict=True):
                    jobs[idx].semantic_similarity = sem_val

            for job in jobs:
                sem = job.semantic_similarity
                gate_eval = evaluate_domain_gates(
                    job,
                    max_experience_years=max_years,
                    extracted_languages=job.mandatory_languages or None,
                    detected_min_years=job.detected_min_years or None,
                    is_entry_level=job.is_entry_level_or_trainee,
                )
                if job.status == JobStatus.APPROVED and not gate_eval.passed:
                    gate_eval.passed = True

                scoring = compute_deterministic_scores(
                    job=job,
                    profile=profile,
                    criteria=criteria,
                    extraction=None,
                    semantic_similarity=sem,
                    gate_eval=gate_eval,
                    evaluated_by_llm=job.evaluated_by_llm,
                )

                updated_rows.append(
                    (
                        scoring.compatibility_score,
                        scoring.strategic_score,
                        round(sem, 4),
                        json.dumps(scoring.matched_skills, ensure_ascii=False),
                        json.dumps(scoring.missing_skills, ensure_ascii=False),
                        gate_eval.role_archetype.value,
                        job.id,
                    )
                )

            if updated_rows:
                conn.executemany(
                    """
                    UPDATE jobs SET
                        compatibility_score = ?,
                        strategic_score = ?,
                        semantic_similarity = ?,
                        matched_skills = ?,
                        missing_skills = ?,
                        role_archetype = ?
                    WHERE id = ?
                    """,
                    updated_rows,
                )

            dist = conn.execute(
                """
                SELECT
                    COUNT(*) AS approved_count,
                    COALESCE(MAX(compatibility_score), 0) AS max_score,
                    COALESCE(ROUND(AVG(compatibility_score), 2), 0.0) AS avg_score,
                    SUM(CASE WHEN compatibility_score BETWEEN 85 AND 92 THEN 1 ELSE 0 END) AS b_85_92,
                    SUM(CASE WHEN compatibility_score BETWEEN 75 AND 84 THEN 1 ELSE 0 END) AS b_75_84,
                    SUM(CASE WHEN compatibility_score BETWEEN 65 AND 74 THEN 1 ELSE 0 END) AS b_65_74,
                    SUM(CASE WHEN compatibility_score BETWEEN 50 AND 64 THEN 1 ELSE 0 END) AS b_50_64,
                    SUM(CASE WHEN compatibility_score < 50 THEN 1 ELSE 0 END) AS b_lt_50
                FROM jobs
                WHERE status = 'APPROVED'
                """
            ).fetchone()

        return {
            "recalibrated_total": len(updated_rows),
            "approved_count": row_get_int(dist, "approved_count") if dist else 0,
            "max_score": row_get_int(dist, "max_score") if dist else 0,
            "avg_score": float(dist["avg_score"] or 0.0) if dist else 0.0,
            "bracket_85_92": row_get_int(dist, "b_85_92") if dist else 0,
            "bracket_75_84": row_get_int(dist, "b_75_84") if dist else 0,
            "bracket_65_74": row_get_int(dist, "b_65_74") if dist else 0,
            "bracket_50_64": row_get_int(dist, "b_50_64") if dist else 0,
            "bracket_lt_50": row_get_int(dist, "b_lt_50") if dist else 0,
        }

    def split_search_tokens(self, raw_search: str) -> tuple[str, list[str]]:
        """
        Split search text into:
        - `fts_query`: safe FTS5 prefix query for standard alphanumeric tokens
        - `special_tokens`: tokens containing '#', '+', or '.' (e.g. 'c#', 'c++', '.net')
          which SQLite's unicode61 tokenizer would otherwise truncate or strip.
        """
        cleaned = FTS_SANITIZE_RE.sub(" ", raw_search).strip()
        raw_tokens = [tok for tok in cleaned.split() if len(tok) >= 1]
        fts_tokens: list[str] = []
        special_tokens: list[str] = []
        for tok in raw_tokens:
            if any(ch in tok for ch in ("#", "+", ".")):
                special_tokens.append(tok.lower())
            else:
                fts_tokens.append(f'"{tok}"*')
        return " AND ".join(fts_tokens), special_tokens

    def resolve_sort_clause(self, sort_by: str, *, strict: bool = False) -> str:
        """Resolve a dynamic ORDER BY clause from the static whitelist."""
        key = sort_by.strip().lower()
        clause = ALLOWED_SORT_CLAUSES.get(key)
        if clause is None:
            if strict:
                raise ValueError(f"Unsupported sort_by key: '{sort_by}'.")
            return ALLOWED_SORT_CLAUSES["date_desc"]
        return clause

    def query_paginated(
        self,
        tab: str = "ALL_ACTIVE",
        search: str = "",
        min_score: int = 0,
        modality: str = "",
        region: str = "",
        archetype: str = "",
        ai_status: str = "",
        country: str = "",
        source: str = "",
        sort_by: str = "date_desc",
        page: int = 1,
        page_size: int = 25,
        include_kpis: bool = False,
        kpis_loader: Callable[[sqlite3.Connection], DashboardKPIs] | None = None,
    ) -> PaginatedJobsResponse:
        page = max(1, page)
        page_size = max(1, min(100, page_size))

        where_clauses: list[str] = []
        params: list[Any] = []
        join_sql = ""

        tab_norm = tab.strip().lower()
        if tab_norm in ("active", "all_active"):
            where_clauses.append(
                "j.status = 'APPROVED' AND j.archived = 0 AND j.pipeline_stage != 'QUARANTINE'"
            )
        elif tab_norm == "todo":
            where_clauses.append(
                "j.status = 'APPROVED' AND j.archived = 0 AND j.pipeline_stage = 'TODO'"
            )
        elif tab_norm == "high_match":
            where_clauses.append(
                "j.status = 'APPROVED' AND j.archived = 0 AND j.compatibility_score >= 70"
            )
        elif tab_norm in ("ready", "ready_to_apply"):
            where_clauses.append("j.pipeline_stage = 'READY_TO_APPLY' AND j.archived = 0")
        elif tab_norm == "sent":
            where_clauses.append("j.pipeline_stage IN ('SENT', 'INTERVIEW', 'OFFER')")
        elif tab_norm == "interview":
            where_clauses.append("j.pipeline_stage = 'INTERVIEW'")
        elif tab_norm == "offer":
            where_clauses.append("j.pipeline_stage = 'OFFER'")
        elif tab_norm == "quarantine":
            where_clauses.append("j.pipeline_stage = 'QUARANTINE' AND j.archived = 0")
        elif tab_norm == "archived":
            where_clauses.append("j.archived = 1")
        elif tab_norm == "rejected":
            where_clauses.append("j.status = 'REJECTED'")
        elif tab_norm == "pending":
            where_clauses.append("j.status = 'PENDING' AND j.archived = 0")

        if min_score > 0:
            where_clauses.append("j.compatibility_score >= ?")
            params.append(min_score)

        if modality and modality.upper() != "ALL":
            where_clauses.append("j.work_modality = ?")
            params.append(modality.upper())

        reg_norm = region.strip().upper()
        if reg_norm == "PT_NORTH":
            where_clauses.append("j.location_tier = 'PT_NORTH'")
        elif reg_norm == "PT_REMOTE":
            where_clauses.append(
                "(j.location_tier = 'PT_REMOTE' OR (LOWER(j.country) LIKE '%portugal%' AND j.work_modality = 'REMOTE'))"
            )
        elif reg_norm == "EUROPE":
            where_clauses.append("j.location_tier IN ('EUROPE', 'EU_REMOTE')")

        arch_norm = archetype.strip().upper()
        if arch_norm and arch_norm != "ALL":
            where_clauses.append("j.role_archetype = ?")
            params.append(arch_norm)

        ai_norm = ai_status.strip().upper()
        if ai_norm == "EVALUATED":
            where_clauses.append("j.evaluated_by_llm = 1")
        elif ai_norm == "PENDING":
            where_clauses.append("j.evaluated_by_llm = 0")

        if country and country.lower() != "all":
            where_clauses.append("LOWER(j.country) LIKE ? ESCAPE '\\'")
            params.append(f"%{escape_like_pattern(country.strip().lower())}%")

        if source and source.lower() != "all":
            where_clauses.append(
                "(LOWER(j.source) LIKE ? ESCAPE '\\' OR LOWER(j.sources) LIKE ? ESCAPE '\\')"
            )
            s_pat = f"%{escape_like_pattern(source.strip().lower())}%"
            params.extend([s_pat, s_pat])

        fts_query, special_tokens = self.split_search_tokens(search) if search.strip() else ("", [])
        if fts_query:
            join_sql = "INNER JOIN jobs_fts f ON j.rowid = f.rowid"
            where_clauses.append("jobs_fts MATCH ?")
            params.append(fts_query)
        for tok in special_tokens:
            pat = f"%{escape_like_pattern(tok)}%"
            where_clauses.append(
                "(LOWER(j.title) LIKE ? ESCAPE '\\' OR LOWER(j.primary_stack) LIKE ? ESCAPE '\\' "
                "OR LOWER(j.matched_skills) LIKE ? ESCAPE '\\' "
                "OR LOWER(j.description) LIKE ? ESCAPE '\\')"
            )
            params.extend([pat, pat, pat, pat])

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        order_sql = self.resolve_sort_clause(sort_by)

        count_sql = f"SELECT COUNT(*) FROM jobs j {join_sql} {where_sql}"
        offset = (page - 1) * page_size
        data_sql = f"""
        SELECT j.* FROM jobs j
        {join_sql}
        {where_sql}
        ORDER BY {order_sql}
        LIMIT ? OFFSET ?
        """

        kpis: DashboardKPIs | None = None
        with self._conn_factory.read_connection() as conn:
            total = int(conn.execute(count_sql, params).fetchone()[0])
            rows = conn.execute(data_sql, [*params, page_size, offset]).fetchall()
            if include_kpis and kpis_loader is not None:
                kpis = kpis_loader(conn)

        items: list[dict[str, Any]] = []
        for row in rows:
            rec = row_to_job_record(row)
            d = rec.model_dump()
            desc = str(d.pop("description", "") or "")
            d.pop("interview_prep_guide", None)
            d["description_preview"] = (desc[:350] + "...") if len(desc) > 350 else desc
            items.append(d)

        total_pages = max(1, (total + page_size - 1) // page_size)
        return PaginatedJobsResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            kpis=kpis,
        )
