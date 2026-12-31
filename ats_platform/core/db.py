from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ats_platform.core.config import (
    DB_PATH,
    LEGACY_DB_PATH,
    get_logger,
    load_candidate_profile,
    load_evaluation_criteria,
)
from ats_platform.core.schemas import (
    DashboardKPIs,
    JobRecord,
    JobStatus,
    PaginatedJobsResponse,
    PipelineStage,
    RoleArchetype,
    WorkModality,
)
from ats_platform.core.text_cleaner import (
    clean_description_boilerplate,
    compute_job_fingerprint,
    compute_location_tier,
    generate_job_id,
    normalize_publication_date,
    normalize_text,
    normalize_url,
)

logger = get_logger("ats_platform.db")

_JSON_LIST_COLUMNS: tuple[str, ...] = (
    "sources",
    "matched_skills",
    "missing_skills",
    "mandatory_languages",
    "strengths",
    "weaknesses",
    "red_flags",
    "core_responsibilities",
)

_FTS_SANITIZE_RE = re.compile(r"[^\w\s+#.-]+", re.UNICODE)


def _utc_now_str() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")


def _safe_json_loads_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, TypeError):
        pass
    return []


def _normalize_modality_str(raw: str | None) -> WorkModality:
    val = normalize_text(raw)
    if not val:
        return WorkModality.UNKNOWN
    # Retain Portuguese modality keywords for backward-compatible v1 migration and PT job boards.
    if "remote" in val or "remoto" in val or "teletrabalho" in val:
        if "hybrid" in val or "hibrido" in val:
            return WorkModality.HYBRID
        return WorkModality.REMOTE
    if "hybrid" in val or "hibrido" in val:
        return WorkModality.HYBRID
    if "on-site" in val or "onsite" in val or "presencial" in val:
        return WorkModality.ONSITE
    return WorkModality.UNKNOWN


def _clamp_score(value: Any) -> int:
    try:
        num = int(round(float(value)))
        return max(0, min(100, num))
    except (TypeError, ValueError):
        return 0


def _clamp_float(value: Any, low: float = 0.0, high: float = 1.0) -> float:
    try:
        num = float(value)
        return max(low, min(high, num))
    except (TypeError, ValueError):
        return low


def _row_to_job_record(row: sqlite3.Row) -> JobRecord:
    data: dict[str, Any] = dict(row)
    for col in _JSON_LIST_COLUMNS:
        data[col] = _safe_json_loads_list(data.get(col))
    for bool_col in (
        "archived",
        "incomplete_description",
        "evaluated_by_llm",
        "evaluated_by_cloud",
        "salary_disclosed",
        "is_entry_level_or_trainee",
    ):
        data[bool_col] = bool(data.get(bool_col, 0))
    return JobRecord.model_validate(data)


def _job_to_db_params(job: JobRecord) -> dict[str, Any]:
    job.resolve_lifecycle_state()
    if not job.fingerprint_hash:
        job.fingerprint_hash = compute_job_fingerprint(
            job.company, job.title, job.country, job.location
        )
    if job.source and job.source not in job.sources:
        job.sources = [job.source, *[s for s in job.sources if s != job.source]]
    if not job.updated_at:
        job.updated_at = _utc_now_str()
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


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    fingerprint_hash TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    company TEXT NOT NULL,
    location TEXT NOT NULL DEFAULT 'Remote',
    country TEXT NOT NULL DEFAULT 'Portugal',
    location_tier TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'Manual',
    sources TEXT NOT NULL DEFAULT '[]',
    work_modality TEXT NOT NULL DEFAULT 'UNKNOWN',
    role_archetype TEXT NOT NULL DEFAULT 'GENERAL_SOFTWARE_ENG',

    status TEXT NOT NULL DEFAULT 'PENDING',
    pipeline_stage TEXT NOT NULL DEFAULT 'TODO',
    archived INTEGER NOT NULL DEFAULT 0,
    incomplete_description INTEGER NOT NULL DEFAULT 0,

    compatibility_score INTEGER NOT NULL DEFAULT 0,
    strategic_score INTEGER NOT NULL DEFAULT 0,
    semantic_similarity REAL NOT NULL DEFAULT 0.0,
    evaluated_by_llm INTEGER NOT NULL DEFAULT 0,
    evaluated_by_cloud INTEGER NOT NULL DEFAULT 0,
    ai_model TEXT NOT NULL DEFAULT 'Deterministic Engine',

    primary_stack TEXT NOT NULL DEFAULT 'Software Engineering',
    salary_disclosed INTEGER NOT NULL DEFAULT 0,
    salary_range TEXT NOT NULL DEFAULT 'Undisclosed',
    salary_benchmark TEXT NOT NULL DEFAULT '',
    detected_min_years REAL NOT NULL DEFAULT 0.0,
    is_entry_level_or_trainee INTEGER NOT NULL DEFAULT 0,

    matched_skills TEXT NOT NULL DEFAULT '[]',
    missing_skills TEXT NOT NULL DEFAULT '[]',
    mandatory_languages TEXT NOT NULL DEFAULT '[]',
    strengths TEXT NOT NULL DEFAULT '[]',
    weaknesses TEXT NOT NULL DEFAULT '[]',
    red_flags TEXT NOT NULL DEFAULT '[]',
    core_responsibilities TEXT NOT NULL DEFAULT '[]',

    rejection_reason TEXT NOT NULL DEFAULT '',
    ai_reasoning TEXT NOT NULL DEFAULT '',
    cover_letter_company_hook TEXT NOT NULL DEFAULT '',
    cover_letter_technical_bridge TEXT NOT NULL DEFAULT '',
    interview_prep_guide TEXT NOT NULL DEFAULT '',

    description TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    cv_path TEXT NOT NULL DEFAULT '',
    cover_letter_path TEXT NOT NULL DEFAULT '',
    application_dir TEXT NOT NULL DEFAULT '',
    applied_at TEXT NOT NULL DEFAULT '',
    publication_date TEXT NOT NULL DEFAULT '',
    discovered_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_filter_sort
    ON jobs (status, archived, pipeline_stage, compatibility_score DESC, discovered_at DESC);

CREATE INDEX IF NOT EXISTS idx_jobs_fingerprint
    ON jobs (fingerprint_hash);

CREATE INDEX IF NOT EXISTS idx_jobs_eval_llm
    ON jobs (evaluated_by_llm, status, archived);

CREATE INDEX IF NOT EXISTS idx_jobs_pipeline
    ON jobs (pipeline_stage, archived);

CREATE INDEX IF NOT EXISTS idx_jobs_url
    ON jobs (url);

CREATE VIRTUAL TABLE IF NOT EXISTS jobs_fts USING fts5(
    id UNINDEXED,
    title,
    company,
    location,
    country,
    primary_stack,
    description,
    notes,
    matched_skills,
    content='jobs',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS jobs_ai AFTER INSERT ON jobs BEGIN
    INSERT INTO jobs_fts(rowid, id, title, company, location, country, primary_stack, description, notes, matched_skills)
    VALUES (new.rowid, new.id, new.title, new.company, new.location, new.country, new.primary_stack, new.description, new.notes, new.matched_skills);
END;

CREATE TRIGGER IF NOT EXISTS jobs_ad AFTER DELETE ON jobs BEGIN
    INSERT INTO jobs_fts(jobs_fts, rowid, id, title, company, location, country, primary_stack, description, notes, matched_skills)
    VALUES ('delete', old.rowid, old.id, old.title, old.company, old.location, old.country, old.primary_stack, old.description, old.notes, old.matched_skills);
END;

CREATE TRIGGER IF NOT EXISTS jobs_au AFTER UPDATE ON jobs BEGIN
    INSERT INTO jobs_fts(jobs_fts, rowid, id, title, company, location, country, primary_stack, description, notes, matched_skills)
    VALUES ('delete', old.rowid, old.id, old.title, old.company, old.location, old.country, old.primary_stack, old.description, old.notes, old.matched_skills);
    INSERT INTO jobs_fts(rowid, id, title, company, location, country, primary_stack, description, notes, matched_skills)
    VALUES (new.rowid, new.id, new.title, new.company, new.location, new.country, new.primary_stack, new.description, new.notes, new.matched_skills);
END;

CREATE TABLE IF NOT EXISTS llm_evaluation_cache (
    description_hash TEXT NOT NULL,
    evaluator TEXT NOT NULL,
    model_name TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (description_hash, evaluator, model_name)
);

CREATE INDEX IF NOT EXISTS idx_llm_cache_created_at
    ON llm_evaluation_cache (created_at DESC);
"""

_UPSERT_SQL = """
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


class DatabaseManager:
    """Thread-safe SQLite DAL with WAL, FTS5 full-text search, and fingerprint deduplication."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._lock, self.get_connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(_SCHEMA_SQL)
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            if "publication_date" not in cols:
                conn.execute(
                    "ALTER TABLE jobs ADD COLUMN publication_date TEXT NOT NULL DEFAULT ''"
                )
            if "location_tier" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN location_tier TEXT NOT NULL DEFAULT ''")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_pub_date "
                "ON jobs (publication_date DESC, compatibility_score DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_location_tier ON jobs (location_tier)"
            )

    def backfill_location_tiers(self) -> int:
        """Populate location_tier across rows where it is empty or stale."""
        with self._lock, self.get_connection() as conn:
            rows = conn.execute("SELECT id, country, location, location_tier FROM jobs").fetchall()
            updates: list[tuple[str, str]] = []
            for row in rows:
                tier = compute_location_tier(str(row["country"] or ""), str(row["location"] or ""))
                if tier != str(row["location_tier"] or ""):
                    updates.append((tier, str(row["id"])))
            if updates:
                conn.executemany("UPDATE jobs SET location_tier = ? WHERE id = ?", updates)
            return len(updates)

    def deduplicate_fingerprints(self) -> int:
        """
        Merge duplicate rows sharing the same non-empty fingerprint_hash.
        Preserves active user pipeline stages (SENT, INTERVIEW, OFFER, READY_TO_APPLY),
        LLM evaluations, notes, PDF paths, and longest descriptions.
        Returns the number of duplicate rows removed.
        """
        protected_stages = {
            PipelineStage.SENT.value,
            PipelineStage.INTERVIEW.value,
            PipelineStage.OFFER.value,
            PipelineStage.READY_TO_APPLY.value,
        }
        removed_total = 0
        with self._lock, self.get_connection() as conn:
            dup_hashes = [
                str(r[0])
                for r in conn.execute(
                    "SELECT fingerprint_hash FROM jobs "
                    "WHERE fingerprint_hash != '' "
                    "GROUP BY fingerprint_hash HAVING COUNT(*) > 1"
                ).fetchall()
            ]
            for fp in dup_hashes:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE fingerprint_hash = ?",
                    (fp,),
                ).fetchall()
                records = [_row_to_job_record(r) for r in rows]
                if len(records) < 2:
                    continue

                def _survivor_rank(rec: JobRecord) -> tuple[int, int, int, int, int]:
                    stage_prio = (
                        2
                        if rec.pipeline_stage.value
                        in (
                            PipelineStage.SENT.value,
                            PipelineStage.INTERVIEW.value,
                            PipelineStage.OFFER.value,
                        )
                        else (
                            1
                            if rec.pipeline_stage.value == PipelineStage.READY_TO_APPLY.value
                            else 0
                        )
                    )
                    return (
                        stage_prio,
                        1 if rec.status == JobStatus.APPROVED else 0,
                        1 if rec.evaluated_by_llm else 0,
                        rec.compatibility_score,
                        len(rec.description),
                    )

                records.sort(key=_survivor_rank, reverse=True)
                survivor = records[0]
                losers = records[1:]

                merged_sources = list(survivor.sources)
                for src in [survivor.source, *survivor.sources]:
                    if src and src not in merged_sources:
                        merged_sources.append(src)

                for loser in losers:
                    if (
                        loser.pipeline_stage.value in protected_stages
                        and survivor.pipeline_stage.value not in protected_stages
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
                survivor.updated_at = _utc_now_str()
                conn.execute(_UPSERT_SQL, _job_to_db_params(survivor))
                loser_ids = [(loser.id,) for loser in losers]
                conn.executemany("DELETE FROM jobs WHERE id = ?", loser_ids)
                removed_total += len(loser_ids)

        return removed_total

    def backfill_publication_dates(self) -> int:
        """Normalize publication_date across all existing rows into YYYY-MM-DD HH:MM:SS."""
        updated_count = 0
        with self._lock, self.get_connection() as conn:
            rows = conn.execute(
                "SELECT id, publication_date, discovered_at, updated_at FROM jobs"
            ).fetchall()
            updates: list[tuple[str, str]] = []
            for row in rows:
                raw_pub = str(row["publication_date"] or "").strip()
                raw_disc = str(row["discovered_at"] or "").strip()
                raw_upd = str(row["updated_at"] or "").strip()
                norm_pub = normalize_publication_date(
                    raw_pub or raw_disc, fallback_updated_at=raw_upd
                )
                if norm_pub != raw_pub:
                    updates.append((norm_pub, str(row["id"])))
            if updates:
                conn.executemany("UPDATE jobs SET publication_date = ? WHERE id = ?", updates)
                updated_count = len(updates)
        return updated_count

    def recalibrate_all_job_scores(self, demo_mode: bool = False) -> dict[str, Any]:
        """
        Recalculate compatibility_score and strategic_score across all jobs in SQLite
        using the calibrated deductive scoring engine (cap 92 LLM / 78 heuristic-only).
        Preserves user lifecycle stages (SENT, INTERVIEW, OFFER, ARCHIVED, REJECTED).
        """
        from ats_platform.ai.scoring_engine import compute_deterministic_scores
        from ats_platform.ai.semantic_matcher import compute_semantic_match_batch
        from ats_platform.domain.rules import evaluate_domain_gates

        self.backfill_publication_dates()
        self.backfill_location_tiers()
        profile = load_candidate_profile(demo_mode=demo_mode)
        criteria = load_evaluation_criteria(demo_mode=demo_mode)
        max_years = float(criteria.get("max_experience_years", 3.0))

        updated_rows: list[tuple[int, int, float, str, str, str, str]] = []
        with self._lock, self.get_connection() as conn:
            rows = conn.execute("SELECT * FROM jobs").fetchall()
            jobs = [_row_to_job_record(r) for r in rows]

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
            "approved_count": int(dist["approved_count"] or 0),
            "max_score": int(dist["max_score"] or 0),
            "avg_score": float(dist["avg_score"] or 0.0),
            "bracket_85_92": int(dist["b_85_92"] or 0),
            "bracket_75_84": int(dist["b_75_84"] or 0),
            "bracket_65_74": int(dist["b_65_74"] or 0),
            "bracket_50_64": int(dist["b_50_64"] or 0),
            "bracket_lt_50": int(dist["b_lt_50"] or 0),
        }

    def get_job_by_id(self, job_id: str) -> JobRecord | None:
        with self._lock, self.get_connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ? LIMIT 1", (job_id,)).fetchone()
            return _row_to_job_record(row) if row else None

    def get_job_by_fingerprint(self, fingerprint_hash: str) -> JobRecord | None:
        if not fingerprint_hash:
            return None
        with self._lock, self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE fingerprint_hash = ? LIMIT 1",
                (fingerprint_hash,),
            ).fetchone()
            return _row_to_job_record(row) if row else None

    def get_job_by_url(self, url: str) -> JobRecord | None:
        norm = normalize_url(url)
        if not norm:
            return None
        with self._lock, self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE url = ? OR url = ? LIMIT 1",
                (url, norm),
            ).fetchone()
            return _row_to_job_record(row) if row else None

    def upsert_job(self, job: JobRecord, deduplicate: bool = True) -> tuple[JobRecord, bool]:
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

        with self._lock, self.get_connection() as conn:
            existing: JobRecord | None = None
            if deduplicate:
                row = conn.execute("SELECT * FROM jobs WHERE id = ? LIMIT 1", (job.id,)).fetchone()
                if row is None and job.url:
                    row = conn.execute(
                        "SELECT * FROM jobs WHERE url = ? LIMIT 1", (job.url,)
                    ).fetchone()
                if row is None and job.fingerprint_hash:
                    row = conn.execute(
                        "SELECT * FROM jobs WHERE fingerprint_hash = ? LIMIT 1",
                        (job.fingerprint_hash,),
                    ).fetchone()
                if row is not None:
                    existing = _row_to_job_record(row)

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
                elif (
                    existing.pipeline_stage == PipelineStage.READY_TO_APPLY
                    and job.pipeline_stage
                    in (
                        PipelineStage.TODO,
                        PipelineStage.QUARANTINE,
                    )
                ):
                    job.pipeline_stage = PipelineStage.READY_TO_APPLY
                    job.archived = False

                is_new = False
            else:
                is_new = True

            job.updated_at = _utc_now_str()
            params = _job_to_db_params(job)
            conn.execute(_UPSERT_SQL, params)
            return job, is_new

    def update_job(self, job_id: str, updates: dict[str, Any]) -> JobRecord | None:
        """Atomically patch mutable fields on a JobRecord and enforce lifecycle invariants."""
        with self._lock, self.get_connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ? LIMIT 1", (job_id,)).fetchone()
            if not row:
                return None
            record = _row_to_job_record(row)
            merged_data = record.model_dump()
            for key, value in updates.items():
                if value is not None and key in merged_data:
                    merged_data[key] = value
            merged_data["updated_at"] = _utc_now_str()
            updated = JobRecord.model_validate(merged_data).resolve_lifecycle_state()
            conn.execute(_UPSERT_SQL, _job_to_db_params(updated))
            return updated

    def delete_job(self, job_id: str) -> bool:
        with self._lock, self.get_connection() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0

    def get_cached_llm_evaluation(
        self,
        description_hash: str,
        evaluator: str,
        model_name: str,
    ) -> dict[str, Any] | None:
        """Retrieve a cached structured LLM extraction payload if present and valid JSON."""
        if not description_hash or not evaluator or not model_name:
            return None
        with self._lock, self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT payload_json FROM llm_evaluation_cache
                WHERE description_hash = ? AND evaluator = ? AND model_name = ?
                LIMIT 1
                """,
                (description_hash, evaluator, model_name),
            ).fetchone()
        if row is None:
            return None
        try:
            parsed = json.loads(str(row["payload_json"]))
        except (ValueError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def store_cached_llm_evaluation(
        self,
        description_hash: str,
        evaluator: str,
        model_name: str,
        payload: dict[str, Any],
    ) -> None:
        """Persist a normalized JSON LLM extraction payload keyed by content hash and model."""
        if not description_hash or not evaluator or not model_name:
            return
        normalized_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._lock, self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO llm_evaluation_cache (
                    description_hash, evaluator, model_name, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(description_hash, evaluator, model_name) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (description_hash, evaluator, model_name, normalized_json, _utc_now_str()),
            )

    def get_dashboard_kpis(self) -> DashboardKPIs:
        sql = """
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
        with self._lock, self.get_connection() as conn:
            row = conn.execute(sql).fetchone()
            if not row:
                return DashboardKPIs()
            return DashboardKPIs(
                total_jobs=int(row["total_jobs"] or 0),
                approved_active=int(row["approved_active"] or 0),
                todo_count=int(row["todo_count"] or 0),
                high_match_count=int(row["high_match_count"] or 0),
                ready_to_apply_count=int(row["ready_to_apply_count"] or 0),
                sent_count=int(row["sent_count"] or 0),
                interview_count=int(row["interview_count"] or 0),
                offer_count=int(row["offer_count"] or 0),
                quarantine_count=int(row["quarantine_count"] or 0),
                archived_count=int(row["archived_count"] or 0),
                rejected_count=int(row["rejected_count"] or 0),
                pending_ai_count=int(row["pending_ai_count"] or 0),
                evaluated_llm_count=int(row["evaluated_llm_count"] or 0),
                avg_compatibility_score=round(float(row["avg_compatibility_score"] or 0.0), 1),
            )

    def get_pending_ai_count(self) -> int:
        sql = """
        SELECT COUNT(*) FROM jobs
        WHERE evaluated_by_llm = 0
          AND status != 'REJECTED'
          AND archived = 0
          AND incomplete_description = 0
        """
        with self._lock, self.get_connection() as conn:
            row = conn.execute(sql).fetchone()
            return int(row[0]) if row else 0

    def get_jobs_pending_ai(
        self, limit: int = 50, include_rejected: bool = False
    ) -> list[JobRecord]:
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
              AND status != 'REJECTED'
              AND archived = 0
              AND incomplete_description = 0
            ORDER BY compatibility_score DESC, discovered_at DESC
            LIMIT ?
            """
        with self._lock, self.get_connection() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
            return [_row_to_job_record(r) for r in rows]

    def get_active_jobs_for_sweeper(self, limit: int = 250) -> list[JobRecord]:
        sql = """
        SELECT * FROM jobs
        WHERE archived = 0
          AND status != 'REJECTED'
          AND pipeline_stage NOT IN ('SENT', 'INTERVIEW', 'OFFER')
          AND url LIKE 'http%'
        ORDER BY updated_at ASC
        LIMIT ?
        """
        with self._lock, self.get_connection() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
            return [_row_to_job_record(r) for r in rows]

    def _split_search_tokens(self, raw_search: str) -> tuple[str, list[str]]:
        """
        Split search text into:
        - `fts_query`: safe FTS5 prefix query for standard alphanumeric tokens
        - `special_tokens`: tokens containing '#', '+', or '.' (e.g. 'c#', 'c++', '.net')
          which SQLite's unicode61 tokenizer would otherwise truncate or strip.
        """
        cleaned = _FTS_SANITIZE_RE.sub(" ", raw_search).strip()
        raw_tokens = [tok for tok in cleaned.split() if len(tok) >= 1]
        fts_tokens: list[str] = []
        special_tokens: list[str] = []
        for tok in raw_tokens:
            if any(ch in tok for ch in ("#", "+", ".")):
                special_tokens.append(tok.lower())
            else:
                fts_tokens.append(f'"{tok}"*')
        return " AND ".join(fts_tokens), special_tokens

    def query_jobs_paginated(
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
            where_clauses.append("LOWER(j.country) LIKE ?")
            params.append(f"%{country.strip().lower()}%")

        if source and source.lower() != "all":
            where_clauses.append("(LOWER(j.source) LIKE ? OR LOWER(j.sources) LIKE ?)")
            s_pat = f"%{source.strip().lower()}%"
            params.extend([s_pat, s_pat])

        fts_query, special_tokens = (
            self._split_search_tokens(search) if search.strip() else ("", [])
        )
        if fts_query:
            join_sql = "INNER JOIN jobs_fts f ON j.rowid = f.rowid"
            where_clauses.append("jobs_fts MATCH ?")
            params.append(fts_query)
        for tok in special_tokens:
            pat = f"%{tok}%"
            where_clauses.append(
                "(LOWER(j.title) LIKE ? OR LOWER(j.primary_stack) LIKE ? "
                "OR LOWER(j.matched_skills) LIKE ? OR LOWER(j.description) LIKE ?)"
            )
            params.extend([pat, pat, pat, pat])

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        sort_map = {
            "date_desc": "j.publication_date DESC, j.compatibility_score DESC, j.discovered_at DESC",
            "newest": "j.publication_date DESC, j.compatibility_score DESC, j.discovered_at DESC",
            "compatibility_desc": "j.compatibility_score DESC, j.strategic_score DESC, j.publication_date DESC",
            "score": "j.compatibility_score DESC, j.strategic_score DESC, j.publication_date DESC",
            "strategic_desc": "j.strategic_score DESC, j.compatibility_score DESC, j.publication_date DESC",
            "strategic": "j.strategic_score DESC, j.compatibility_score DESC, j.publication_date DESC",
            "semantic_desc": "j.semantic_similarity DESC, j.compatibility_score DESC, j.publication_date DESC",
            "company": "LOWER(j.company) ASC, j.compatibility_score DESC",
        }
        order_sql = sort_map.get(sort_by.lower(), sort_map["date_desc"])

        count_sql = f"SELECT COUNT(*) FROM jobs j {join_sql} {where_sql}"
        offset = (page - 1) * page_size
        data_sql = f"""
        SELECT j.* FROM jobs j
        {join_sql}
        {where_sql}
        ORDER BY {order_sql}
        LIMIT ? OFFSET ?
        """

        with self._lock, self.get_connection() as conn:
            total = int(conn.execute(count_sql, params).fetchone()[0])
            rows = conn.execute(data_sql, [*params, page_size, offset]).fetchall()

        items: list[dict[str, Any]] = []
        for row in rows:
            rec = _row_to_job_record(row)
            d = rec.model_dump()
            desc = str(d.pop("description", "") or "")
            d.pop("interview_prep_guide", None)
            d["description_preview"] = (desc[:350] + "...") if len(desc) > 350 else desc
            items.append(d)

        total_pages = max(1, (total + page_size - 1) // page_size)
        kpis = self.get_dashboard_kpis() if include_kpis else None
        return PaginatedJobsResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            kpis=kpis,
        )


def _map_legacy_pipeline_stage(
    legacy_status: str, legacy_stage: str, archived_flag: bool, incomplete: bool
) -> PipelineStage:
    stage = (legacy_stage or "").strip().upper()
    status = (legacy_status or "").strip().upper()
    # Retain legacy Portuguese stage values strictly for backward-compatible v1 DB migration.
    if stage in ("APPLIED", "SENT", "ENVIADA"):
        return PipelineStage.SENT
    if stage in ("INTERVIEW", "ENTREVISTA"):
        return PipelineStage.INTERVIEW
    if stage in ("OFFER", "OFERTA"):
        return PipelineStage.OFFER
    if stage == "EMPLOYER_REJECTED":
        return PipelineStage.EMPLOYER_REJECTED
    if stage in ("CV_READY", "READY_TO_APPLY"):
        return PipelineStage.READY_TO_APPLY
    if stage == "QUARANTINE" or (incomplete and status != "REJECTED"):
        return PipelineStage.QUARANTINE
    if stage == "ARCHIVED" or archived_flag or status == "REJECTED":
        return PipelineStage.ARCHIVED
    return PipelineStage.TODO


def _map_legacy_archetype(raw: str | None) -> RoleArchetype:
    val = (raw or "").strip().upper()
    if "DOTNET" in val or "NET" in val or "GROUP_3" in val:
        return RoleArchetype.DOTNET_BACKEND
    if "AI" in val or "DATA" in val or "VISION" in val or "GROUP_1" in val:
        return RoleArchetype.AI_DATA_VISION
    if (
        "PYTHON" in val
        or "LOW_LEVEL" in val
        or "SYSTEM" in val
        or "GROUP_2" in val
        or "GROUP_4" in val
    ):
        return RoleArchetype.PYTHON_BACKEND_SYSTEMS
    return RoleArchetype.GENERAL_SOFTWARE_ENG


def migrate_legacy_sqlite_db(
    legacy_db_path: Path | str = LEGACY_DB_PATH,
    target_db_path: Path | str = DB_PATH,
) -> dict[str, int]:
    """
    Migrate all records from a legacy v1 SQLite database (`legacy_ats.db`)
    into the clean v2 English schema (`data/ats_platform.db`), preserving every
    `SENT` application, personal note, interview guide, and artifact path.
    """
    src_path = Path(legacy_db_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Legacy SQLite database not found at '{src_path}'.")

    db_manager = DatabaseManager(target_db_path)
    stats = {"total_source": 0, "migrated": 0, "sent_preserved": 0, "deduplicated": 0}

    src_conn = sqlite3.connect(str(src_path))
    src_conn.row_factory = sqlite3.Row
    try:
        rows = src_conn.execute("SELECT * FROM jobs").fetchall()
        stats["total_source"] = len(rows)

        records_to_insert: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        seen_fps: set[str] = set()

        for row in rows:
            d = dict(row)
            meta: dict[str, Any] = {}
            raw_meta = d.get("extra_metadata")
            if raw_meta and isinstance(raw_meta, str):
                try:
                    parsed = json.loads(raw_meta)
                    if isinstance(parsed, dict):
                        meta = parsed
                except (ValueError, TypeError):
                    meta = {}

            title = str(d.get("role") or "Software Engineer").strip()
            company = str(d.get("company") or "Unknown Company").strip()
            location = str(d.get("location") or "Remote").strip()
            country = str(d.get("country") or "Portugal").strip()
            url = normalize_url(str(d.get("link") or "")) or str(d.get("link") or "")
            source = str(d.get("source") or "Legacy").strip()
            fp_hash = compute_job_fingerprint(company, title, country, location)
            job_id = str(d.get("id") or "").strip() or generate_job_id(url, fp_hash)

            if job_id in seen_ids or (fp_hash and fp_hash in seen_fps):
                stats["deduplicated"] += 1
                continue
            seen_ids.add(job_id)
            if fp_hash:
                seen_fps.add(fp_hash)

            legacy_status = str(d.get("status") or "PENDING").strip().upper()
            if legacy_status not in ("APPROVED", "REJECTED", "PENDING"):
                legacy_status = "PENDING"
            status_enum = JobStatus(legacy_status)

            incomplete_flag = bool(d.get("incomplete_description"))
            archived_flag = bool(d.get("archived"))
            stage_enum = _map_legacy_pipeline_stage(
                legacy_status,
                str(d.get("pipeline_status") or ""),
                archived_flag,
                incomplete_flag,
            )

            # Retain legacy Portuguese metadata keys strictly for backward-compatible v1 DB migration.
            matched = _safe_json_loads_list(meta.get("matched_skills") or meta.get("tech_matches"))
            strengths = _safe_json_loads_list(meta.get("strengths") or meta.get("pontos_fortes"))
            weaknesses = _safe_json_loads_list(
                meta.get("attention_points") or meta.get("pontos_atencao")
            )
            langs = _safe_json_loads_list(
                meta.get("detected_languages") or meta.get("idiomas_detetados")
            )

            notes = str(meta.get("notas_pessoais") or meta.get("notes") or "").strip()
            applied_at = str(
                meta.get("sent_date")
                or meta.get("data_envio")
                or meta.get("data_candidatura")
                or ""
            ).strip()
            reasoning = str(
                meta.get("detailed_analysis")
                or meta.get("analise_detalhada")
                or d.get("triage_reason")
                or ""
            ).strip()

            prep_raw = meta.get("interview_prep")
            if isinstance(prep_raw, dict):
                interview_guide = json.dumps(prep_raw, ensure_ascii=False, indent=2)
            elif isinstance(prep_raw, str):
                interview_guide = prep_raw
            else:
                interview_guide = ""

            disclosed_raw = str(d.get("disclosed_salary") or "").strip()
            salary_disclosed = bool(
                disclosed_raw
                and disclosed_raw.lower() not in ("", "none", "undisclosed", "n/a", "não divulgado")
            )
            salary_range = disclosed_raw if salary_disclosed else "Undisclosed"
            proposed = str(d.get("proposed_salary") or "").strip()
            salary_benchmark = proposed if proposed and proposed.lower() != "n/a" else ""

            exp_raw = str(d.get("required_experience") or "0")
            exp_match = re.search(r"(\d+(?:\.\d+)?)", exp_raw)
            detected_years = float(exp_match.group(1)) if exp_match else 0.0

            desc = clean_description_boilerplate(str(d.get("description") or ""))
            discovered_at = str(d.get("publication_date") or "").strip() or _utc_now_str()

            record = JobRecord(
                id=job_id,
                fingerprint_hash=fp_hash,
                title=title,
                company=company,
                location=location,
                country=country,
                url=url or f"https://legacy.local/job/{job_id}",
                source=source,
                sources=[source] if source else ["Legacy"],
                work_modality=_normalize_modality_str(d.get("work_modality")),
                role_archetype=_map_legacy_archetype(meta.get("semantic_archetype")),
                status=status_enum,
                pipeline_stage=stage_enum,
                archived=archived_flag,
                incomplete_description=incomplete_flag,
                compatibility_score=_clamp_score(d.get("probability_score")),
                strategic_score=_clamp_score(d.get("strategic_score")),
                semantic_similarity=_clamp_float(d.get("semantic_score")),
                evaluated_by_llm=bool(d.get("evaluated_by_llm")),
                evaluated_by_cloud="gemini" in str(d.get("model_used") or "").lower(),
                ai_model=str(d.get("model_used") or "Legacy Migration").strip()
                or "Legacy Migration",
                primary_stack=str(d.get("job_type") or "Software Engineering").strip()
                or "Software Engineering",
                salary_disclosed=salary_disclosed,
                salary_range=salary_range,
                salary_benchmark=salary_benchmark,
                detected_min_years=detected_years,
                is_entry_level_or_trainee=bool(
                    any(
                        k in title.lower()
                        for k in ("junior", "trainee", "graduate", "intern", "entry")
                    )
                ),
                matched_skills=matched,
                missing_skills=[],
                mandatory_languages=langs,
                strengths=strengths,
                weaknesses=weaknesses,
                red_flags=[],
                core_responsibilities=[],
                rejection_reason=str(d.get("triage_reason") or "")
                if status_enum == JobStatus.REJECTED
                else "",
                ai_reasoning=reasoning,
                interview_prep_guide=interview_guide,
                description=desc,
                notes=notes,
                cv_path=str(d.get("cv_pdf") or "").strip(),
                cover_letter_path=str(d.get("cl_pdf") or "").strip(),
                application_dir=str(meta.get("output_dir") or "").strip(),
                applied_at=applied_at,
                publication_date=normalize_publication_date(discovered_at, _utc_now_str()),
                discovered_at=discovered_at,
                updated_at=_utc_now_str(),
            ).resolve_lifecycle_state()

            if record.pipeline_stage == PipelineStage.SENT:
                stats["sent_preserved"] += 1

            records_to_insert.append(_job_to_db_params(record))

        with db_manager.get_connection() as dst_conn:
            dst_conn.executemany(_UPSERT_SQL, records_to_insert)
            stats["migrated"] = len(records_to_insert)

        logger.info(
            "Legacy migration completed: %d/%d rows migrated (%d SENT preserved).",
            stats["migrated"],
            stats["total_source"],
            stats["sent_preserved"],
        )
        return stats
    finally:
        src_conn.close()
