from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Final

from ats_platform.core.config import DB_PATH, LEGACY_DB_PATH, get_logger
from ats_platform.core.repositories.connection import (
    SQLiteConnectionFactory,
    row_get_str,
    safe_json_loads_list,
    utc_now_str,
)
from ats_platform.core.repositories.jobs_repo import (
    UPSERT_JOB_SQL,
    job_to_db_params,
    row_to_job_record,
)
from ats_platform.core.schemas import (
    JobRecord,
    JobStatus,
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

_PROTECTED_MIGRATION_STAGES: Final[frozenset[PipelineStage]] = frozenset(
    {
        PipelineStage.SENT,
        PipelineStage.INTERVIEW,
        PipelineStage.OFFER,
        PipelineStage.READY_TO_APPLY,
    }
)

SCHEMA_SQL: Final[str] = """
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

POST_MIGRATION_INDEXES_SQL: Final[tuple[str, ...]] = (
    "CREATE INDEX IF NOT EXISTS idx_jobs_pub_date "
    "ON jobs (publication_date DESC, compatibility_score DESC)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_location_tier ON jobs (location_tier)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_status_arch_date "
    "ON jobs (status, archived, publication_date DESC, compatibility_score DESC, discovered_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_status_arch_score "
    "ON jobs (status, archived, compatibility_score DESC, strategic_score DESC, publication_date DESC)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_pipeline_date "
    "ON jobs (pipeline_stage, archived, publication_date DESC, compatibility_score DESC, discovered_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_archived_date "
    "ON jobs (archived, publication_date DESC, compatibility_score DESC, discovered_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_sweeper ON jobs (archived, updated_at ASC)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_pending_ai_active "
    "ON jobs (evaluated_by_llm, archived, incomplete_description, compatibility_score DESC, discovered_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_pending_ai_all "
    "ON jobs (evaluated_by_llm, incomplete_description, discovered_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_pipeline_updated "
    "ON jobs (pipeline_stage, updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_llm_cache_evaluator_model "
    "ON llm_evaluation_cache (evaluator, model_name)",
)


def normalize_modality_str(raw: str | None) -> WorkModality:
    """Normalize English or legacy Portuguese modality strings into WorkModality."""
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


def clamp_score(value: Any) -> int:
    """Round and clamp an arbitrary numeric score into [0, 100]."""
    try:
        num = int(round(float(value)))
        return max(0, min(100, num))
    except (TypeError, ValueError):
        return 0


def clamp_float(value: Any, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp an arbitrary float value into [low, high]."""
    try:
        num = float(value)
        return max(low, min(high, num))
    except (TypeError, ValueError):
        return low


def map_legacy_pipeline_stage(
    legacy_status: str,
    legacy_stage: str,
    archived_flag: bool,
    incomplete: bool,
) -> PipelineStage:
    """Map legacy v1 pipeline status/stage values into canonical PipelineStage."""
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


def map_legacy_archetype(raw: str | None) -> RoleArchetype:
    """Map legacy v1 semantic archetype labels into canonical RoleArchetype."""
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


def _params_equal_ignoring_timestamp(
    candidate: dict[str, Any],
    existing: dict[str, Any],
) -> bool:
    for key, val in candidate.items():
        if key == "updated_at":
            continue
        if existing.get(key) != val:
            return False
    return True


def _merge_legacy_into_existing(incoming: JobRecord, existing: JobRecord) -> JobRecord:
    merged_sources: list[str] = []
    for src in [existing.source, *existing.sources, incoming.source, *incoming.sources]:
        if src and src not in merged_sources:
            merged_sources.append(src)

    merged = incoming.model_copy(deep=True)
    merged.id = existing.id
    merged.sources = merged_sources
    if existing.discovered_at:
        merged.discovered_at = existing.discovered_at
    if existing.publication_date:
        merged.publication_date = existing.publication_date
    if existing.applied_at and not merged.applied_at:
        merged.applied_at = existing.applied_at
    if existing.notes and not merged.notes:
        merged.notes = existing.notes
    if existing.cv_path and not merged.cv_path:
        merged.cv_path = existing.cv_path
    if existing.cover_letter_path and not merged.cover_letter_path:
        merged.cover_letter_path = existing.cover_letter_path
    if existing.application_dir and not merged.application_dir:
        merged.application_dir = existing.application_dir
    if existing.interview_prep_guide and not merged.interview_prep_guide:
        merged.interview_prep_guide = existing.interview_prep_guide
    if len(existing.description) > len(merged.description):
        merged.description = existing.description

    if (
        existing.pipeline_stage in _PROTECTED_MIGRATION_STAGES
        and merged.pipeline_stage not in _PROTECTED_MIGRATION_STAGES
    ):
        merged.pipeline_stage = existing.pipeline_stage
        merged.status = existing.status
        merged.archived = existing.archived

    merged.updated_at = existing.updated_at
    return merged.resolve_lifecycle_state()


def _parse_legacy_row(row: sqlite3.Row, now_str: str) -> JobRecord:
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

    legacy_status = str(d.get("status") or "PENDING").strip().upper()
    if legacy_status not in ("APPROVED", "REJECTED", "PENDING"):
        legacy_status = "PENDING"
    status_enum = JobStatus(legacy_status)

    incomplete_flag = bool(d.get("incomplete_description"))
    archived_flag = bool(d.get("archived"))
    stage_enum = map_legacy_pipeline_stage(
        legacy_status,
        str(d.get("pipeline_status") or ""),
        archived_flag,
        incomplete_flag,
    )

    # Retain legacy Portuguese metadata keys strictly for backward-compatible v1 DB migration.
    matched = safe_json_loads_list(meta.get("matched_skills") or meta.get("tech_matches"))
    strengths = safe_json_loads_list(meta.get("strengths") or meta.get("pontos_fortes"))
    weaknesses = safe_json_loads_list(meta.get("attention_points") or meta.get("pontos_atencao"))
    langs = safe_json_loads_list(meta.get("detected_languages") or meta.get("idiomas_detetados"))

    notes = str(meta.get("notas_pessoais") or meta.get("notes") or "").strip()
    applied_at = str(
        meta.get("sent_date") or meta.get("data_envio") or meta.get("data_candidatura") or ""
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
    discovered_at = str(d.get("publication_date") or "").strip() or now_str

    return JobRecord(
        id=job_id,
        fingerprint_hash=fp_hash,
        title=title,
        company=company,
        location=location,
        country=country,
        url=url or f"https://legacy.local/job/{job_id}",
        source=source,
        sources=[source] if source else ["Legacy"],
        work_modality=normalize_modality_str(d.get("work_modality")),
        role_archetype=map_legacy_archetype(meta.get("semantic_archetype")),
        status=status_enum,
        pipeline_stage=stage_enum,
        archived=archived_flag,
        incomplete_description=incomplete_flag,
        compatibility_score=clamp_score(d.get("probability_score")),
        strategic_score=clamp_score(d.get("strategic_score")),
        semantic_similarity=clamp_float(d.get("semantic_score")),
        evaluated_by_llm=bool(d.get("evaluated_by_llm")),
        evaluated_by_cloud="gemini" in str(d.get("model_used") or "").lower(),
        ai_model=str(d.get("model_used") or "Legacy Migration").strip() or "Legacy Migration",
        primary_stack=str(d.get("job_type") or "Software Engineering").strip()
        or "Software Engineering",
        salary_disclosed=salary_disclosed,
        salary_range=salary_range,
        salary_benchmark=salary_benchmark,
        detected_min_years=detected_years,
        is_entry_level_or_trainee=bool(
            any(k in title.lower() for k in ("junior", "trainee", "graduate", "intern", "entry"))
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
        publication_date=normalize_publication_date(discovered_at, now_str),
        discovered_at=discovered_at,
        updated_at=now_str,
    ).resolve_lifecycle_state()


class MigrationsRepository:
    """Repository managing idempotent schema initialization, FTS5, backfills, and v1 migration."""

    def __init__(self, conn_factory: SQLiteConnectionFactory) -> None:
        self._conn_factory = conn_factory

    def init_schema(self) -> None:
        """Idempotently initialize tables, triggers, FTS5 virtual table, columns, and indexes."""
        with self._conn_factory.lock, self._conn_factory.get_connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(SCHEMA_SQL)
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            if "publication_date" not in cols:
                conn.execute(
                    "ALTER TABLE jobs ADD COLUMN publication_date TEXT NOT NULL DEFAULT ''"
                )
            if "location_tier" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN location_tier TEXT NOT NULL DEFAULT ''")
            for idx_sql in POST_MIGRATION_INDEXES_SQL:
                conn.execute(idx_sql)

    def rebuild_fts_index(self) -> None:
        """Rebuild the FTS5 content index from the jobs base table."""
        with self._conn_factory.transaction() as conn:
            conn.execute("INSERT INTO jobs_fts(jobs_fts) VALUES ('rebuild')")

    def backfill_location_tiers(self) -> int:
        """Populate location_tier across rows where it is empty or stale."""
        with self._conn_factory.transaction() as conn:
            rows = conn.execute("SELECT id, country, location, location_tier FROM jobs").fetchall()
            updates: list[tuple[str, str]] = []
            for row in rows:
                tier = compute_location_tier(
                    row_get_str(row, "country"),
                    row_get_str(row, "location"),
                )
                if tier != row_get_str(row, "location_tier"):
                    updates.append((tier, row_get_str(row, "id")))
            if updates:
                conn.executemany("UPDATE jobs SET location_tier = ? WHERE id = ?", updates)
            return len(updates)

    def backfill_publication_dates(self) -> int:
        """Normalize publication_date across all existing rows into YYYY-MM-DD HH:MM:SS."""
        with self._conn_factory.transaction() as conn:
            rows = conn.execute(
                "SELECT id, publication_date, discovered_at, updated_at FROM jobs"
            ).fetchall()
            updates: list[tuple[str, str]] = []
            for row in rows:
                raw_pub = row_get_str(row, "publication_date").strip()
                raw_disc = row_get_str(row, "discovered_at").strip()
                raw_upd = row_get_str(row, "updated_at").strip()
                norm_pub = normalize_publication_date(
                    raw_pub or raw_disc, fallback_updated_at=raw_upd
                )
                if norm_pub != raw_pub:
                    updates.append((norm_pub, row_get_str(row, "id")))
            if updates:
                conn.executemany("UPDATE jobs SET publication_date = ? WHERE id = ?", updates)
            return len(updates)

    def migrate_legacy_db(self, legacy_db_path: Path | str = LEGACY_DB_PATH) -> dict[str, int]:
        """
        Idempotently migrate all records from a legacy v1 SQLite database (`legacy_ats.db`)
        into the target v2 schema, preserving SENT applications, notes, interview guides, and
        artifact paths without modifying unchanged rows on repeat runs.
        """
        src_path = Path(legacy_db_path)
        if not src_path.is_file():
            raise FileNotFoundError(f"Legacy SQLite database not found at '{src_path}'.")

        stats = {"total_source": 0, "migrated": 0, "sent_preserved": 0, "deduplicated": 0}
        now_str = utc_now_str()

        with closing(sqlite3.connect(str(src_path))) as src_conn:
            src_conn.row_factory = sqlite3.Row
            rows = src_conn.execute("SELECT * FROM jobs").fetchall()
            stats["total_source"] = len(rows)

            parsed_records: list[JobRecord] = []
            seen_ids: set[str] = set()
            seen_fps: set[str] = set()

            for row in rows:
                record = _parse_legacy_row(row, now_str)
                if record.id in seen_ids or (
                    record.fingerprint_hash and record.fingerprint_hash in seen_fps
                ):
                    stats["deduplicated"] += 1
                    continue
                seen_ids.add(record.id)
                if record.fingerprint_hash:
                    seen_fps.add(record.fingerprint_hash)
                parsed_records.append(record)

        with self._conn_factory.transaction() as dst_conn:
            existing_rows = dst_conn.execute("SELECT * FROM jobs").fetchall()
            existing_by_id: dict[str, JobRecord] = {}
            existing_by_fp: dict[str, JobRecord] = {}
            for erow in existing_rows:
                erec = row_to_job_record(erow)
                existing_by_id[erec.id] = erec
                if erec.fingerprint_hash:
                    existing_by_fp[erec.fingerprint_hash] = erec

            records_to_write: list[dict[str, Any]] = []
            for incoming in parsed_records:
                existing = existing_by_id.get(incoming.id) or (
                    existing_by_fp.get(incoming.fingerprint_hash)
                    if incoming.fingerprint_hash
                    else None
                )
                if existing is not None:
                    merged = _merge_legacy_into_existing(incoming, existing)
                    if merged.pipeline_stage == PipelineStage.SENT:
                        stats["sent_preserved"] += 1
                    merged_params = job_to_db_params(merged)
                    existing_params = job_to_db_params(existing.model_copy(deep=True))
                    if not _params_equal_ignoring_timestamp(merged_params, existing_params):
                        merged_params["updated_at"] = now_str
                        records_to_write.append(merged_params)
                else:
                    if incoming.pipeline_stage == PipelineStage.SENT:
                        stats["sent_preserved"] += 1
                    records_to_write.append(job_to_db_params(incoming))

                stats["migrated"] += 1

            if records_to_write:
                dst_conn.executemany(UPSERT_JOB_SQL, records_to_write)

        logger.info(
            "Legacy migration completed: %d/%d rows migrated (%d SENT preserved).",
            stats["migrated"],
            stats["total_source"],
            stats["sent_preserved"],
        )
        return stats


def migrate_legacy_sqlite_db(
    legacy_db_path: Path | str = LEGACY_DB_PATH,
    target_db_path: Path | str = DB_PATH,
) -> dict[str, int]:
    """Convenience helper initializing target schema and running idempotent v1 -> v2 migration."""
    src_path = Path(legacy_db_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Legacy SQLite database not found at '{src_path}'.")
    conn_factory = SQLiteConnectionFactory(target_db_path)
    migrations = MigrationsRepository(conn_factory)
    migrations.init_schema()
    return migrations.migrate_legacy_db(src_path)
