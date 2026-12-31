from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ats_platform.core.config import DB_PATH, LEGACY_DB_PATH
from ats_platform.core.repositories import (
    JSON_LIST_COLUMNS as _JSON_LIST_COLUMNS,
)
from ats_platform.core.repositories import (
    SCHEMA_SQL as _SCHEMA_SQL,
)
from ats_platform.core.repositories import (
    UPSERT_JOB_SQL as _UPSERT_SQL,
)
from ats_platform.core.repositories import (
    ApplicationsRepository,
    CacheStats,
    EvaluationCacheRepository,
    JobsRepository,
    MigrationsRepository,
    SQLiteConnectionFactory,
)
from ats_platform.core.repositories import (
    clamp_float as _clamp_float,
)
from ats_platform.core.repositories import (
    clamp_score as _clamp_score,
)
from ats_platform.core.repositories import (
    job_to_db_params as _job_to_db_params,
)
from ats_platform.core.repositories import (
    map_legacy_archetype as _map_legacy_archetype,
)
from ats_platform.core.repositories import (
    map_legacy_pipeline_stage as _map_legacy_pipeline_stage,
)
from ats_platform.core.repositories import (
    normalize_modality_str as _normalize_modality_str,
)
from ats_platform.core.repositories import (
    row_to_job_record as _row_to_job_record,
)
from ats_platform.core.repositories import (
    safe_json_loads_list as _safe_json_loads_list,
)
from ats_platform.core.repositories import (
    utc_now_str as _utc_now_str,
)
from ats_platform.core.schemas import DashboardKPIs, JobRecord, PaginatedJobsResponse

__all__ = [
    "DatabaseManager",
    "migrate_legacy_sqlite_db",
    "_JSON_LIST_COLUMNS",
    "_SCHEMA_SQL",
    "_UPSERT_SQL",
    "_clamp_float",
    "_clamp_score",
    "_job_to_db_params",
    "_map_legacy_archetype",
    "_map_legacy_pipeline_stage",
    "_normalize_modality_str",
    "_row_to_job_record",
    "_safe_json_loads_list",
    "_utc_now_str",
]


class DatabaseManager:
    """Thread-safe SQLite facade delegating to typed repositories in core.repositories."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.connection_factory = SQLiteConnectionFactory(self.db_path)
        self._lock = self.connection_factory.lock
        self.migrations_repo = MigrationsRepository(self.connection_factory)
        self.jobs_repo = JobsRepository(self.connection_factory)
        self.applications_repo = ApplicationsRepository(self.connection_factory)
        self.cache_repo = EvaluationCacheRepository(self.connection_factory)
        self.init_schema()

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        with self.connection_factory.get_connection() as conn:
            yield conn

    def init_schema(self) -> None:
        self.migrations_repo.init_schema()

    def backfill_location_tiers(self) -> int:
        """Populate location_tier across rows where it is empty or stale."""
        return self.migrations_repo.backfill_location_tiers()

    def deduplicate_fingerprints(self) -> int:
        """Merge duplicate rows sharing the same non-empty fingerprint_hash."""
        return self.jobs_repo.deduplicate_fingerprints()

    def backfill_publication_dates(self) -> int:
        """Normalize publication_date across all existing rows into YYYY-MM-DD HH:MM:SS."""
        return self.migrations_repo.backfill_publication_dates()

    def recalibrate_all_job_scores(self, demo_mode: bool = False) -> dict[str, Any]:
        """Recalculate compatibility_score and strategic_score across all jobs in SQLite."""

        def _run_backfills() -> None:
            self.backfill_publication_dates()
            self.backfill_location_tiers()

        return self.jobs_repo.recalibrate_all_scores(
            demo_mode=demo_mode,
            pre_hook=_run_backfills,
        )

    def get_job_by_id(self, job_id: str) -> JobRecord | None:
        return self.jobs_repo.get_by_id(job_id)

    def get_job_by_fingerprint(self, fingerprint_hash: str) -> JobRecord | None:
        return self.jobs_repo.get_by_fingerprint(fingerprint_hash)

    def get_job_by_url(self, url: str) -> JobRecord | None:
        return self.jobs_repo.get_by_url(url)

    def upsert_job(self, job: JobRecord, deduplicate: bool = True) -> tuple[JobRecord, bool]:
        """Insert or update a JobRecord with dual-layer deduplication (URL + fingerprint_hash)."""
        return self.jobs_repo.upsert(job, deduplicate=deduplicate)

    def update_job(self, job_id: str, updates: dict[str, Any]) -> JobRecord | None:
        """Atomically patch mutable fields on a JobRecord and enforce lifecycle invariants."""
        return self.jobs_repo.update(job_id, updates)

    def delete_job(self, job_id: str) -> bool:
        return self.jobs_repo.delete(job_id)

    def get_cached_llm_evaluation(
        self,
        description_hash: str,
        evaluator: str,
        model_name: str,
    ) -> dict[str, Any] | None:
        """Retrieve a cached structured LLM extraction payload if present and valid JSON."""
        return self.cache_repo.get(description_hash, evaluator, model_name)

    def store_cached_llm_evaluation(
        self,
        description_hash: str,
        evaluator: str,
        model_name: str,
        payload: dict[str, Any],
    ) -> None:
        """Persist a normalized JSON LLM extraction payload keyed by content hash and model."""
        self.cache_repo.upsert(description_hash, evaluator, model_name, payload)

    def get_llm_cache_stats(self) -> CacheStats:
        """Return llm_evaluation_cache total entry count and breakdown by (evaluator, model_name)."""
        return self.cache_repo.get_stats()

    def prune_llm_cache(
        self,
        *,
        max_age_days: int | None = 30,
        max_entries: int | None = None,
        dry_run: bool = False,
    ) -> int:
        """Prune or preview prunable entries in llm_evaluation_cache."""
        if dry_run:
            return self.cache_repo.count_prunable(
                max_age_days=max_age_days,
                max_entries=max_entries,
            )
        return self.cache_repo.prune(
            max_age_days=max_age_days,
            max_entries=max_entries,
        )

    def get_dashboard_kpis(self) -> DashboardKPIs:
        return self.applications_repo.get_dashboard_kpis()

    def get_pending_ai_count(self) -> int:
        return self.jobs_repo.get_pending_ai_count()

    def get_jobs_pending_ai(
        self,
        limit: int = 50,
        include_rejected: bool = False,
    ) -> list[JobRecord]:
        return self.jobs_repo.get_pending_ai(limit=limit, include_rejected=include_rejected)

    def get_active_jobs_for_sweeper(self, limit: int = 250) -> list[JobRecord]:
        return self.jobs_repo.get_active_for_sweeper(limit=limit)

    def _split_search_tokens(self, raw_search: str) -> tuple[str, list[str]]:
        return self.jobs_repo.split_search_tokens(raw_search)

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
        return self.jobs_repo.query_paginated(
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
            kpis_loader=self.applications_repo.get_dashboard_kpis,
        )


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
    # Instantiate DatabaseManager so pytest DB guards apply consistently.
    db_manager = DatabaseManager(target_db_path)
    return db_manager.migrations_repo.migrate_legacy_db(src_path)
