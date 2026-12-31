from __future__ import annotations

from ats_platform.core.repositories.applications_repo import (
    ApplicationFunnelStats,
    ApplicationsRepository,
)
from ats_platform.core.repositories.cache_repo import (
    CacheBreakdownEntry,
    CacheStats,
    EvaluationCacheRepository,
)
from ats_platform.core.repositories.connection import (
    SQLiteConnectionFactory,
    escape_like_pattern,
    row_get_bool,
    row_get_float,
    row_get_int,
    row_get_str,
    row_to_dict,
    safe_json_loads_list,
    utc_now_str,
)
from ats_platform.core.repositories.jobs_repo import (
    ALLOWED_SORT_CLAUSES,
    BOOL_COLUMNS,
    FTS_SANITIZE_RE,
    JSON_LIST_COLUMNS,
    UPSERT_JOB_SQL,
    JobsRepository,
    job_to_db_params,
    row_to_job_record,
)
from ats_platform.core.repositories.migrations import (
    POST_MIGRATION_INDEXES_SQL,
    SCHEMA_SQL,
    MigrationsRepository,
    clamp_float,
    clamp_score,
    map_legacy_archetype,
    map_legacy_pipeline_stage,
    migrate_legacy_sqlite_db,
    normalize_modality_str,
)

__all__ = [
    "ALLOWED_SORT_CLAUSES",
    "ApplicationFunnelStats",
    "ApplicationsRepository",
    "BOOL_COLUMNS",
    "CacheBreakdownEntry",
    "CacheStats",
    "EvaluationCacheRepository",
    "FTS_SANITIZE_RE",
    "JSON_LIST_COLUMNS",
    "JobsRepository",
    "MigrationsRepository",
    "POST_MIGRATION_INDEXES_SQL",
    "SCHEMA_SQL",
    "SQLiteConnectionFactory",
    "UPSERT_JOB_SQL",
    "clamp_float",
    "clamp_score",
    "escape_like_pattern",
    "job_to_db_params",
    "map_legacy_archetype",
    "map_legacy_pipeline_stage",
    "migrate_legacy_sqlite_db",
    "normalize_modality_str",
    "row_get_bool",
    "row_get_float",
    "row_get_int",
    "row_get_str",
    "row_to_dict",
    "row_to_job_record",
    "safe_json_loads_list",
    "utc_now_str",
]
