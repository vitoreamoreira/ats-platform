from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from ats_platform.core import db as db_module
from ats_platform.core.db import DatabaseManager, migrate_legacy_sqlite_db
from ats_platform.core.repositories import (
    ALLOWED_SORT_CLAUSES,
    ApplicationsRepository,
    EvaluationCacheRepository,
    JobsRepository,
    MigrationsRepository,
    SQLiteConnectionFactory,
    escape_like_pattern,
    row_get_bool,
    row_get_float,
    row_get_int,
    row_get_str,
    row_to_dict,
    safe_json_loads_list,
)
from ats_platform.core.schemas import (
    JobRecord,
    JobStatus,
    PipelineStage,
    RoleArchetype,
    WorkModality,
)
from ats_platform.core.text_cleaner import compute_job_fingerprint

_REAL_DB_PATH = (Path(__file__).resolve().parent.parent / "data" / "ats_platform.db").resolve()


def _sha256_or_none(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture
def repo_stack(
    tmp_path: Path,
) -> tuple[
    SQLiteConnectionFactory,
    MigrationsRepository,
    JobsRepository,
    ApplicationsRepository,
    EvaluationCacheRepository,
]:
    factory = SQLiteConnectionFactory(tmp_path / "repo_unit.db")
    migrations = MigrationsRepository(factory)
    migrations.init_schema()
    jobs = JobsRepository(factory)
    applications = ApplicationsRepository(factory)
    cache = EvaluationCacheRepository(factory)
    return factory, migrations, jobs, applications, cache


def _create_legacy_v1_fixture(legacy_path: Path) -> None:
    conn = sqlite3.connect(str(legacy_path))
    try:
        conn.execute(
            """
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                role TEXT,
                company TEXT,
                location TEXT,
                country TEXT,
                link TEXT,
                source TEXT,
                status TEXT,
                pipeline_status TEXT,
                archived INTEGER,
                incomplete_description INTEGER,
                work_modality TEXT,
                probability_score REAL,
                strategic_score REAL,
                semantic_score REAL,
                evaluated_by_llm INTEGER,
                model_used TEXT,
                job_type TEXT,
                disclosed_salary TEXT,
                proposed_salary TEXT,
                required_experience TEXT,
                description TEXT,
                triage_reason TEXT,
                cv_pdf TEXT,
                cl_pdf TEXT,
                publication_date TEXT,
                extra_metadata TEXT
            )
            """
        )
        rows: list[tuple[Any, ...]] = [
            (
                "v1_sent_date",
                "Junior .NET Developer",
                "PortoSoft Lda",
                "Porto",
                "Portugal",
                "https://example.com/v1/sent1?utm_source=li",
                "LinkedIn",
                "APPROVED",
                "ENVIADA",
                0,
                0,
                "Hibrido",
                86,
                83,
                0.88,
                1,
                "gemini-2.5-flash",
                "C# / .NET",
                "EUR 30k-35k",
                "EUR 32k",
                "0-2 years",
                "Build ASP.NET Core APIs with SQL Server. Apply now.",
                "",
                "applications/v1_sent_date/cv.pdf",
                "applications/v1_sent_date/cl.pdf",
                "2026-09-10 08:30:00",
                json.dumps(
                    {
                        "semantic_archetype": "GROUP_3_DOTNET",
                        "pontos_fortes": ["Strong C#"],
                        "pontos_atencao": ["Hybrid Porto"],
                        "idiomas_detetados": ["English", "Portuguese"],
                        "notas_pessoais": "Submitted via company site",
                        "data_envio": "2026-09-12 09:00:00",
                        "analise_detalhada": "Great backend match",
                        "output_dir": "applications/v1_sent_date",
                        "interview_prep": {"questions": ["Explain async/await"]},
                    }
                ),
            ),
            (
                "v1_sent_nodate",
                "Junior Python Engineer",
                "DataNord",
                "Braga",
                "Portugal",
                "https://example.com/v1/sent2",
                "Greenhouse",
                "APPROVED",
                "SENT",
                0,
                0,
                "Remoto",
                81,
                77,
                0.82,
                1,
                "ollama/qwen2.5:7b",
                "Python / SQL",
                "não divulgado",
                "n/a",
                "1 year",
                "Python ETL pipelines and PostgreSQL.",
                "",
                "",
                "",
                "",
                json.dumps(
                    {
                        "semantic_archetype": "GROUP_2_PYTHON",
                        "interview_prep": "Review indexing basics.",
                    }
                ),
            ),
            (
                "v1_interview",
                "Graduate AI Engineer",
                "VisionLab",
                "Porto",
                "Portugal",
                "https://example.com/v1/interview",
                "Lever",
                "APPROVED",
                "ENTREVISTA",
                0,
                0,
                "Remote",
                89,
                87,
                0.91,
                1,
                "ollama/qwen2.5:7b",
                "Python / AI",
                "EUR 35k",
                "EUR 35k",
                "0 years",
                "Computer vision with TensorFlow and Python.",
                "",
                "",
                "",
                "2026-09-20",
                json.dumps({"semantic_archetype": "GROUP_1_AI"}),
            ),
            (
                "v1_offer",
                "Junior Software Engineer",
                "Helvetia AG",
                "Zurich",
                "Switzerland",
                "https://example.com/v1/offer",
                "Ashby",
                "APPROVED",
                "OFERTA",
                0,
                0,
                "Presencial",
                90,
                91,
                0.89,
                1,
                "gemini-2.5-flash",
                "Software Engineering",
                "CHF 85k",
                "CHF 85k",
                "0-1 years",
                "General systems software engineering.",
                "",
                "",
                "",
                "2026-09-22",
                "{}",
            ),
            (
                "v1_ready",
                "Junior API Developer",
                "MinhoTech",
                "Aveiro",
                "Portugal",
                "https://example.com/v1/ready",
                "Net-Empregos",
                "APPROVED",
                "CV_READY",
                0,
                0,
                "Híbrido",
                78,
                75,
                0.76,
                0,
                "Deterministic",
                "Backend",
                "Undisclosed",
                "",
                "1-2 years",
                "RESTful API engineering in .NET.",
                "",
                "applications/v1_ready/cv.pdf",
                "",
                "2026-09-25",
                "{}",
            ),
            (
                "v1_quarantine",
                "Trainee Developer",
                "ShortDesc Co",
                "Porto",
                "Portugal",
                "https://example.com/v1/quarantine",
                "Manual",
                "PENDING",
                "QUARANTINE",
                0,
                1,
                "Unknown",
                55,
                50,
                0.55,
                0,
                "",
                "Software",
                "",
                "",
                "",
                "Short.",
                "",
                "",
                "",
                "2026-09-26",
                "invalid json",
            ),
            (
                "v1_rejected",
                "Senior Architect",
                "BigCorp",
                "Lisbon",
                "Portugal",
                "https://example.com/v1/rejected",
                "LinkedIn",
                "REJECTED",
                "ARCHIVED",
                1,
                0,
                "On-site",
                25,
                20,
                0.30,
                0,
                "",
                "Architecture",
                "",
                "",
                "8+ years",
                "Requires 8+ years architecture leadership.",
                "Seniority knockout",
                "",
                "",
                "2026-09-27",
                "{}",
            ),
            # Duplicate fingerprint of v1_sent_date (should be counted in deduplicated)
            (
                "v1_dup_fp",
                "Junior .NET Developer",
                "PortoSoft",
                "Porto, Portugal",
                "Portugal",
                "https://example.com/v1/dup-fp",
                "Net-Empregos",
                "APPROVED",
                "TODO",
                0,
                0,
                "Hybrid",
                72,
                70,
                0.75,
                0,
                "",
                "C# / .NET",
                "",
                "",
                "1 year",
                "Duplicate posting.",
                "",
                "",
                "",
                "2026-09-11",
                "{}",
            ),
        ]
        conn.executemany(
            f"INSERT INTO jobs VALUES ({', '.join('?' for _ in range(27))})",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# connection.py tests
# ---------------------------------------------------------------------------


def test_connection_factory_pragmas_and_row_helpers(
    repo_stack: tuple[
        SQLiteConnectionFactory,
        MigrationsRepository,
        JobsRepository,
        ApplicationsRepository,
        EvaluationCacheRepository,
    ],
) -> None:
    factory, *_ = repo_stack
    with factory.read_connection() as conn:
        journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        foreign_keys = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
        busy_timeout = int(conn.execute("PRAGMA busy_timeout;").fetchone()[0])
        synchronous = int(conn.execute("PRAGMA synchronous;").fetchone()[0])

        assert journal_mode == "wal"
        assert foreign_keys == 1
        assert busy_timeout == factory.busy_timeout_ms
        assert synchronous == 1  # NORMAL

        row = conn.execute(
            "SELECT 'abc' AS s, 42 AS i, 3.5 AS f, 1 AS b_true, 'false' AS b_false, NULL AS n"
        ).fetchone()
        assert row_to_dict(row)["s"] == "abc"
        assert row_get_str(row, "s") == "abc"
        assert row_get_str(row, "missing", "fallback") == "fallback"
        assert row_get_str(row, "n", "fallback") == "fallback"
        assert row_get_int(row, "i") == 42
        assert row_get_int(row, "s", 7) == 7
        assert row_get_float(row, "f") == 3.5
        assert row_get_float(row, "s", 1.2) == 1.2
        assert row_get_bool(row, "b_true") is True
        assert row_get_bool(row, "b_false") is False
        assert row_get_bool(row, "missing", True) is True

    assert safe_json_loads_list('["a", " b ", ""]') == ["a", "b"]
    assert safe_json_loads_list(["x", "  ", "y"]) == ["x", "y"]
    assert safe_json_loads_list("{broken") == []
    assert escape_like_pattern(r"100%_test\path") == r"100\%\_test\\path"

    with pytest.raises(ValueError, match="single SQL statement"):
        factory.explain_query_plan("SELECT 1; SELECT 2")
    with pytest.raises(ValueError, match="single SQL statement"):
        factory.explain_query_plan("   ")


def test_transaction_rollback_integrity_on_mid_operation_error(
    repo_stack: tuple[
        SQLiteConnectionFactory,
        MigrationsRepository,
        JobsRepository,
        ApplicationsRepository,
        EvaluationCacheRepository,
    ],
    job_factory: Callable[..., JobRecord],
) -> None:
    factory, _, jobs, _, cache = repo_stack
    initial = job_factory(id="tx_seed", notes="original")
    jobs.upsert(initial, deduplicate=False)
    cache.upsert("hash_keep", "ollama", "qwen2.5:7b", {"ok": True})

    # Immediate write transaction rolls back completely on exception.
    with pytest.raises(RuntimeError, match="boom-tx"):
        with factory.transaction() as conn:
            conn.execute("UPDATE jobs SET notes = 'mutated' WHERE id = 'tx_seed'")
            conn.execute(
                "INSERT INTO llm_evaluation_cache VALUES (?, ?, ?, ?, ?)",
                ("hash_tmp", "ollama", "qwen2.5:7b", '{"tmp": true}', "2026-12-30 00:00:00"),
            )
            raise RuntimeError("boom-tx")

    # Standard get_connection() context manager also rolls back on exception.
    with pytest.raises(RuntimeError, match="boom-conn"):
        with factory.get_connection() as conn:
            conn.execute("DELETE FROM jobs WHERE id = 'tx_seed'")
            raise RuntimeError("boom-conn")

    reloaded = jobs.get_by_id("tx_seed")
    assert reloaded is not None
    assert reloaded.notes == "original"
    assert cache.get("hash_tmp", "ollama", "qwen2.5:7b") is None
    assert cache.get("hash_keep", "ollama", "qwen2.5:7b") == {"ok": True}


# ---------------------------------------------------------------------------
# migrations.py tests
# ---------------------------------------------------------------------------


def test_migrations_idempotent_schema_fts_triggers_and_backfills(
    repo_stack: tuple[
        SQLiteConnectionFactory,
        MigrationsRepository,
        JobsRepository,
        ApplicationsRepository,
        EvaluationCacheRepository,
    ],
    job_factory: Callable[..., JobRecord],
) -> None:
    factory, migrations, jobs, _, _ = repo_stack
    migrations.init_schema()
    migrations.init_schema()

    job = job_factory(
        id="fts_trig_1",
        title="Junior Rust Developer",
        location="Braga",
        country="Portugal",
        status=JobStatus.APPROVED,
        description="Build blazing fast Rust microservices.",
    )
    jobs.upsert(job, deduplicate=False)
    assert jobs.query_paginated(tab="active", search="Rust").total == 1

    # UPDATE trigger keeps FTS5 index synchronized.
    jobs.update("fts_trig_1", {"title": "Junior Go Developer", "description": "Build Go APIs."})
    assert jobs.query_paginated(tab="active", search="Rust").total == 0
    assert jobs.query_paginated(tab="active", search="Go").total == 1

    # Rebuild FTS index safely restores consistency.
    migrations.rebuild_fts_index()
    assert jobs.query_paginated(tab="active", search="Go").total == 1

    # Backfills normalize stale values.
    with factory.transaction() as conn:
        conn.execute(
            "UPDATE jobs SET location_tier = '', publication_date = '29/09/2026' WHERE id = ?",
            ("fts_trig_1",),
        )
    assert migrations.backfill_location_tiers() == 1
    assert migrations.backfill_publication_dates() == 1
    with factory.read_connection() as conn:
        row = conn.execute(
            "SELECT location_tier, publication_date FROM jobs WHERE id = ?",
            ("fts_trig_1",),
        ).fetchone()
        assert row["location_tier"] == "PT_NORTH"
        assert row["publication_date"] == "2026-09-29 00:00:00"

    # DELETE trigger cleans FTS5 index.
    assert jobs.delete("fts_trig_1") is True
    assert jobs.query_paginated(tab="active", search="Go").total == 0


def test_legacy_v1_migration_end_to_end_idempotent(tmp_path: Path) -> None:
    legacy_db = tmp_path / "legacy_v1.db"
    target_db = tmp_path / "migrated_v2.db"
    _create_legacy_v1_fixture(legacy_db)

    stats_run_1 = migrate_legacy_sqlite_db(legacy_db_path=legacy_db, target_db_path=target_db)
    assert stats_run_1 == {
        "total_source": 8,
        "migrated": 7,
        "sent_preserved": 2,
        "deduplicated": 1,
    }

    db = DatabaseManager(target_db)
    with db.connection_factory.read_connection() as conn:
        snapshot_1 = [dict(r) for r in conn.execute("SELECT * FROM jobs ORDER BY id").fetchall()]

    # Second run must produce identical stats and byte-for-byte identical row snapshots.
    stats_run_2 = migrate_legacy_sqlite_db(legacy_db_path=legacy_db, target_db_path=target_db)
    assert stats_run_2 == stats_run_1
    with db.connection_factory.read_connection() as conn:
        snapshot_2 = [dict(r) for r in conn.execute("SELECT * FROM jobs ORDER BY id").fetchall()]
    assert snapshot_2 == snapshot_1

    sent1 = db.get_job_by_id("v1_sent_date")
    assert sent1 is not None
    assert sent1.pipeline_stage == PipelineStage.SENT
    assert sent1.status == JobStatus.APPROVED
    assert sent1.work_modality == WorkModality.HYBRID
    assert sent1.role_archetype == RoleArchetype.DOTNET_BACKEND
    assert sent1.salary_disclosed is True
    assert sent1.salary_range == "EUR 30k-35k"
    assert sent1.strengths == ["Strong C#"]
    assert sent1.weaknesses == ["Hybrid Porto"]
    assert sent1.mandatory_languages == ["English", "Portuguese"]
    assert sent1.notes == "Submitted via company site"
    assert sent1.applied_at == "2026-09-12 09:00:00"
    assert "Explain async/await" in sent1.interview_prep_guide

    sent2 = db.get_job_by_id("v1_sent_nodate")
    assert sent2 is not None
    assert sent2.pipeline_stage == PipelineStage.SENT
    assert sent2.applied_at != ""  # Auto-populated by lifecycle state machine.
    assert sent2.salary_disclosed is False
    assert sent2.salary_range == "Undisclosed"
    assert sent2.work_modality == WorkModality.REMOTE
    assert sent2.interview_prep_guide == "Review indexing basics."

    interview = db.get_job_by_id("v1_interview")
    assert interview is not None and interview.pipeline_stage == PipelineStage.INTERVIEW
    assert interview.role_archetype == RoleArchetype.AI_DATA_VISION

    offer = db.get_job_by_id("v1_offer")
    assert offer is not None and offer.pipeline_stage == PipelineStage.OFFER

    ready = db.get_job_by_id("v1_ready")
    assert ready is not None and ready.pipeline_stage == PipelineStage.READY_TO_APPLY

    quarantine = db.get_job_by_id("v1_quarantine")
    assert quarantine is not None and quarantine.pipeline_stage == PipelineStage.QUARANTINE

    rejected = db.get_job_by_id("v1_rejected")
    assert rejected is not None
    assert rejected.status == JobStatus.REJECTED
    assert rejected.archived is True
    assert rejected.pipeline_stage == PipelineStage.ARCHIVED


# ---------------------------------------------------------------------------
# jobs_repo.py tests
# ---------------------------------------------------------------------------


def test_jobs_repo_multi_cluster_dedup_expiry_and_status_transitions(
    repo_stack: tuple[
        SQLiteConnectionFactory,
        MigrationsRepository,
        JobsRepository,
        ApplicationsRepository,
        EvaluationCacheRepository,
    ],
    job_factory: Callable[..., JobRecord],
) -> None:
    _, _, jobs, _, _ = repo_stack

    fp1 = compute_job_fingerprint("AlphaCo", "Junior .NET Dev", "Portugal", "Porto")
    fp2 = compute_job_fingerprint("BetaCo", "Junior Python Dev", "Portugal", "Braga")

    # Cluster 1: keep SENT stage & longest description & merged sources.
    jobs.upsert(
        job_factory(
            id="c1_a",
            fingerprint_hash=fp1,
            source="SourceA",
            sources=["SourceA"],
            status=JobStatus.APPROVED,
            pipeline_stage=PipelineStage.TODO,
            description="Very long detailed job description for AlphaCo.",
            notes="Keep this note",
        ),
        deduplicate=False,
    )
    jobs.upsert(
        job_factory(
            id="c1_b",
            fingerprint_hash=fp1,
            source="SourceB",
            sources=["SourceB"],
            status=JobStatus.APPROVED,
            pipeline_stage=PipelineStage.SENT,
            description="Short.",
        ),
        deduplicate=False,
    )

    # Cluster 2: 3 duplicates collapsed in a single batched dedup call.
    jobs.upsert(
        job_factory(
            id="c2_a",
            fingerprint_hash=fp2,
            source="S1",
            sources=["S1"],
            status=JobStatus.PENDING,
            compatibility_score=50,
            description="Short.",
        ),
        deduplicate=False,
    )
    jobs.upsert(
        job_factory(
            id="c2_b",
            fingerprint_hash=fp2,
            source="S2",
            sources=["S2"],
            status=JobStatus.APPROVED,
            evaluated_by_llm=True,
            compatibility_score=84,
            description="Detailed BetaCo role.",
        ),
        deduplicate=False,
    )
    jobs.upsert(
        job_factory(
            id="c2_c",
            fingerprint_hash=fp2,
            source="S3",
            sources=["S3"],
            status=JobStatus.REJECTED,
            compatibility_score=20,
            description="Minimal.",
        ),
        deduplicate=False,
    )

    removed = jobs.deduplicate_fingerprints()
    assert removed == 3
    surv1 = jobs.get_by_fingerprint(fp1)
    assert surv1 is not None
    assert surv1.id == "c1_b"
    assert surv1.pipeline_stage == PipelineStage.SENT
    assert surv1.notes == "Keep this note"
    assert "Very long detailed" in surv1.description
    assert set(surv1.sources) == {"SourceA", "SourceB"}

    surv2 = jobs.get_by_fingerprint(fp2)
    assert surv2 is not None
    assert surv2.id == "c2_b"
    assert surv2.evaluated_by_llm is True
    assert set(surv2.sources) == {"S1", "S2", "S3"}

    # Sweeper & expiry protection for SENT/INTERVIEW/OFFER.
    sweeper_ids = [j.id for j in jobs.get_active_for_sweeper()]
    assert sweeper_ids == ["c2_b"]

    kept_sent = jobs.mark_expired("c1_b", reason="HTTP 404")
    assert kept_sent is not None and kept_sent.pipeline_stage == PipelineStage.SENT
    assert jobs.mark_expired("missing_id") is None

    expired_active = jobs.mark_expired("c2_b", reason="HTTP 410")
    assert expired_active is not None
    assert expired_active.status == JobStatus.REJECTED
    assert expired_active.archived is True
    assert expired_active.rejection_reason == "HTTP 410"

    # Batch expiry respects protected stages.
    jobs.upsert(
        job_factory(id="exp_ok", status=JobStatus.APPROVED, pipeline_stage=PipelineStage.TODO),
        deduplicate=False,
    )
    updated_count = jobs.mark_expired_batch(
        [("c1_b", "404"), ("exp_ok", "Expired batch"), ("", "ignored")]
    )
    assert updated_count == 1
    assert jobs.get_by_id("exp_ok") is not None
    assert jobs.get_by_id("exp_ok").archived is True  # type: ignore[union-attr]
    assert jobs.get_by_id("c1_b").pipeline_stage == PipelineStage.SENT  # type: ignore[union-attr]

    # transition_status helper.
    jobs.upsert(
        job_factory(id="st_1", status=JobStatus.PENDING, pipeline_stage=PipelineStage.TODO),
        deduplicate=False,
    )
    rejected = jobs.transition_status("st_1", JobStatus.REJECTED, rejection_reason="Bad fit")
    assert rejected is not None
    assert rejected.status == JobStatus.REJECTED
    assert rejected.archived is True
    assert rejected.rejection_reason == "Bad fit"


def test_jobs_repo_upsert_priority_special_tokens_like_escape_and_sqli_guard(
    repo_stack: tuple[
        SQLiteConnectionFactory,
        MigrationsRepository,
        JobsRepository,
        ApplicationsRepository,
        EvaluationCacheRepository,
    ],
    job_factory: Callable[..., JobRecord],
) -> None:
    _, _, jobs, _, _ = repo_stack
    jobs.upsert(
        job_factory(
            id="prio_id",
            url="https://example.com/prio-id",
            fingerprint_hash="fp_prio_id",
            title="Junior C++ Systems Engineer",
            company="SysCo",
            country="Portugal",
            source="100%_Source\\A",
            sources=["100%_Source\\A"],
            status=JobStatus.APPROVED,
            compatibility_score=80,
            description="Low-latency C++ and .NET integration services.",
        ),
        deduplicate=False,
    )
    jobs.upsert(
        job_factory(
            id="prio_url",
            url="https://example.com/prio-url",
            fingerprint_hash="fp_prio_url",
            title="Junior Python Developer",
            company="PyCo",
            country="Switzerland",
            source="Greenhouse",
            sources=["Greenhouse"],
            status=JobStatus.APPROVED,
            compatibility_score=75,
            description="Python APIs and PostgreSQL.",
        ),
        deduplicate=False,
    )

    # Matching id wins over url and fingerprint_hash.
    merged, is_new = jobs.upsert(
        job_factory(
            id="prio_id",
            url="https://example.com/prio-url",
            fingerprint_hash="fp_prio_url",
            title="Junior C++ Systems Engineer",
            status=JobStatus.APPROVED,
            source="MergedSrc",
            sources=["MergedSrc"],
            description="Short update.",
        ),
        deduplicate=True,
    )
    assert is_new is False
    assert merged.id == "prio_id"

    # Special token search handles C++ and .NET accurately.
    assert jobs.query_paginated(tab="active", search="C++").total == 1
    assert jobs.query_paginated(tab="active", search=".NET").total == 1
    assert jobs.query_paginated(tab="active", search="C#").total == 0

    # LIKE wildcard escaping treats %, _, and \ as literal characters.
    jobs.upsert(
        job_factory(
            id="like_esc",
            url="https://example.com/like-esc",
            fingerprint_hash="fp_like_esc",
            source="100%_Source\\Z",
            sources=["100%_Source\\Z"],
            status=JobStatus.APPROVED,
        ),
        deduplicate=False,
    )
    assert jobs.query_paginated(tab="active", source="100%_Source\\Z").total == 1
    assert jobs.query_paginated(tab="active", source="100%_Source").total == 2
    assert jobs.query_paginated(tab="active", source="%%%").total == 0
    assert jobs.query_paginated(tab="active", country="___").total == 0

    # SQL injection payloads in filters and sort_by are safely neutralized/rejected.
    evil_search = "Python' OR 1=1; DROP TABLE jobs; --"
    res = jobs.query_paginated(
        tab="active",
        search=evil_search,
        country="' OR '1'='1",
        source="' OR '1'='1",
        sort_by="id; DROP TABLE jobs; --",
    )
    assert res.total == 0
    assert jobs.get_by_id("prio_id") is not None

    with pytest.raises(ValueError, match="Unsupported sort_by key"):
        jobs.resolve_sort_clause("id; DROP TABLE jobs", strict=True)
    for key in ALLOWED_SORT_CLAUSES:
        assert jobs.resolve_sort_clause(key, strict=True) == ALLOWED_SORT_CLAUSES[key]


def test_jobs_repo_recalibrate_all_scores_demo_mode(
    repo_stack: tuple[
        SQLiteConnectionFactory,
        MigrationsRepository,
        JobsRepository,
        ApplicationsRepository,
        EvaluationCacheRepository,
    ],
    job_factory: Callable[..., JobRecord],
) -> None:
    _, migrations, jobs, _, _ = repo_stack
    jobs.upsert(
        job_factory(
            id="recal_1",
            status=JobStatus.APPROVED,
            compatibility_score=10,
            strategic_score=10,
            semantic_similarity=0.0,
        ),
        deduplicate=False,
    )
    hook_calls: list[str] = []

    def _hook() -> None:
        hook_calls.append("ran")
        migrations.backfill_publication_dates()
        migrations.backfill_location_tiers()

    summary = jobs.recalibrate_all_scores(demo_mode=True, pre_hook=_hook)
    assert hook_calls == ["ran"]
    assert summary["recalibrated_total"] == 1
    assert summary["approved_count"] == 1
    updated = jobs.get_by_id("recal_1")
    assert updated is not None and 0 < updated.compatibility_score <= 78


# ---------------------------------------------------------------------------
# applications_repo.py tests
# ---------------------------------------------------------------------------


def test_applications_repo_artifacts_stage_transitions_and_funnel(
    repo_stack: tuple[
        SQLiteConnectionFactory,
        MigrationsRepository,
        JobsRepository,
        ApplicationsRepository,
        EvaluationCacheRepository,
    ],
    job_factory: Callable[..., JobRecord],
) -> None:
    _, _, jobs, apps, _ = repo_stack
    for jid, arch, mod in (
        ("app_todo", RoleArchetype.DOTNET_BACKEND, WorkModality.HYBRID),
        ("app_sent", RoleArchetype.DOTNET_BACKEND, WorkModality.REMOTE),
        ("app_int", RoleArchetype.PYTHON_BACKEND_SYSTEMS, WorkModality.REMOTE),
        ("app_off", RoleArchetype.AI_DATA_VISION, WorkModality.HYBRID),
        ("app_rej", RoleArchetype.GENERAL_SOFTWARE_ENG, WorkModality.ONSITE),
    ):
        jobs.upsert(
            job_factory(
                id=jid,
                status=JobStatus.APPROVED,
                pipeline_stage=PipelineStage.TODO,
                role_archetype=arch,
                work_modality=mod,
                compatibility_score=80,
            ),
            deduplicate=False,
        )

    # Recording artifacts promotes TODO -> READY_TO_APPLY; clearing reverts to TODO.
    promoted = apps.record_artifacts(
        "app_todo",
        cv_path="applications/app_todo/cv.pdf",
        cover_letter_path="applications/app_todo/cl.pdf",
        application_dir="applications/app_todo",
        interview_prep_guide="Prep notes",
    )
    assert promoted is not None
    assert promoted.pipeline_stage == PipelineStage.READY_TO_APPLY
    assert promoted.interview_prep_guide == "Prep notes"

    reverted = apps.clear_artifacts("app_todo")
    assert reverted is not None
    assert reverted.pipeline_stage == PipelineStage.TODO
    assert reverted.cv_path == ""

    # Missing job returns None.
    assert apps.record_artifacts("nonexistent", cv_path="x.pdf") is None
    assert apps.clear_artifacts("nonexistent") is None
    assert apps.transition_stage("nonexistent", PipelineStage.SENT) is None

    # Re-promote app_todo to READY_TO_APPLY and advance others through funnel.
    apps.record_artifacts("app_todo", cv_path="applications/app_todo/cv.pdf")
    sent = apps.transition_stage("app_sent", PipelineStage.SENT, notes="Portal sent")
    assert sent is not None and sent.applied_at != ""
    # Recording artifacts on SENT must NOT downgrade stage.
    still_sent = apps.record_artifacts("app_sent", cv_path="applications/app_sent/cv.pdf")
    assert still_sent is not None and still_sent.pipeline_stage == PipelineStage.SENT

    apps.transition_stage("app_int", PipelineStage.INTERVIEW)
    apps.transition_stage("app_off", PipelineStage.OFFER)
    apps.transition_stage("app_rej", PipelineStage.EMPLOYER_REJECTED)

    listed = apps.list_applications()
    assert {r.id for r in listed} == {"app_todo", "app_sent", "app_int", "app_off"}
    assert [r.id for r in apps.list_applications(stages=[PipelineStage.OFFER])] == ["app_off"]
    assert apps.list_applications(stages=[]) == []

    kpis = apps.get_dashboard_kpis()
    assert kpis.total_jobs == 5
    assert kpis.ready_to_apply_count == 1
    assert kpis.sent_count == 1
    assert kpis.interview_count == 1
    assert kpis.offer_count == 1
    assert kpis.rejected_count == 1

    funnel = apps.get_funnel_analytics()
    assert funnel["total_tracked_applications"] == 4
    assert funnel["artifacts_generated_count"] == 2
    assert funnel["ready_to_apply_count"] == 1
    assert funnel["sent_count"] == 1
    assert funnel["interview_count"] == 1
    assert funnel["offer_count"] == 1
    assert funnel["employer_rejected_count"] == 1
    assert funnel["interview_conversion_rate"] == 0.5  # (1 interview + 1 offer) / 4 submitted
    assert funnel["offer_conversion_rate"] == 0.25  # 1 offer / 4 submitted
    assert funnel["by_archetype"][RoleArchetype.DOTNET_BACKEND.value] == 2
    assert funnel["by_modality"][WorkModality.REMOTE.value] == 2


# ---------------------------------------------------------------------------
# cache_repo.py tests
# ---------------------------------------------------------------------------


def test_cache_repo_crud_invalidate_prune_and_corrupted_json(
    repo_stack: tuple[
        SQLiteConnectionFactory,
        MigrationsRepository,
        JobsRepository,
        ApplicationsRepository,
        EvaluationCacheRepository,
    ],
) -> None:
    factory, _, _, _, cache = repo_stack
    assert cache.count() == 0
    assert cache.upsert("", "ollama", "qwen2.5:7b", {"a": 1}) is False

    assert cache.upsert("h1", "ollama", "qwen2.5:7b", {"b": 2, "a": 1}) is True
    assert cache.upsert("h2", "ollama", "qwen2.5:7b", {"k": "v2"}) is True
    assert cache.upsert("h3", "gemini", "gemini-2.5-flash", {"k": "v3"}) is True
    assert cache.count() == 3
    assert cache.get("h1", "ollama", "qwen2.5:7b") == {"a": 1, "b": 2}

    # Verify canonical JSON key ordering persisted.
    with factory.read_connection() as conn:
        raw = str(
            conn.execute(
                "SELECT payload_json FROM llm_evaluation_cache WHERE description_hash = 'h1'"
            ).fetchone()["payload_json"]
        )
    assert raw == '{"a": 1, "b": 2}'

    # Invalidate requires at least one filter.
    with pytest.raises(ValueError, match="at least one non-empty filter"):
        cache.invalidate()

    assert cache.invalidate(description_hash="h2") == 1
    assert cache.count() == 2

    # TTL pruning removes aged entries only.
    old_ts = (datetime.now(UTC) - timedelta(days=45)).strftime("%Y-%m-%d %H:%M:%S")
    with factory.transaction() as conn:
        conn.execute(
            "UPDATE llm_evaluation_cache SET created_at = ? WHERE description_hash = 'h1'",
            (old_ts,),
        )
    assert cache.prune(max_age_days=30) == 1
    assert cache.count() == 1
    assert cache.get("h1", "ollama", "qwen2.5:7b") is None

    # Capacity pruning keeps newest max_entries.
    cache.upsert("h4", "gemini", "gemini-2.5-flash", {"k": "v4"})
    cache.upsert("h5", "gemini", "gemini-2.5-flash", {"k": "v5"})
    assert cache.count() == 3
    assert cache.prune(max_age_days=None, max_entries=1) == 2
    assert cache.count() == 1
    assert cache.get("h5", "gemini", "gemini-2.5-flash") == {"k": "v5"}

    with pytest.raises(ValueError, match="max_age_days"):
        cache.prune(max_age_days=-1)
    with pytest.raises(ValueError, match="max_entries"):
        cache.prune(max_entries=-1)

    # Corrupted JSON degrades cleanly to None.
    with factory.transaction() as conn:
        conn.execute(
            "UPDATE llm_evaluation_cache SET payload_json = '{bad' WHERE description_hash = 'h5'"
        )
    assert cache.get("h5", "gemini", "gemini-2.5-flash") is None

    # Invalidate by evaluator + model and clear_all.
    assert cache.invalidate(evaluator="gemini", model_name="gemini-2.5-flash") == 1
    cache.upsert("h6", "ollama", "qwen2.5:7b", {"ok": True})
    assert cache.clear_all() == 1
    assert cache.count() == 0


# ---------------------------------------------------------------------------
# DatabaseManager facade parity tests
# ---------------------------------------------------------------------------


def test_database_manager_facade_parity_and_legacy_exports(
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
) -> None:
    assert hasattr(tmp_db, "db_path")
    assert hasattr(tmp_db, "_lock")
    assert isinstance(tmp_db.connection_factory, SQLiteConnectionFactory)
    assert isinstance(tmp_db.migrations_repo, MigrationsRepository)
    assert isinstance(tmp_db.jobs_repo, JobsRepository)
    assert isinstance(tmp_db.applications_repo, ApplicationsRepository)
    assert isinstance(tmp_db.cache_repo, EvaluationCacheRepository)

    for attr in (
        "_SCHEMA_SQL",
        "_UPSERT_SQL",
        "_JSON_LIST_COLUMNS",
        "_row_to_job_record",
        "_job_to_db_params",
        "_utc_now_str",
        "_safe_json_loads_list",
        "_normalize_modality_str",
        "_clamp_score",
        "_clamp_float",
        "_map_legacy_pipeline_stage",
        "_map_legacy_archetype",
    ):
        assert hasattr(db_module, attr), f"Missing backward-compatible export: {attr}"

    job = job_factory(id="fac_1", status=JobStatus.APPROVED, compatibility_score=82)
    persisted, is_new = tmp_db.upsert_job(job)
    assert is_new is True
    assert tmp_db.get_job_by_id("fac_1") == tmp_db.jobs_repo.get_by_id("fac_1")
    assert tmp_db.get_dashboard_kpis() == tmp_db.applications_repo.get_dashboard_kpis()
    assert tmp_db.query_jobs_paginated(tab="active", include_kpis=True).total == 1
    assert tmp_db._split_search_tokens("C# python") == tmp_db.jobs_repo.split_search_tokens(
        "C# python"
    )
    tmp_db.store_cached_llm_evaluation("fh1", "ollama", "qwen2.5:7b", {"ok": True})
    assert tmp_db.get_cached_llm_evaluation("fh1", "ollama", "qwen2.5:7b") == {"ok": True}
    assert tmp_db.get_pending_ai_count() == tmp_db.jobs_repo.get_pending_ai_count()
    assert [j.id for j in tmp_db.get_jobs_pending_ai()] == [persisted.id]
    assert [j.id for j in tmp_db.get_active_jobs_for_sweeper()] == [persisted.id]
    assert tmp_db.delete_job("fac_1") is True


# ---------------------------------------------------------------------------
# EXPLAIN QUERY PLAN assertions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "sql", "params", "expected_fragment", "forbid_temp_btree"),
    [
        (
            "get_by_id",
            "SELECT * FROM jobs WHERE id = ? LIMIT 1",
            ("j1",),
            "USING INDEX sqlite_autoindex_jobs_1",
            True,
        ),
        (
            "get_by_fingerprint",
            "SELECT * FROM jobs WHERE fingerprint_hash = ? LIMIT 1",
            ("fp1",),
            "USING INDEX idx_jobs_fingerprint",
            True,
        ),
        (
            "get_by_url",
            "SELECT * FROM jobs WHERE url = ? OR url = ? LIMIT 1",
            ("u1", "u2"),
            "USING INDEX idx_jobs_url",
            True,
        ),
        (
            "upsert_multi_index_or",
            "SELECT * FROM jobs WHERE id = ? OR url = ? OR fingerprint_hash = ? "
            "ORDER BY CASE WHEN id = ? THEN 0 WHEN url = ? THEN 1 ELSE 2 END LIMIT 1",
            ("j1", "u1", "fp1", "j1", "u1"),
            "MULTI-INDEX OR",
            False,
        ),
        (
            "cache_get",
            "SELECT payload_json FROM llm_evaluation_cache "
            "WHERE description_hash = ? AND evaluator = ? AND model_name = ? LIMIT 1",
            ("h", "e", "m"),
            "USING INDEX sqlite_autoindex_llm_evaluation_cache_1",
            True,
        ),
        (
            "cache_invalidate_evaluator_model",
            "DELETE FROM llm_evaluation_cache WHERE evaluator = ? AND model_name = ?",
            ("e", "m"),
            "USING INDEX idx_llm_cache_evaluator_model",
            True,
        ),
        (
            "cache_prune_age",
            "DELETE FROM llm_evaluation_cache WHERE created_at < ?",
            ("2026-01-01 00:00:00",),
            "USING INDEX idx_llm_cache_created_at",
            True,
        ),
        (
            "pending_ai_count",
            "SELECT COUNT(*) FROM jobs "
            "WHERE evaluated_by_llm = 0 AND archived = 0 AND incomplete_description = 0 "
            "AND status != 'REJECTED'",
            (),
            "USING INDEX idx_jobs_pending_ai_active",
            True,
        ),
        (
            "pending_ai_active",
            "SELECT * FROM jobs "
            "WHERE evaluated_by_llm = 0 AND archived = 0 AND incomplete_description = 0 "
            "AND status != 'REJECTED' ORDER BY compatibility_score DESC, discovered_at DESC LIMIT ?",
            (50,),
            "USING INDEX idx_jobs_pending_ai_active",
            True,
        ),
        (
            "pending_ai_all",
            "SELECT * FROM jobs WHERE evaluated_by_llm = 0 AND incomplete_description = 0 "
            "ORDER BY discovered_at DESC LIMIT ?",
            (50,),
            "USING INDEX idx_jobs_pending_ai_all",
            True,
        ),
        (
            "sweeper",
            "SELECT * FROM jobs WHERE archived = 0 AND status != 'REJECTED' "
            "AND pipeline_stage NOT IN ('SENT', 'INTERVIEW', 'OFFER') AND url LIKE 'http%' "
            "ORDER BY updated_at ASC LIMIT ?",
            (250,),
            "USING INDEX idx_jobs_sweeper",
            True,
        ),
        (
            "tab_active_date_desc",
            "SELECT j.* FROM jobs j WHERE j.status = 'APPROVED' AND j.archived = 0 "
            "AND j.pipeline_stage != 'QUARANTINE' "
            "ORDER BY j.publication_date DESC, j.compatibility_score DESC, j.discovered_at DESC "
            "LIMIT ? OFFSET ?",
            (25, 0),
            "USING INDEX idx_jobs_status_arch_date",
            True,
        ),
        (
            "tab_active_score_desc",
            "SELECT j.* FROM jobs j WHERE j.status = 'APPROVED' AND j.archived = 0 "
            "AND j.pipeline_stage != 'QUARANTINE' "
            "ORDER BY j.compatibility_score DESC, j.strategic_score DESC, j.publication_date DESC "
            "LIMIT ? OFFSET ?",
            (25, 0),
            "USING INDEX idx_jobs_status_arch_score",
            True,
        ),
        (
            "tab_todo_date_desc",
            "SELECT j.* FROM jobs j WHERE j.status = 'APPROVED' AND j.archived = 0 "
            "AND j.pipeline_stage = 'TODO' "
            "ORDER BY j.publication_date DESC, j.compatibility_score DESC, j.discovered_at DESC "
            "LIMIT ? OFFSET ?",
            (25, 0),
            "USING INDEX idx_jobs_pipeline_date",
            True,
        ),
        (
            "tab_todo_score_desc",
            "SELECT j.* FROM jobs j WHERE j.status = 'APPROVED' AND j.archived = 0 "
            "AND j.pipeline_stage = 'TODO' "
            "ORDER BY j.compatibility_score DESC, j.strategic_score DESC, j.publication_date DESC "
            "LIMIT ? OFFSET ?",
            (25, 0),
            "USING INDEX idx_jobs_status_arch_score",
            True,
        ),
        (
            "tab_high_match_score_desc",
            "SELECT j.* FROM jobs j WHERE j.status = 'APPROVED' AND j.archived = 0 "
            "AND j.compatibility_score >= 70 "
            "ORDER BY j.compatibility_score DESC, j.strategic_score DESC, j.publication_date DESC "
            "LIMIT ? OFFSET ?",
            (25, 0),
            "USING INDEX idx_jobs_status_arch_score",
            True,
        ),
        (
            "tab_ready_date_desc",
            "SELECT j.* FROM jobs j WHERE j.pipeline_stage = 'READY_TO_APPLY' AND j.archived = 0 "
            "ORDER BY j.publication_date DESC, j.compatibility_score DESC, j.discovered_at DESC "
            "LIMIT ? OFFSET ?",
            (25, 0),
            "USING INDEX idx_jobs_pipeline_date",
            True,
        ),
        (
            "tab_quarantine_date_desc",
            "SELECT j.* FROM jobs j WHERE j.pipeline_stage = 'QUARANTINE' AND j.archived = 0 "
            "ORDER BY j.publication_date DESC, j.compatibility_score DESC, j.discovered_at DESC "
            "LIMIT ? OFFSET ?",
            (25, 0),
            "USING INDEX idx_jobs_pipeline_date",
            True,
        ),
        (
            "tab_archived_date_desc",
            "SELECT j.* FROM jobs j WHERE j.archived = 1 "
            "ORDER BY j.publication_date DESC, j.compatibility_score DESC, j.discovered_at DESC "
            "LIMIT ? OFFSET ?",
            (25, 0),
            "USING INDEX idx_jobs_archived_date",
            True,
        ),
        (
            "tab_pending_date_desc",
            "SELECT j.* FROM jobs j WHERE j.status = 'PENDING' AND j.archived = 0 "
            "ORDER BY j.publication_date DESC, j.compatibility_score DESC, j.discovered_at DESC "
            "LIMIT ? OFFSET ?",
            (25, 0),
            "USING INDEX idx_jobs_status_arch_date",
            True,
        ),
        (
            "list_applications_single_stage",
            "SELECT * FROM jobs WHERE pipeline_stage IN ('SENT') ORDER BY updated_at DESC LIMIT ?",
            (100,),
            "USING INDEX idx_jobs_pipeline_updated",
            True,
        ),
        (
            "fts_search",
            "SELECT j.* FROM jobs j INNER JOIN jobs_fts f ON j.rowid = f.rowid "
            "WHERE j.status = 'APPROVED' AND j.archived = 0 AND jobs_fts MATCH ? "
            "ORDER BY j.publication_date DESC LIMIT ? OFFSET ?",
            ('"python"*', 25, 0),
            "VIRTUAL TABLE INDEX",
            True,
        ),
    ],
)
def test_hot_queries_use_indexes_without_full_table_scans(
    repo_stack: tuple[
        SQLiteConnectionFactory,
        MigrationsRepository,
        JobsRepository,
        ApplicationsRepository,
        EvaluationCacheRepository,
    ],
    name: str,
    sql: str,
    params: tuple[Any, ...],
    expected_fragment: str,
    forbid_temp_btree: bool,
) -> None:
    factory, *_ = repo_stack
    details = factory.explain_query_plan(sql, params)
    joined = " | ".join(details)
    assert expected_fragment in joined, f"[{name}] unexpected plan: {details}"
    for forbidden_scan in ("SCAN jobs", "SCAN j", "SCAN llm_evaluation_cache"):
        assert forbidden_scan not in joined or "USING COVERING INDEX" in joined, (
            f"[{name}] full table scan detected: {details}"
        )
    if forbid_temp_btree:
        assert "USE TEMP B-TREE" not in joined, f"[{name}] unexpected temp B-tree: {details}"


# ---------------------------------------------------------------------------
# Multi-threaded SQLite WAL concurrent read/write stress test
# ---------------------------------------------------------------------------


def test_wal_concurrent_read_write_stress_zero_locked_errors(
    tmp_path: Path,
    job_factory: Callable[..., JobRecord],
) -> None:
    db_path = tmp_path / "wal_stress.db"
    bootstrap_db = DatabaseManager(db_path)
    bootstrap_db.upsert_job(
        job_factory(id="seed_0", status=JobStatus.APPROVED, compatibility_score=80),
        deduplicate=False,
    )

    num_writers = 4
    num_readers = 4
    writes_per_thread = 25
    reads_per_thread = 40
    barrier = threading.Barrier(num_writers + num_readers)
    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    def _record_error(exc: BaseException) -> None:
        with errors_lock:
            errors.append(exc)

    def _writer(worker_id: int) -> None:
        try:
            # Separate DatabaseManager instances exercise cross-connection SQLite WAL locking.
            local_db = DatabaseManager(db_path)
            barrier.wait(timeout=10.0)
            for i in range(writes_per_thread):
                jid = f"w{worker_id}_j{i}"
                rec = job_factory(
                    id=jid,
                    fingerprint_hash=f"fp_{jid}",
                    url=f"https://example.com/stress/{jid}",
                    title=f"Junior Engineer {worker_id}-{i}",
                    company=f"StressCo {worker_id}",
                    status=JobStatus.APPROVED,
                    compatibility_score=60 + (i % 30),
                )
                local_db.upsert_job(rec, deduplicate=True)
                local_db.update_job(jid, {"notes": f"updated-{i}"})
                if i % 5 == 0:
                    local_db.applications_repo.transition_stage(jid, PipelineStage.SENT)
                local_db.store_cached_llm_evaluation(
                    f"hash_{jid}", "ollama", "qwen2.5:7b", {"worker": worker_id, "idx": i}
                )
        except BaseException as exc:  # pragma: no cover - captured for assertion
            _record_error(exc)

    def _reader(worker_id: int) -> None:
        try:
            local_db = DatabaseManager(db_path)
            barrier.wait(timeout=10.0)
            for i in range(reads_per_thread):
                kpis = local_db.get_dashboard_kpis()
                assert kpis.total_jobs >= 1
                page = local_db.query_jobs_paginated(
                    tab="active",
                    sort_by="score" if i % 2 == 0 else "date_desc",
                    page=1,
                    page_size=10,
                )
                assert page.total >= 1
                _ = local_db.get_job_by_id("seed_0")
                _ = local_db.get_cached_llm_evaluation(
                    f"hash_w{worker_id % num_writers}_j{i % writes_per_thread}",
                    "ollama",
                    "qwen2.5:7b",
                )
        except BaseException as exc:  # pragma: no cover - captured for assertion
            _record_error(exc)

    threads = [
        *[threading.Thread(target=_writer, args=(idx,)) for idx in range(num_writers)],
        *[threading.Thread(target=_reader, args=(idx,)) for idx in range(num_readers)],
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60.0)
        assert not t.is_alive(), "Stress thread hung waiting on SQLite WAL lock."

    assert errors == [], f"Unexpected concurrent WAL errors: {errors}"

    with bootstrap_db.connection_factory.read_connection() as conn:
        integrity = str(conn.execute("PRAGMA integrity_check;").fetchone()[0]).lower()
        assert integrity == "ok"
        job_count = int(conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
    assert job_count == 1 + num_writers * writes_per_thread
    assert bootstrap_db.cache_repo.count() == num_writers * writes_per_thread


@pytest.fixture(scope="module", autouse=True)
def _verify_real_db_untouched_across_suite() -> Iterator[None]:
    """Assert data/ats_platform.db is never modified while test_repositories.py runs."""
    before_hash = _sha256_or_none(_REAL_DB_PATH)
    yield
    assert _sha256_or_none(_REAL_DB_PATH) == before_hash


def test_real_database_remains_untouched(job_factory: Callable[..., JobRecord]) -> None:
    before = _sha256_or_none(_REAL_DB_PATH)
    default_db = DatabaseManager()
    assert default_db.db_path.resolve() != _REAL_DB_PATH
    default_db.upsert_job(job_factory(id="guard_probe"))
    default_db.store_cached_llm_evaluation("guard_h", "ollama", "qwen2.5:7b", {"probe": True})
    after = _sha256_or_none(_REAL_DB_PATH)
    assert before == after


def test_cache_repo_stats_and_count_prunable_parity(
    repo_stack: tuple[
        SQLiteConnectionFactory,
        MigrationsRepository,
        JobsRepository,
        ApplicationsRepository,
        EvaluationCacheRepository,
    ],
) -> None:
    factory, _, _, _, cache = repo_stack
    empty_stats = cache.get_stats()
    assert empty_stats == {"total_entries": 0, "breakdown": []}

    now = datetime.now(UTC)
    entries = [
        ("p_old_1", "ollama", "qwen2.5:7b", now - timedelta(days=40)),
        ("p_old_2", "gemini", "gemini-2.5-flash", now - timedelta(days=15)),
        ("p_mid_1", "ollama", "qwen2.5:7b", now - timedelta(days=3)),
        ("p_new_1", "ollama", "qwen2.5:7b", now - timedelta(days=1)),
        ("p_new_2", "gemini", "gemini-2.5-flash", now),
    ]
    with factory.transaction() as conn:
        for h, evaluator, model, ts in entries:
            conn.execute(
                """
                INSERT INTO llm_evaluation_cache (
                    description_hash, evaluator, model_name, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (h, evaluator, model, '{"ok": true}', ts.strftime("%Y-%m-%d %H:%M:%S")),
            )

    stats = cache.get_stats()
    assert stats["total_entries"] == 5
    assert stats["breakdown"] == [
        {"evaluator": "gemini", "model_name": "gemini-2.5-flash", "count": 2},
        {"evaluator": "ollama", "model_name": "qwen2.5:7b", "count": 3},
    ]

    with pytest.raises(ValueError, match="max_age_days"):
        cache.count_prunable(max_age_days=-1)
    with pytest.raises(ValueError, match="max_entries"):
        cache.count_prunable(max_entries=-1)

    assert cache.count_prunable(max_age_days=30, max_entries=None) == 1
    assert cache.count_prunable(max_age_days=None, max_entries=2) == 3
    assert cache.count_prunable(max_age_days=10, max_entries=2) == 3
    assert cache.count() == 5

    deleted = cache.prune(max_age_days=10, max_entries=2)
    assert deleted == 3
    assert cache.count() == 2
