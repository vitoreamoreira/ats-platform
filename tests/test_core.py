from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from ats_platform.core import config
from ats_platform.core.db import DatabaseManager, migrate_legacy_sqlite_db
from ats_platform.core.schemas import (
    JobRecord,
    JobStatus,
    LLMJobExtraction,
    PipelineStage,
    WorkModality,
)
from ats_platform.core.text_cleaner import (
    clean_description_boilerplate,
    clean_html_description,
    compute_description_hash,
    compute_job_fingerprint,
    compute_location_tier,
    generate_job_id,
    normalize_publication_date,
    normalize_text,
    normalize_url,
)

# ---------------------------------------------------------------------------
# Config loader tests
# ---------------------------------------------------------------------------


def test_load_candidate_profile_demo_enriches_defaults() -> None:
    profile = config.load_candidate_profile(demo_mode=True)
    assert isinstance(profile["skill_whitelist"], list)
    assert len(profile["skill_whitelist"]) > 0
    assert isinstance(profile["skill_equivalences"], dict)
    assert "c#" in profile["skill_equivalences"]


def test_enrich_profile_defaults_minimal_dict() -> None:
    minimal: dict[str, object] = {
        "technical_skills": {
            "whitelist_languages": ["Python", "C#"],
            "whitelist_systems": ["Linux", "Python"],
        }
    }
    enriched = config._enrich_profile_defaults(minimal)
    assert enriched["skill_whitelist"][:3] == ["Python", "C#", "Linux"]
    assert "TensorFlow" in enriched["skill_whitelist"]
    assert "sql" in enriched["skill_equivalences"]


def test_load_candidate_profile_fail_closed_when_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "does_not_exist.json"
    monkeypatch.setattr(config, "CANDIDATE_PROFILE_PATH", missing)
    with pytest.raises(FileNotFoundError, match="candidate_profile"):
        config.load_candidate_profile(demo_mode=False)


def test_load_evaluation_criteria_demo_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demo = config.load_evaluation_criteria(demo_mode=True)
    assert "tech_domains" in demo
    assert "max_experience_years" in demo

    monkeypatch.setattr(config, "EVALUATION_CRITERIA_PATH", tmp_path / "missing_criteria.json")
    fallback = config.load_evaluation_criteria(demo_mode=False)
    assert fallback["min_approval_score"] == demo["min_approval_score"]


def test_load_dotenv_file_parses_and_preserves_existing_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment line",
                "",
                "ATS_TEST_QUOTED='hello world'",
                'ATS_TEST_DOUBLE="quoted-value"',
                "ATS_TEST_PLAIN=plain123",
                "ATS_TEST_EXISTING=from_file",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("ATS_TEST_QUOTED", raising=False)
    monkeypatch.delenv("ATS_TEST_DOUBLE", raising=False)
    monkeypatch.delenv("ATS_TEST_PLAIN", raising=False)
    monkeypatch.setenv("ATS_TEST_EXISTING", "already_set")

    config._load_dotenv_file(env_file)

    assert config.os.environ["ATS_TEST_QUOTED"] == "hello world"
    assert config.os.environ["ATS_TEST_DOUBLE"] == "quoted-value"
    assert config.os.environ["ATS_TEST_PLAIN"] == "plain123"
    assert config.os.environ["ATS_TEST_EXISTING"] == "already_set"


# ---------------------------------------------------------------------------
# Text cleaner tests
# ---------------------------------------------------------------------------


def test_normalize_text_handles_diacritics_and_none() -> None:
    assert normalize_text(None) == ""
    assert normalize_text("  São   João  —  Híbrido! ") == "sao joao — hibrido!"


def test_clean_html_and_boilerplate_removal() -> None:
    raw = (
        "<div><h1>Role</h1><script>alert(1)</script><style>.a{}</style>"
        "<p>Build Python &amp; SQL services.</p>"
        "<p>We are an equal opportunity employer without regard to race.</p>"
        "<p>Apply now</p></div>"
    )
    plain = clean_html_description(raw)
    assert "alert(1)" not in plain
    assert ".a{}" not in plain
    assert "Build Python & SQL services." in plain

    cleaned = clean_description_boilerplate(raw)
    assert "equal opportunity employer" not in cleaned.lower()
    assert "apply now" not in cleaned.lower()
    assert "Build Python & SQL services." in cleaned


def test_normalize_url_strips_tracking_and_sorts_params() -> None:
    raw = (
        "HTTPS://Example.COM/jobs/123/?utm_source=linkedin&b=2&fbclid=xyz"
        "&gh_src=abc&lever-source=foo&a=1"
    )
    assert normalize_url(raw) == "https://example.com/jobs/123?a=1&b=2"
    assert normalize_url("") == ""


@pytest.mark.parametrize(
    ("country", "location", "expected"),
    [
        ("Portugal", "Porto", "PT_NORTH"),
        ("Portugal", "Braga, Portugal", "PT_NORTH"),
        ("Portugal", "Lisbon", "PT_DISTANT"),
        ("Portugal", "Remote - Portugal", "PT_REMOTE"),
        ("Germany", "Remote EMEA", "EU_REMOTE"),
        ("Switzerland", "Zurich", "EUROPE"),
        ("USA", "Remote Worldwide", "GLOBAL_REMOTE"),
        ("USA", "New York", "EXTRA_EUROPE"),
    ],
)
def test_compute_location_tier(country: str, location: str, expected: str) -> None:
    assert compute_location_tier(country, location) == expected


def test_fingerprint_and_job_id_determinism() -> None:
    fp1 = compute_job_fingerprint(
        "Acme Tech Lda", "Junior .NET Developer (M/F) - Porto", "Portugal", "Porto"
    )
    fp2 = compute_job_fingerprint(
        "Acme Tech", "Junior .NET Developer", "Portugal", "Porto, Portugal"
    )
    assert fp1 == fp2
    assert len(fp1) == 24

    id_url = generate_job_id("https://example.com/job/1?utm_source=x", fp1)
    id_same = generate_job_id("https://example.com/job/1/", fp2)
    assert id_url == id_same
    assert len(id_url) == 12
    assert generate_job_id("", fp1) == generate_job_id(None, fp1)


def test_normalize_publication_date_formats() -> None:
    assert normalize_publication_date("2026-10-15T14:30:00Z") == "2026-10-15 14:30:00"
    assert normalize_publication_date("29/09/2026") == "2026-09-29 00:00:00"
    assert normalize_publication_date("05-11-2026") == "2026-11-05 00:00:00"
    assert len(normalize_publication_date("today")) == 19
    assert len(normalize_publication_date("yesterday")) == 19
    assert len(normalize_publication_date("há 2 dias")) == 19
    assert len(normalize_publication_date("3 hours ago")) == 19
    assert len(normalize_publication_date("1 week ago")) == 19
    assert normalize_publication_date("undisclosed", "2026-08-01") == "2026-08-01 00:00:00"
    assert len(normalize_publication_date("nan")) == 19


# ---------------------------------------------------------------------------
# Pydantic schemas tests
# ---------------------------------------------------------------------------


def test_llm_job_extraction_validation_and_extra_ignore() -> None:
    ext = LLMJobExtraction.model_validate(
        {"mandatory_skills": ["C#", "SQL"], "unknown_extra_field": "ignored"}
    )
    assert ext.mandatory_skills == ["C#", "SQL"]
    assert ext.work_modality == WorkModality.UNKNOWN
    assert ext.detected_min_years == 0.0

    with pytest.raises(ValidationError):
        LLMJobExtraction(detected_min_years=-1.0)
    with pytest.raises(ValidationError):
        LLMJobExtraction(detected_min_years=31.0)


@pytest.mark.parametrize(
    "active_stage",
    [PipelineStage.SENT, PipelineStage.INTERVIEW, PipelineStage.OFFER],
)
def test_job_record_active_stages_force_approved_unarchived(
    job_factory: Callable[..., JobRecord],
    active_stage: PipelineStage,
) -> None:
    job = job_factory(
        status=JobStatus.REJECTED,
        archived=True,
        incomplete_description=True,
        pipeline_stage=active_stage,
        applied_at="",
    ).resolve_lifecycle_state()

    assert job.status == JobStatus.APPROVED
    assert job.archived is False
    assert job.incomplete_description is False
    if active_stage == PipelineStage.SENT:
        assert job.applied_at != ""


def test_job_record_lifecycle_transitions(job_factory: Callable[..., JobRecord]) -> None:
    emp_rej = job_factory(pipeline_stage=PipelineStage.EMPLOYER_REJECTED).resolve_lifecycle_state()
    assert emp_rej.status == JobStatus.REJECTED
    assert emp_rej.pipeline_stage == PipelineStage.ARCHIVED
    assert emp_rej.archived is True
    assert emp_rej.rejection_reason != ""

    quarantined = job_factory(
        status=JobStatus.APPROVED, incomplete_description=True
    ).resolve_lifecycle_state()
    assert quarantined.pipeline_stage == PipelineStage.QUARANTINE
    assert quarantined.archived is False

    rejected = job_factory(status=JobStatus.REJECTED).resolve_lifecycle_state()
    assert rejected.archived is True
    assert rejected.pipeline_stage == PipelineStage.ARCHIVED

    unarchived_todo = job_factory(
        status=JobStatus.APPROVED,
        pipeline_stage=PipelineStage.ARCHIVED,
        archived=False,
    ).resolve_lifecycle_state()
    assert unarchived_todo.pipeline_stage == PipelineStage.TODO

    unarchived_ready = job_factory(
        status=JobStatus.APPROVED,
        pipeline_stage=PipelineStage.ARCHIVED,
        archived=False,
        cv_path="/tmp/cv.pdf",
    ).resolve_lifecycle_state()
    assert unarchived_ready.pipeline_stage == PipelineStage.READY_TO_APPLY


# ---------------------------------------------------------------------------
# SQLite DatabaseManager tests
# ---------------------------------------------------------------------------


def test_db_initializes_wal_indexes_and_fts5(tmp_db: DatabaseManager) -> None:
    with tmp_db.get_connection() as conn:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        assert mode == "wal"

        indexes = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='jobs'"
            ).fetchall()
        }
        expected_indexes = {
            "idx_jobs_filter_sort",
            "idx_jobs_fingerprint",
            "idx_jobs_eval_llm",
            "idx_jobs_pipeline",
            "idx_jobs_pub_date",
            "idx_jobs_location_tier",
        }
        assert expected_indexes.issubset(indexes)

        fts_row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='jobs_fts'"
        ).fetchone()
        assert fts_row is not None


def test_db_schema_migration_adds_missing_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "old_schema.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                fingerprint_hash TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                company TEXT NOT NULL,
                location TEXT NOT NULL DEFAULT 'Remote',
                country TEXT NOT NULL DEFAULT 'Portugal',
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
                discovered_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    migrated = DatabaseManager(db_path)
    with migrated.get_connection() as check_conn:
        cols = {str(r[1]) for r in check_conn.execute("PRAGMA table_info(jobs)").fetchall()}
        assert "publication_date" in cols
        assert "location_tier" in cols


def test_db_crud_and_cross_board_deduplication(
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
) -> None:
    fp = compute_job_fingerprint("Acme Tech Lda", "Junior .NET Developer", "Portugal", "Porto")
    j1 = job_factory(
        id="dup1",
        fingerprint_hash=fp,
        company="Acme Tech Lda",
        url="https://linkedin.com/jobs/1?utm_source=test",
        source="LinkedIn",
        sources=["LinkedIn"],
        status=JobStatus.APPROVED,
        pipeline_stage=PipelineStage.SENT,
        notes="Applied on company portal",
        description="Short desc.",
    )
    persisted, is_new = tmp_db.upsert_job(j1, deduplicate=True)
    assert is_new is True
    assert tmp_db.get_job_by_id("dup1") is not None
    assert tmp_db.get_job_by_fingerprint(fp) is not None
    assert tmp_db.get_job_by_url("https://linkedin.com/jobs/1/") is not None

    j2 = job_factory(
        id="dup2",
        fingerprint_hash=fp,
        company="Acme Tech",
        url="https://greenhouse.io/jobs/1",
        source="Greenhouse",
        sources=["Greenhouse"],
        status=JobStatus.APPROVED,
        pipeline_stage=PipelineStage.TODO,
        description="Much richer description with C#, ASP.NET Core, SQL Server, Git, and Linux.",
    )
    merged, is_new_2 = tmp_db.upsert_job(j2, deduplicate=True)
    assert is_new_2 is False
    assert merged.id == persisted.id
    assert set(merged.sources) == {"LinkedIn", "Greenhouse"}
    assert merged.pipeline_stage == PipelineStage.SENT
    assert merged.notes == "Applied on company portal"
    assert "Much richer description" in merged.description

    updated = tmp_db.update_job("dup1", {"notes": "Updated note"})
    assert updated is not None
    assert updated.notes == "Updated note"

    assert tmp_db.delete_job("dup1") is True
    assert tmp_db.delete_job("dup1") is False
    assert tmp_db.get_job_by_id("dup1") is None


def test_db_deduplicate_fingerprints_and_backfills(
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
) -> None:
    fp = compute_job_fingerprint("BetaCorp", "Junior Python Developer", "Portugal", "Braga")
    r1 = job_factory(
        id="fp1",
        fingerprint_hash=fp,
        title="Junior Python Developer",
        company="BetaCorp",
        location="Braga",
        source="Lever",
        sources=["Lever"],
        status=JobStatus.APPROVED,
        pipeline_stage=PipelineStage.TODO,
        notes="",
    )
    r2 = job_factory(
        id="fp2",
        fingerprint_hash=fp,
        title="Junior Python Developer",
        company="BetaCorp",
        location="Braga",
        source="Ashby",
        sources=["Ashby"],
        status=JobStatus.APPROVED,
        pipeline_stage=PipelineStage.INTERVIEW,
        notes="Interview scheduled",
    )
    tmp_db.upsert_job(r1, deduplicate=False)
    tmp_db.upsert_job(r2, deduplicate=False)

    removed = tmp_db.deduplicate_fingerprints()
    assert removed == 1
    survivor = tmp_db.get_job_by_fingerprint(fp)
    assert survivor is not None
    assert survivor.pipeline_stage == PipelineStage.INTERVIEW
    assert survivor.notes == "Interview scheduled"
    assert set(survivor.sources) == {"Lever", "Ashby"}

    with tmp_db.get_connection() as conn:
        conn.execute(
            "UPDATE jobs SET location_tier = '', publication_date = '29/09/2026' WHERE id = ?",
            (survivor.id,),
        )
    assert tmp_db.backfill_location_tiers() == 1
    assert tmp_db.backfill_publication_dates() == 1
    with tmp_db.get_connection() as conn:
        row = conn.execute(
            "SELECT location_tier, publication_date FROM jobs WHERE id = ?",
            (survivor.id,),
        ).fetchone()
        assert row["location_tier"] == "PT_NORTH"
        assert row["publication_date"] == "2026-09-29 00:00:00"


def test_db_queries_kpis_fts_and_special_tokens(
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
) -> None:
    csharp_job = job_factory(
        id="q_cs",
        title="Junior C# Developer",
        company="PortoSoft",
        location="Porto",
        country="Portugal",
        work_modality=WorkModality.HYBRID,
        status=JobStatus.APPROVED,
        pipeline_stage=PipelineStage.TODO,
        compatibility_score=84,
        evaluated_by_llm=True,
        matched_skills=["C#", ".NET"],
        interview_prep_guide="Secret prep guide omitted in list",
        description="Build C# ASP.NET Core services in Porto.",
    )
    cloud_job = job_factory(
        id="q_cloud",
        title="Junior Cloud Coordinator",
        company="CloudCorp",
        location="Porto",
        country="Portugal",
        work_modality=WorkModality.REMOTE,
        status=JobStatus.APPROVED,
        pipeline_stage=PipelineStage.READY_TO_APPLY,
        compatibility_score=62,
        evaluated_by_llm=False,
        matched_skills=["Linux"],
        description="Coordinate cloud deployments.",
    )
    quarantine_job = job_factory(
        id="q_quar",
        title="Graduate Data Engineer",
        company="DataLab",
        location="Zurich",
        country="Switzerland",
        status=JobStatus.APPROVED,
        incomplete_description=True,
        description="Short.",
    )
    for rec in (csharp_job, cloud_job, quarantine_job):
        tmp_db.upsert_job(rec, deduplicate=False)

    kpis = tmp_db.get_dashboard_kpis()
    assert kpis.total_jobs == 3
    assert kpis.approved_active == 2
    assert kpis.todo_count == 1
    assert kpis.high_match_count == 1
    assert kpis.ready_to_apply_count == 1
    assert kpis.quarantine_count == 1
    assert kpis.evaluated_llm_count == 1
    assert kpis.pending_ai_count == 1
    assert tmp_db.get_pending_ai_count() == 1
    assert [j.id for j in tmp_db.get_jobs_pending_ai()] == ["q_cloud"]
    assert {j.id for j in tmp_db.get_active_jobs_for_sweeper()} == {"q_cs", "q_cloud", "q_quar"}

    res = tmp_db.query_jobs_paginated(tab="active", search="C#", include_kpis=True)
    assert res.total == 1
    assert res.items[0]["id"] == "q_cs"
    assert "description" not in res.items[0]
    assert "interview_prep_guide" not in res.items[0]
    assert res.kpis is not None
    assert res.kpis.total_jobs == 3

    high = tmp_db.query_jobs_paginated(tab="high_match", min_score=80, modality="HYBRID")
    assert [item["id"] for item in high.items] == ["q_cs"]

    quar = tmp_db.query_jobs_paginated(tab="quarantine")
    assert [item["id"] for item in quar.items] == ["q_quar"]


def test_migrate_legacy_sqlite_db_missing_source_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Legacy SQLite database not found"):
        migrate_legacy_sqlite_db(
            legacy_db_path=tmp_path / "missing_legacy.db",
            target_db_path=tmp_path / "target.db",
        )


def test_single_source_north_portugal_locations_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    example_locs = config.get_north_portugal_locations(demo_mode=True)
    assert "porto" in example_locs
    assert "espinho" in example_locs
    assert "barcelos" in example_locs
    assert "baiao" in example_locs
    assert len(example_locs) == len(set(example_locs))

    runtime_criteria = tmp_path / "evaluation_criteria.json"
    runtime_criteria.write_text(
        '{"geographic_rules": {"north_districts_portugal": ["São João da Madeira", "Porto", "porto"]}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "EVALUATION_CRITERIA_PATH", runtime_criteria)
    assert config.get_north_portugal_locations() == ("sao joao da madeira", "porto")
    assert compute_location_tier("Portugal", "São João da Madeira") == "PT_NORTH"

    # Missing key -> safe minimal fallback
    runtime_criteria.write_text('{"geographic_rules": {}}', encoding="utf-8")
    assert config.get_north_portugal_locations() == config._DEFAULT_NORTH_PT_LOCATIONS

    # Empty list -> safe minimal fallback
    runtime_criteria.write_text(
        '{"geographic_rules": {"north_districts_portugal": []}}',
        encoding="utf-8",
    )
    assert config.get_north_portugal_locations() == config._DEFAULT_NORTH_PT_LOCATIONS

    # Invalid JSON -> safe minimal fallback
    runtime_criteria.write_text("{not valid json", encoding="utf-8")
    assert config.get_north_portugal_locations() == config._DEFAULT_NORTH_PT_LOCATIONS


def test_hybrid_funnel_config_helpers_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_MIN_LOCAL_SCORE", raising=False)
    monkeypatch.delenv("GEMINI_ENABLE_SEARCH_GROUNDING", raising=False)

    assert config.get_gemini_min_local_score() == 70
    assert config.get_gemini_min_local_score({"gemini_min_local_score": 82}) == 82
    assert config.get_gemini_min_local_score({"gemini_min_local_score": 150}) == 100
    assert config.get_gemini_min_local_score({"gemini_min_local_score": -5}) == 0
    assert config.get_gemini_min_local_score({"gemini_min_local_score": True}) == 70

    monkeypatch.setenv("GEMINI_MIN_LOCAL_SCORE", "64")
    assert config.get_gemini_min_local_score({"gemini_min_local_score": 88}) == 64

    assert config.is_gemini_search_grounding_enabled() is False
    assert config.is_gemini_search_grounding_enabled({"gemini_enable_search_grounding": True})
    monkeypatch.setenv("GEMINI_ENABLE_SEARCH_GROUNDING", "false")
    assert (
        config.is_gemini_search_grounding_enabled({"gemini_enable_search_grounding": True}) is False
    )
    monkeypatch.setenv("GEMINI_ENABLE_SEARCH_GROUNDING", "true")
    assert (
        config.is_gemini_search_grounding_enabled({"gemini_enable_search_grounding": False}) is True
    )


def test_compute_description_hash_normalization_and_sensitivity() -> None:
    h1 = compute_description_hash(
        "Junior .NET Developer",
        "Acme Tech",
        "<p>Build C# &amp; SQL APIs in Porto.</p><p>We are an equal opportunity employer.</p>",
    )
    h2 = compute_description_hash(
        "  junior   .net developer ",
        "ACME TECH",
        "Build C# & SQL APIs in Pôrto.\nApply now",
    )
    h3 = compute_description_hash(
        "Junior Python Developer",
        "Acme Tech",
        "Build C# & SQL APIs in Porto.",
    )
    assert len(h1) == 64
    assert h1 == h2
    assert h1 != h3


def test_db_llm_evaluation_cache_table_and_crud(tmp_db: DatabaseManager) -> None:
    # Calling init_schema again must remain idempotent
    tmp_db.init_schema()
    with tmp_db.get_connection() as conn:
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='llm_evaluation_cache'"
        ).fetchone()
        assert tbl is not None

    desc_hash = "a" * 64
    assert tmp_db.get_cached_llm_evaluation(desc_hash, "ollama", "qwen2.5:7b") is None
    assert tmp_db.get_cached_llm_evaluation("", "ollama", "qwen2.5:7b") is None

    payload_v1 = {"mandatory_skills": ["C#", "SQL"], "primary_stack": "C# / SQL"}
    tmp_db.store_cached_llm_evaluation(desc_hash, "ollama", "qwen2.5:7b", payload_v1)
    assert tmp_db.get_cached_llm_evaluation(desc_hash, "ollama", "qwen2.5:7b") == payload_v1
    assert tmp_db.get_cached_llm_evaluation(desc_hash, "gemini", "gemini-2.5-flash") is None

    payload_v2 = {"mandatory_skills": ["C#", ".NET"], "primary_stack": "C# / .NET"}
    tmp_db.store_cached_llm_evaluation(desc_hash, "ollama", "qwen2.5:7b", payload_v2)
    assert tmp_db.get_cached_llm_evaluation(desc_hash, "ollama", "qwen2.5:7b") == payload_v2

    # Corrupted JSON degrades cleanly to None
    with tmp_db.get_connection() as conn:
        conn.execute(
            "UPDATE llm_evaluation_cache SET payload_json = ? WHERE description_hash = ?",
            ("{bad json", desc_hash),
        )
    assert tmp_db.get_cached_llm_evaluation(desc_hash, "ollama", "qwen2.5:7b") is None


def test_get_gemini_max_calls_per_run_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_MAX_CALLS_PER_RUN", raising=False)
    assert config.get_gemini_max_calls_per_run() == 25
    assert config.get_gemini_max_calls_per_run({"gemini_max_calls_per_run": 10}) == 10
    assert config.get_gemini_max_calls_per_run({"gemini_max_calls_per_run": "7"}) == 7
    assert config.get_gemini_max_calls_per_run({"gemini_max_calls_per_run": -3}) == 0
    assert config.get_gemini_max_calls_per_run({"gemini_max_calls_per_run": True}) == 25

    monkeypatch.setenv("GEMINI_MAX_CALLS_PER_RUN", "4")
    assert config.get_gemini_max_calls_per_run({"gemini_max_calls_per_run": 99}) == 4

    monkeypatch.setenv("GEMINI_MAX_CALLS_PER_RUN", "0")
    assert config.get_gemini_max_calls_per_run({"gemini_max_calls_per_run": 99}) == 0

    monkeypatch.setenv("GEMINI_MAX_CALLS_PER_RUN", "not-an-int")
    assert config.get_gemini_max_calls_per_run({"gemini_max_calls_per_run": 12}) == 12
