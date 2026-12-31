from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import cli
from ats_platform.ai import gemini_evaluator, ollama_evaluator
from ats_platform.core import config as ats_config
from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import JobRecord, JobStatus, LLMJobExtraction, WorkModality


def _write_valid_configs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    profile_path = tmp_path / "candidate_profile.json"
    criteria_path = tmp_path / "evaluation_criteria.json"
    profile_path.write_text(
        ats_config.CANDIDATE_PROFILE_EXAMPLE_PATH.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    criteria_path.write_text(
        ats_config.EVALUATION_CRITERIA_EXAMPLE_PATH.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setattr(ats_config, "CANDIDATE_PROFILE_PATH", profile_path)
    monkeypatch.setattr(ats_config, "EVALUATION_CRITERIA_PATH", criteria_path)
    return profile_path, criteria_path


def _seed_cache_with_ages(db: DatabaseManager) -> None:
    now = datetime.now(UTC)
    rows = [
        ("h_old_1", "ollama", "qwen2.5:7b", now - timedelta(days=45)),
        ("h_old_2", "gemini", "gemini-2.5-flash", now - timedelta(days=10)),
        ("h_new_1", "ollama", "qwen2.5:7b", now - timedelta(days=2)),
        ("h_new_2", "ollama", "qwen2.5:7b", now - timedelta(days=1)),
        ("h_new_3", "gemini", "gemini-2.5-flash", now),
    ]
    with db.connection_factory.transaction() as conn:
        for desc_hash, evaluator, model_name, ts in rows:
            conn.execute(
                """
                INSERT INTO llm_evaluation_cache (
                    description_hash, evaluator, model_name, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    desc_hash,
                    evaluator,
                    model_name,
                    json.dumps({"mandatory_skills": ["Python"]}),
                    ts.strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )


def test_doctor_offline_healthy_and_redacts_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_valid_configs(tmp_path, monkeypatch)
    db_path = tmp_path / "healthy.db"
    DatabaseManager(db_path)
    secret_key = "SUPER_SECRET_GEMINI_KEY_VALUE_12345"
    monkeypatch.setenv("GEMINI_API_KEY", secret_key)

    exit_code = cli.main(["doctor", "--offline", "--db-path", str(db_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "[PASS] Python version:" in captured.out
    assert "[PASS] Candidate profile:" in captured.out
    assert "[PASS] Evaluation criteria:" in captured.out
    assert "[PASS] SQLite DB:" in captured.out
    assert "[PASS] GEMINI_API_KEY: configured (value redacted)" in captured.out
    assert "skipped (--offline)" in captured.out
    assert secret_key not in captured.out
    assert secret_key not in captured.err


def test_doctor_offline_missing_db_and_demo_fallback_pass_without_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(ats_config, "CANDIDATE_PROFILE_PATH", tmp_path / "missing_profile.json")
    monkeypatch.setattr(ats_config, "EVALUATION_CRITERIA_PATH", tmp_path / "missing_criteria.json")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    missing_db = tmp_path / "nonexistent.db"
    exit_code = cli.main(["doctor", "--offline", "--db-path", str(missing_db)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert not missing_db.exists()
    assert "[WARN] Candidate profile:" in captured.out
    assert "[WARN] Evaluation criteria:" in captured.out
    assert "[WARN] SQLite DB: not found" in captured.out
    assert "[WARN] GEMINI_API_KEY: not set" in captured.out


def test_doctor_offline_fails_on_invalid_config_and_corrupted_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_profile = tmp_path / "candidate_profile.json"
    bad_criteria = tmp_path / "evaluation_criteria.json"
    bad_profile.write_text('{"identification": {}}', encoding="utf-8")
    bad_criteria.write_text("{broken json", encoding="utf-8")
    monkeypatch.setattr(ats_config, "CANDIDATE_PROFILE_PATH", bad_profile)
    monkeypatch.setattr(ats_config, "EVALUATION_CRITERIA_PATH", bad_criteria)

    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"this is not a valid sqlite database file")

    exit_code = cli.main(["doctor", "--offline", "--db-path", str(corrupt_db)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "[FAIL] Candidate profile:" in captured.out
    assert "[FAIL] Evaluation criteria:" in captured.out
    assert "[FAIL] SQLite DB:" in captured.out


def test_doctor_online_mode_with_mocked_ollama(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_valid_configs(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "check_ollama_model_ready", lambda model="", timeout=1.5: (True, True))

    missing_db = tmp_path / "absent.db"
    exit_code = cli.main(["doctor", "--db-path", str(missing_db)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "[PASS] Ollama reachability: ready" in captured.out


def test_doctor_offline_detects_sqlite_integrity_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_valid_configs(tmp_path, monkeypatch)
    db_path = tmp_path / "bad_check.db"
    sqlite3.connect(str(db_path)).close()

    fake_conn = MagicMock()
    fake_conn.execute.return_value.fetchall.return_value = [("row 1 missing from index idx_x",)]
    monkeypatch.setattr(cli.sqlite3, "connect", lambda *args, **kwargs: fake_conn)

    exit_code = cli.main(["doctor", "--offline", "--db-path", str(db_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "[FAIL] SQLite DB: quick_check failed" in captured.out


def test_cache_stats_and_missing_db(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_db = tmp_path / "no_cache.db"
    rc_missing = cli.main(["cache-stats", "--db-path", str(missing_db)])
    out_missing = capsys.readouterr().out
    assert rc_missing == 0
    assert not missing_db.exists()
    assert "0 entries" in out_missing

    db_path = tmp_path / "stats.db"
    db = DatabaseManager(db_path)
    _seed_cache_with_ages(db)

    rc = cli.main(["cache-stats", "--db-path", str(db_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "LLM evaluation cache entries: 5" in out
    assert "gemini / gemini-2.5-flash: 2" in out
    assert "ollama / qwen2.5:7b: 3" in out


def test_cache_prune_dry_run_execute_and_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_db = tmp_path / "no_prune.db"
    rc_missing = cli.main(["cache-prune", "--days", "7", "--dry-run", "--db-path", str(missing_db)])
    assert rc_missing == 0
    assert not missing_db.exists()
    assert "[DRY-RUN]" in capsys.readouterr().out

    db_path = tmp_path / "prune.db"
    db = DatabaseManager(db_path)
    _seed_cache_with_ages(db)

    # 2 entries older than 7 days (45d, 10d) -> 3 remain -> max-entries=2 drops 1 more => 3 prunable
    rc_dry = cli.main(
        [
            "cache-prune",
            "--days",
            "7",
            "--max-entries",
            "2",
            "--dry-run",
            "--db-path",
            str(db_path),
        ]
    )
    out_dry = capsys.readouterr().out
    assert rc_dry == 0
    assert "[DRY-RUN] Would prune 3 entries" in out_dry
    assert db.cache_repo.count() == 5

    rc_real = cli.main(
        ["cache-prune", "--days", "7", "--max-entries", "2", "--db-path", str(db_path)]
    )
    out_real = capsys.readouterr().out
    assert rc_real == 0
    assert "Pruned 3 entries" in out_real
    assert "remaining=2" in out_real
    assert db.cache_repo.count() == 2

    rc_neg = cli.main(["cache-prune", "--days", "-1", "--db-path", str(db_path)])
    err_neg = capsys.readouterr().err
    assert rc_neg == 2
    assert "--days must be >= 0" in err_neg


def test_cli_evaluate_hybrid_enforces_gemini_max_calls_per_run(
    tmp_db: DatabaseManager,
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_MAX_CALLS_PER_RUN", "1")
    monkeypatch.setenv("GEMINI_MIN_LOCAL_SCORE", "50")
    monkeypatch.setattr(cli, "DatabaseManager", lambda: tmp_db)
    monkeypatch.setattr(gemini_evaluator, "GEMINI_API_KEY", "fake-key")

    j1 = job_factory(id="cli_j1", status=JobStatus.APPROVED, company="AlphaCo")
    j2 = job_factory(
        id="cli_j2",
        status=JobStatus.APPROVED,
        company="BetaCo",
        title="Graduate Python Backend Engineer",
        description=(
            "Build Python RESTful APIs and SQL Server data pipelines in Porto, Portugal. "
            "English is our working language."
        ),
    )
    tmp_db.upsert_job(j1, deduplicate=False)
    tmp_db.upsert_job(j2, deduplicate=False)

    ollama_ext = LLMJobExtraction(
        mandatory_skills=["C#", ".NET", "SQL Server"],
        is_entry_level_or_trainee=True,
        mandatory_languages=["English"],
        work_modality=WorkModality.HYBRID,
    )
    gemini_ext = LLMJobExtraction(
        mandatory_skills=["C#", ".NET", "SQL Server"],
        is_entry_level_or_trainee=True,
        mandatory_languages=["English"],
        work_modality=WorkModality.HYBRID,
    )
    monkeypatch.setattr(
        ollama_evaluator, "extract_job_facts_ollama", MagicMock(return_value=ollama_ext)
    )
    gemini_spy = MagicMock(return_value=gemini_ext)
    monkeypatch.setattr(gemini_evaluator, "extract_job_facts_gemini", gemini_spy)

    rc = cli.main(["evaluate", "--engine", "hybrid", "--demo", "--limit", "10"])
    assert rc == 0
    assert gemini_spy.call_count == 1

    saved = [tmp_db.get_job_by_id("cli_j1"), tmp_db.get_job_by_id("cli_j2")]
    assert all(item is not None for item in saved)
    cloud_count = sum(1 for item in saved if item is not None and item.evaluated_by_cloud)
    local_count = sum(
        1
        for item in saved
        if item is not None and item.evaluated_by_llm and not item.evaluated_by_cloud
    )
    assert cloud_count == 1
    assert local_count == 1
