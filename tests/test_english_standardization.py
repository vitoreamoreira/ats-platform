from __future__ import annotations

import sqlite3
from pathlib import Path

from ats_platform.core.config import DATA_DIR, ROOT_DIR
from ats_platform.core.db import DatabaseManager, migrate_legacy_sqlite_db
from ats_platform.core.schemas import JobStatus, PipelineStage, WorkModality
from ats_platform.core.text_cleaner import normalize_publication_date
from ats_platform.domain.rules import check_language_knockout, infer_work_modality


def test_legacy_db_path_default_is_english(monkeypatch) -> None:
    import importlib

    import ats_platform.core.config as config_mod

    monkeypatch.delenv("LEGACY_DB_PATH", raising=False)
    monkeypatch.setattr(config_mod, "_load_dotenv_file", lambda env_path=None: None)
    original_read_text = Path.read_text

    def _skip_dotenv(self: Path, *args, **kwargs):
        if self == config_mod.ROOT_DIR / ".env":
            raise OSError("skip local .env in test")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _skip_dotenv)
    reloaded = importlib.reload(config_mod)
    try:
        assert reloaded.LEGACY_DB_PATH == DATA_DIR / "legacy_ats.db"
        assert "recrutamento" not in reloaded.LEGACY_DB_PATH.name.lower()
    finally:
        monkeypatch.undo()
        importlib.reload(config_mod)


def test_migrate_legacy_sqlite_db_preserves_portuguese_v1_metadata(tmp_path: Path) -> None:
    legacy_db = tmp_path / "legacy_ats.db"
    target_db = tmp_path / "ats_v2.db"

    conn = sqlite3.connect(str(legacy_db))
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
        conn.execute(
            """
            INSERT INTO jobs VALUES (
                'legacy1',
                'Junior Backend Developer',
                'Acme Tech',
                'Porto',
                'Portugal',
                'https://example.com/jobs/legacy1',
                'LinkedIn',
                'APPROVED',
                'ENVIADA',
                0,
                0,
                'Hibrido',
                82,
                79,
                0.81,
                1,
                'ollama/qwen2.5:7b',
                'C# / .NET',
                'não divulgado',
                'EUR 1300-1500',
                '0-1 years',
                'Build backend APIs using C# and SQL Server in Porto.',
                '',
                '',
                '',
                '2026-10-01 09:00:00',
                ?
            )
            """,
            (
                '{"pontos_fortes": ["Strong C# match"], '
                '"pontos_atencao": ["Hybrid schedule"], '
                '"idiomas_detetados": ["English"], '
                '"notas_pessoais": "Applied via portal", '
                '"data_envio": "2026-10-02 10:00:00", '
                '"analise_detalhada": "Good entry-level fit"}',
            ),
        )
        conn.commit()
    finally:
        conn.close()

    stats = migrate_legacy_sqlite_db(legacy_db_path=legacy_db, target_db_path=target_db)
    assert stats["migrated"] == 1
    assert stats["sent_preserved"] == 1

    db = DatabaseManager(target_db)
    job = db.get_job_by_id("legacy1")
    assert job is not None
    assert job.status == JobStatus.APPROVED
    assert job.pipeline_stage == PipelineStage.SENT
    assert job.work_modality == WorkModality.HYBRID
    assert job.salary_disclosed is False
    assert job.salary_range == "Undisclosed"
    assert job.strengths == ["Strong C# match"]
    assert job.weaknesses == ["Hybrid schedule"]
    assert job.mandatory_languages == ["English"]
    assert job.notes == "Applied via portal"
    assert job.applied_at == "2026-10-02 10:00:00"
    assert job.ai_reasoning == "Good entry-level fit"


def test_multilingual_job_matching_rules_remain_intact() -> None:
    assert len(normalize_publication_date("há 2 dias")) == 19
    assert check_language_knockout("Junior Dev", "English and Portuguese required.").passed is True
    assert check_language_knockout("Junior Dev", "Alemão (C1) obrigatório.").passed is False
    assert infer_work_modality("Backend Dev", "Porto (Híbrido)", "") == WorkModality.HYBRID
    assert infer_work_modality("Backend Dev", "Remote", "") == WorkModality.REMOTE


def test_ui_templates_and_env_example_have_no_legacy_portuguese_identifiers() -> None:
    checked_paths = (
        ROOT_DIR / "web" / "index.html",
        ROOT_DIR / "web" / "app.js",
        ROOT_DIR / "templates" / "cv_template.tex",
        ROOT_DIR / "templates" / "cover_letter_template.tex",
        ROOT_DIR / ".env.example",
    )
    forbidden_tokens = ("recrutamento", "notas_pessoais", "pontos_fortes", "pontos_atencao")
    for path in checked_paths:
        content = path.read_text(encoding="utf-8").lower()
        for token in forbidden_tokens:
            assert token not in content, f"Legacy Portuguese token '{token}' found in {path}"
