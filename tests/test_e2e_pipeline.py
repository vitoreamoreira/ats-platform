from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from ats_platform.ai import gemini_evaluator, ollama_evaluator
from ats_platform.ai.scoring_engine import GeminiRunBudget, evaluate_jobs_hybrid
from ats_platform.api.server import create_app
from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import JobStatus
from ats_platform.latex.generator import _render_cover_letter_tex, _render_cv_tex
from ats_platform.scrapers import ats_boards


def _make_greenhouse_payload() -> dict[str, Any]:
    return {
        "jobs": [
            {
                "id": 1001,
                "title": "Junior .NET Backend Developer",
                "location": {"name": "Porto, Portugal"},
                "absolute_url": "https://boards.greenhouse.io/acme-tech/jobs/1001",
                "first_published": "2026-12-01T09:00:00Z",
                "content": (
                    "<p>We are seeking a Junior .NET Backend Developer in Porto, Portugal "
                    "to build scalable RESTful APIs using C#, ASP.NET Core, and Microsoft SQL Server. "
                    "You will collaborate with Git on Linux CI/CD pipelines and write clean automated tests. "
                    "English is our working language.</p>"
                    "<p>We are an equal opportunity employer.</p><p>Apply now</p>"
                ),
            },
            {
                "id": 1002,
                "title": "Graduate Python Data Engineer",
                "location": {"name": "Braga, Portugal"},
                "absolute_url": "https://boards.greenhouse.io/acme-tech/jobs/1002",
                "first_published": "2026-12-02T10:30:00Z",
                "content": (
                    "<p>Join our Braga engineering hub as a Graduate Python Data Engineer. "
                    "You will build Python data pipelines, SQL Server ETL workflows, and TensorFlow "
                    "model evaluation scripts on Linux with Git. Fluent English required.</p>"
                    "<p>Apply now</p>"
                ),
            },
            {
                "id": 1003,
                "title": "Senior Principal Software Architect",
                "location": {"name": "Lisbon, Portugal"},
                "absolute_url": "https://boards.greenhouse.io/acme-tech/jobs/1003",
                "first_published": "2026-12-03T12:00:00Z",
                "content": (
                    "<p>Lead distributed enterprise architecture across EMEA with 8+ years of experience. "
                    "Fluent German (C1) is mandatory for stakeholder leadership in Lisbon.</p>"
                ),
            },
        ]
    }


def _mock_ollama_response(payload: dict[str, Any]) -> MagicMock:
    prompt_text = str(payload["messages"][1]["content"])
    if "Graduate Python Data Engineer" in prompt_text:
        content = (
            '{"mandatory_skills": ["Python", "SQL", "Data Pipelines", "Git"], '
            '"nice_to_have_skills": ["TensorFlow", "Linux"], '
            '"detected_min_years": 0.0, '
            '"is_entry_level_or_trainee": true, '
            '"mandatory_languages": ["English"], '
            '"work_modality": "HYBRID", '
            '"primary_stack": "Python / SQL / Data Pipelines", '
            '"cover_letter_company_hook": "Excited to join Acme Tech data team in Braga."}'
        )
    else:
        content = (
            '{"mandatory_skills": ["C#", ".NET", "ASP.NET Core", "SQL Server", "Git"], '
            '"nice_to_have_skills": ["Linux"], '
            '"detected_min_years": 0.0, '
            '"is_entry_level_or_trainee": true, '
            '"mandatory_languages": ["English"], '
            '"work_modality": "HYBRID", '
            '"primary_stack": "C# / .NET / SQL Server", '
            '"cover_letter_company_hook": "Local Ollama hook."}'
        )
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"message": {"content": content}}
    return resp


def _mock_gemini_response() -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                '{"mandatory_skills": ["C#", ".NET", "ASP.NET Core", "SQL Server", "Git"], '
                                '"nice_to_have_skills": ["Linux"], '
                                '"detected_min_years": 0.0, '
                                '"is_entry_level_or_trainee": true, '
                                '"mandatory_languages": ["English"], '
                                '"work_modality": "HYBRID", '
                                '"salary_disclosed": true, '
                                '"salary_range": "EUR 1450-1650/mo", '
                                '"primary_stack": "C# / .NET / SQL Server", '
                                '"cover_letter_company_hook": "Gemini-verified hook for Acme Tech Porto."}'
                            )
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 412,
            "candidatesTokenCount": 138,
            "totalTokenCount": 550,
        },
    }
    return resp


def test_offline_e2e_pipeline_budget_guard_telemetry_and_cache_reuse(
    tmp_path: Path,
    tmp_db: DatabaseManager,
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_MAX_CALLS_PER_RUN", "1")
    monkeypatch.setenv("GEMINI_MIN_LOCAL_SCORE", "55")
    monkeypatch.delenv("GEMINI_ENABLE_SEARCH_GROUNDING", raising=False)

    gh_session = MagicMock()
    gh_resp = MagicMock(status_code=200, headers={}, content=b"{}")
    gh_resp.json.return_value = _make_greenhouse_payload()
    gh_session.get.return_value = gh_resp
    monkeypatch.setattr(ats_boards, "get_thread_http_session", lambda: gh_session)

    ollama_session = MagicMock()
    ollama_session.post.side_effect = lambda url, json, timeout: _mock_ollama_response(json)
    monkeypatch.setattr(ollama_evaluator, "get_ollama_session", lambda: ollama_session)

    gemini_session = MagicMock()
    gemini_session.post.side_effect = lambda url, headers, json, timeout: _mock_gemini_response()
    monkeypatch.setattr(gemini_evaluator, "get_gemini_session", lambda: gemini_session)
    monkeypatch.setattr(gemini_evaluator, "GEMINI_API_KEY", "fake-gemini-key")

    # ------------------------------------------------------------------
    # Pass 1: Scrape -> Normalize & Upsert -> Hybrid Eval -> LaTeX -> API
    # ------------------------------------------------------------------
    scraped_jobs = ats_boards.fetch_greenhouse_board("acme-tech")
    assert len(scraped_jobs) == 3

    for job in scraped_jobs:
        assert "<p>" not in job.description
        assert "equal opportunity employer" not in job.description.lower()
        assert "apply now" not in job.description.lower()
        _, is_new = tmp_db.upsert_job(job, deduplicate=True)
        assert is_new is True

    results_pass1, budget_pass1 = evaluate_jobs_hybrid(
        scraped_jobs,
        demo_profile,
        demo_criteria,
        db=tmp_db,
        gemini_api_key="fake-gemini-key",
        ollama_model="qwen2.5:7b",
        gemini_model="gemini-2.5-flash",
    )
    for res in results_pass1:
        tmp_db.upsert_job(res.job, deduplicate=False)

    dotnet_res, python_res, architect_res = results_pass1

    # Job 1 reached Layer 3 with Gemini usageMetadata captured
    assert dotnet_res.layer_reached == 3
    assert dotnet_res.used_cache is False
    assert dotnet_res.job.evaluated_by_cloud is True
    assert dotnet_res.job.status == JobStatus.APPROVED
    assert dotnet_res.job.salary_disclosed is True
    assert dotnet_res.gemini_usage == {
        "prompt_token_count": 412,
        "candidates_token_count": 138,
        "total_token_count": 550,
    }

    # Job 2 hit the GEMINI_MAX_CALLS_PER_RUN=1 cap and fell back to Layer 2 local evaluation
    assert python_res.layer_reached == 2
    assert python_res.job.evaluated_by_llm is True
    assert python_res.job.evaluated_by_cloud is False
    assert "gemini_budget_cap_reached" in python_res.fallback_reason

    # Job 3 was rejected at Layer 1 domain gate with zero LLM calls
    assert architect_res.layer_reached == 1
    assert architect_res.job.status == JobStatus.REJECTED

    assert ollama_session.post.call_count == 2
    assert gemini_session.post.call_count == 1
    assert budget_pass1.summary() == {
        "max_calls": 1,
        "calls_made": 1,
        "cache_hits": 0,
        "fallback_count": 1,
        "prompt_tokens": 412,
        "candidates_tokens": 138,
        "total_tokens": 550,
    }

    cache_stats = tmp_db.cache_repo.get_stats()
    assert cache_stats["total_entries"] == 3
    assert cache_stats["breakdown"] == [
        {"evaluator": "gemini", "model_name": "gemini-2.5-flash", "count": 1},
        {"evaluator": "ollama", "model_name": "qwen2.5:7b", "count": 2},
    ]

    # Render LaTeX .tex documents offline into tmp_path (zero Tectonic invocation)
    cv_tex = _render_cv_tex(dotnet_res.job, demo_profile, compact_level=0)
    cl_tex = _render_cover_letter_tex(dotnet_res.job, demo_profile, compact_level=0)
    assert "VAR_" not in cv_tex
    assert "VAR_" not in cl_tex
    assert "Alex Rivera" in cv_tex
    assert "Acme Tech" in cl_tex
    assert "Gemini-verified hook for Acme Tech Porto." in cl_tex

    cv_out = tmp_path / "cv_rendered.tex"
    cl_out = tmp_path / "cl_rendered.tex"
    cv_out.write_text(cv_tex, encoding="utf-8")
    cl_out.write_text(cl_tex, encoding="utf-8")
    assert cv_out.is_file() and cl_out.is_file()

    # Verify FastAPI visibility via TestClient
    app = create_app(db_manager=tmp_db, demo_mode=True)
    client = TestClient(app)

    kpis_resp = client.get("/api/kpis")
    assert kpis_resp.status_code == 200
    kpis = kpis_resp.json()
    assert kpis["total_jobs"] == 3
    assert kpis["approved_active"] == 2
    assert kpis["rejected_count"] == 1
    assert kpis["evaluated_llm_count"] == 2

    active_resp = client.get("/api/jobs", params={"tab": "ALL_ACTIVE"})
    assert active_resp.status_code == 200
    active_ids = {item["id"] for item in active_resp.json()["items"]}
    assert active_ids == {dotnet_res.job.id, python_res.job.id}

    detail_resp = client.get(f"/api/job/{dotnet_res.job.id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["evaluated_by_cloud"] is True
    assert detail["cover_letter_company_hook"] == "Gemini-verified hook for Acme Tech Porto."

    # ------------------------------------------------------------------
    # Pass 2: Unchanged re-scrape & re-eval -> 100% SQLite cache hit
    # ------------------------------------------------------------------
    rescraped = ats_boards.fetch_greenhouse_board("acme-tech")
    assert len(rescraped) == 3
    for job in rescraped:
        _, is_new = tmp_db.upsert_job(job, deduplicate=True)
        assert is_new is False
    assert tmp_db.get_jobs_pending_ai() == []

    ollama_session.post.reset_mock()
    gemini_session.post.reset_mock()

    pass2_budget = GeminiRunBudget(max_calls=0)
    results_pass2, budget_pass2 = evaluate_jobs_hybrid(
        rescraped,
        demo_profile,
        demo_criteria,
        db=tmp_db,
        gemini_api_key="fake-gemini-key",
        ollama_model="qwen2.5:7b",
        gemini_model="gemini-2.5-flash",
        gemini_budget=pass2_budget,
    )
    dotnet_p2, python_p2, architect_p2 = results_pass2

    assert dotnet_p2.layer_reached == 3
    assert dotnet_p2.used_cache is True
    assert dotnet_p2.cache_evaluator == "gemini"

    assert python_p2.layer_reached == 2
    assert python_p2.used_cache is True
    assert python_p2.cache_evaluator == "ollama"

    assert architect_p2.layer_reached == 1

    assert ollama_session.post.call_count == 0
    assert gemini_session.post.call_count == 0
    assert budget_pass2.cache_hits == 1
    assert budget_pass2.calls_made == 0
