from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from ats_platform.ai import gemini_evaluator, ollama_evaluator, scoring_engine
from ats_platform.ai.semantic_matcher import SemanticMatcher
from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import (
    JobRecord,
    JobStatus,
    LLMJobExtraction,
    PipelineStage,
    RoleArchetype,
    WorkModality,
)


class _FakeVector:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return list(self._values)


class _FakeEmbeddingModel:
    def encode(
        self,
        data: str | list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> Any:
        if isinstance(data, list):
            return [
                _FakeVector([1.0, 0.0] if "python" in item.lower() else [0.0, 1.0]) for item in data
            ]
        return _FakeVector([1.0, 0.0] if "python" in data.lower() else [0.0, 1.0])


# ---------------------------------------------------------------------------
# semantic_matcher.py tests
# ---------------------------------------------------------------------------


def test_semantic_matcher_lexical_fallback() -> None:
    matcher = SemanticMatcher()
    assert matcher._lexical_cosine("", "python") == 0.0

    sim_net, arch_net = matcher.match(
        "Junior C# .NET Developer",
        "Build ASP.NET Core RESTful APIs with SQL Server and Git.",
    )
    assert 0.0 <= sim_net <= 1.0
    assert arch_net == RoleArchetype.DOTNET_BACKEND

    sim_ai, arch_ai = matcher.match(
        "Junior AI Machine Learning Engineer",
        "Work with Python, TensorFlow, Keras, Deep Learning, and Computer Vision.",
    )
    assert 0.0 <= sim_ai <= 1.0
    assert arch_ai == RoleArchetype.AI_DATA_VISION

    assert matcher.match_batch([]) == []
    batch = matcher.match_batch(
        [
            ("Junior .NET Developer", "C# and SQL Server"),
            ("", ""),
        ],
        use_embeddings=False,
    )
    assert len(batch) == 2
    assert batch[1][0] == 0.0


def test_semantic_matcher_dense_embedding_and_error_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matcher = SemanticMatcher()
    fake_model = _FakeEmbeddingModel()
    matcher._anchor_vectors = {
        RoleArchetype.PYTHON_BACKEND_SYSTEMS: [1.0, 0.0],
        RoleArchetype.DOTNET_BACKEND: [0.0, 1.0],
    }
    monkeypatch.setattr(matcher, "_ensure_model", lambda allow_remote=False: fake_model)

    sim, arch = matcher.match("Junior Python Engineer", "FastAPI services")
    assert arch == RoleArchetype.PYTHON_BACKEND_SYSTEMS
    assert sim == 1.0

    batch = matcher.match_batch(
        [("Python Dev", "FastAPI"), ("C# Dev", "ASP.NET")],
        use_embeddings=True,
    )
    assert batch[0][1] == RoleArchetype.PYTHON_BACKEND_SYSTEMS
    assert batch[1][1] == RoleArchetype.DOTNET_BACKEND

    # When encode raises, gracefully falls back to lexical cosine
    failing_model = MagicMock()
    failing_model.encode.side_effect = RuntimeError("inference crash")
    monkeypatch.setattr(matcher, "_ensure_model", lambda allow_remote=False: failing_model)
    fb_sim, fb_arch = matcher.match("Junior C# .NET Developer", "ASP.NET Core SQL")
    assert 0.0 <= fb_sim <= 1.0
    assert fb_arch == RoleArchetype.DOTNET_BACKEND


# ---------------------------------------------------------------------------
# ollama_evaluator.py tests
# ---------------------------------------------------------------------------


def test_ollama_model_matching_and_health_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ollama_evaluator._model_name_matches("qwen2.5:7b", "qwen2.5:7b") is True
    assert ollama_evaluator._model_name_matches("llama3", "llama3:latest") is True
    assert ollama_evaluator._model_name_matches("llama3:latest", "llama3") is True
    assert ollama_evaluator._model_name_matches("qwen2.5:7b", "mistral:7b") is False

    session = MagicMock()
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"models": [{"name": "qwen2.5:7b"}]}
    session.get.return_value = ok_resp
    monkeypatch.setattr(ollama_evaluator, "get_ollama_session", lambda: session)

    assert ollama_evaluator.check_ollama_model_ready("qwen2.5:7b") == (True, True)
    assert ollama_evaluator.check_ollama_model_ready("missing:1b") == (True, False)
    assert ollama_evaluator.check_ollama_health() is True

    session.get.reset_mock()
    assert ollama_evaluator.get_cached_ollama_status("qwen2.5:7b", ttl_seconds=60.0) == (True, True)
    assert ollama_evaluator.get_cached_ollama_status("qwen2.5:7b", ttl_seconds=60.0) == (True, True)
    assert session.get.call_count == 1

    # TTL expired triggers refresh
    assert ollama_evaluator.get_cached_ollama_status("qwen2.5:7b", ttl_seconds=-1.0) == (True, True)
    assert session.get.call_count == 2

    ok_resp.status_code = 500
    assert ollama_evaluator.check_ollama_model_ready("qwen2.5:7b") == (False, False)

    session.get.side_effect = requests.ConnectionError("refused")
    assert ollama_evaluator.check_ollama_model_ready("qwen2.5:7b") == (False, False)


def test_ollama_extraction_evaluation_and_fallbacks(
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_json = (
        '```json\n{"mandatory_skills": ["C#", ".NET", "SQL Server"], '
        '"is_entry_level_or_trainee": true, "detected_min_years": 0.5, '
        '"mandatory_languages": ["English"], "work_modality": "HYBRID", '
        '"primary_stack": "C# / .NET / SQL Server"}\n```'
    )
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"message": {"content": sample_json}}
    session = MagicMock()
    session.post.return_value = resp
    monkeypatch.setattr(ollama_evaluator, "get_ollama_session", lambda: session)

    job = job_factory()
    evaluated = ollama_evaluator.evaluate_job_with_ollama(
        job, demo_profile, demo_criteria, model="qwen2.5:7b"
    )
    assert evaluated.evaluated_by_llm is True
    assert evaluated.evaluated_by_cloud is False
    assert evaluated.ai_model == "Ollama (qwen2.5:7b)"
    assert evaluated.status == JobStatus.APPROVED
    assert evaluated.compatibility_score <= 92

    # Empty response raises ValueError
    resp.json.return_value = {"message": {"content": ""}}
    with pytest.raises(ValueError, match="empty structured response"):
        ollama_evaluator.extract_job_facts_ollama(job, demo_profile)

    # HTTP error propagates
    resp.raise_for_status.side_effect = requests.HTTPError("500")
    with pytest.raises(requests.HTTPError):
        ollama_evaluator.extract_job_facts_ollama(job, demo_profile)

    fallback = ollama_evaluator.build_offline_extraction_fallback(job)
    assert "Acme Tech" in fallback.cover_letter_company_hook
    parsed = ollama_evaluator.parse_extraction_dict({"mandatory_skills": ["Python"]})
    assert parsed.mandatory_skills == ["Python"]


# ---------------------------------------------------------------------------
# gemini_evaluator.py tests
# ---------------------------------------------------------------------------


def test_gemini_sanitize_schema_inlines_refs_and_strips_metadata() -> None:
    sanitized = gemini_evaluator._sanitize_gemini_schema(LLMJobExtraction.model_json_schema())
    assert "$defs" not in sanitized
    assert "title" not in sanitized
    assert "additionalProperties" not in sanitized
    work_mod_prop = sanitized["properties"]["work_modality"]
    assert "$ref" not in work_mod_prop
    assert "enum" in work_mod_prop


def test_gemini_extraction_evaluation_and_interview_prep(
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = job_factory()

    monkeypatch.setattr(gemini_evaluator, "GEMINI_API_KEY", "")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini_evaluator.extract_job_facts_gemini(job, demo_profile)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini_evaluator.extract_job_facts_gemini(
            job, demo_profile, api_key="your_gemini_api_key_here"
        )

    session = MagicMock()
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                '{"mandatory_skills": ["C#", "SQL Server"], '
                                '"is_entry_level_or_trainee": true, '
                                '"mandatory_languages": ["English"], '
                                '"work_modality": "HYBRID", '
                                '"salary_disclosed": true, '
                                '"salary_range": "EUR 1400-1500/mo"}'
                            )
                        }
                    ]
                }
            }
        ]
    }
    session.post.return_value = resp
    monkeypatch.setattr(gemini_evaluator, "get_gemini_session", lambda: session)

    evaluated = gemini_evaluator.evaluate_job_with_gemini(
        job, demo_profile, demo_criteria, api_key="test-key", model="gemini-2.5-flash"
    )
    assert evaluated.evaluated_by_llm is True
    assert evaluated.evaluated_by_cloud is True
    assert evaluated.ai_model == "Gemini (gemini-2.5-flash)"
    assert evaluated.salary_disclosed is True

    # Empty candidates / empty text errors
    resp.json.return_value = {"candidates": []}
    with pytest.raises(ValueError, match="no candidates"):
        gemini_evaluator.extract_job_facts_gemini(job, demo_profile, api_key="test-key")

    resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": "   "}]}}]}
    with pytest.raises(ValueError, match="empty JSON text"):
        gemini_evaluator.extract_job_facts_gemini(job, demo_profile, api_key="test-key")

    # Interview prep cloud success
    resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "### Cloud Interview Guide"}]}}]
    }
    assert (
        gemini_evaluator.generate_interview_prep(evaluated, demo_profile, api_key="test-key")
        == "### Cloud Interview Guide"
    )

    # Interview prep fallback when key missing
    offline = gemini_evaluator.generate_interview_prep(evaluated, demo_profile, api_key="")
    assert "Interview Prep Dossier" in offline

    # Interview prep fallback when API times out
    session.post.side_effect = requests.Timeout("timeout")
    fallback_after_err = gemini_evaluator.generate_interview_prep(
        evaluated, demo_profile, api_key="test-key"
    )
    assert "Interview Prep Dossier" in fallback_after_err


# ---------------------------------------------------------------------------
# scoring_engine.py tests
# ---------------------------------------------------------------------------


def test_scoring_engine_word_boundary_and_ceilings(
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
) -> None:
    assert scoring_engine._term_in_text("c", "react frontend") is False
    assert scoring_engine._term_in_text("c", "c/c++ systems") is True

    job = job_factory()
    heuristic = scoring_engine.compute_deterministic_scores(
        job=job,
        profile=demo_profile,
        criteria=demo_criteria,
        extraction=None,
        semantic_similarity=0.95,
        evaluated_by_llm=False,
    )
    assert heuristic.compatibility_score <= 78
    assert heuristic.strategic_score <= 78

    perfect_ext = LLMJobExtraction(
        mandatory_skills=["C#", ".NET", "ASP.NET Core", "SQL Server", "Git", "Linux"],
        nice_to_have_skills=["Python", "TensorFlow"],
        is_entry_level_or_trainee=True,
        detected_min_years=0.0,
        mandatory_languages=["English"],
        work_modality=WorkModality.REMOTE,
        salary_disclosed=True,
    )
    llm_res = scoring_engine.compute_deterministic_scores(
        job=job,
        profile=demo_profile,
        criteria=demo_criteria,
        extraction=perfect_ext,
        semantic_similarity=0.99,
        evaluated_by_llm=True,
    )
    assert llm_res.status == JobStatus.APPROVED
    assert llm_res.compatibility_score <= 92
    assert llm_res.strategic_score <= 92
    assert llm_res.compatibility_score > heuristic.compatibility_score


def test_scoring_engine_penalties_competition_and_active_stage_protection(
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
) -> None:
    porto = job_factory(location="Porto", country="Portugal")
    berlin = job_factory(location="Berlin", country="Germany")

    ext_transfer = LLMJobExtraction(
        mandatory_skills=["Java"],
        is_entry_level_or_trainee=True,
        mandatory_languages=["English"],
    )
    ext_distant = LLMJobExtraction(
        mandatory_skills=["PHP"],
        is_entry_level_or_trainee=True,
        mandatory_languages=["English"],
    )
    s_transfer = scoring_engine.compute_deterministic_scores(
        porto, demo_profile, demo_criteria, extraction=ext_transfer, semantic_similarity=0.5
    )
    s_distant = scoring_engine.compute_deterministic_scores(
        porto, demo_profile, demo_criteria, extraction=ext_distant, semantic_similarity=0.5
    )
    assert s_distant.compatibility_score < s_transfer.compatibility_score

    s_porto = scoring_engine.compute_deterministic_scores(
        porto, demo_profile, demo_criteria, extraction=ext_transfer, semantic_similarity=0.5
    )
    s_berlin = scoring_engine.compute_deterministic_scores(
        berlin, demo_profile, demo_criteria, extraction=ext_transfer, semantic_similarity=0.5
    )
    assert "comp=-0" in s_porto.score_breakdown
    assert "comp=-5" in s_berlin.score_breakdown

    # Domain gate failure caps compatibility <= 35 and strategic <= 30
    blocked = job_factory(title="Senior Architect", description="Lead platform architecture.")
    s_blocked = scoring_engine.compute_deterministic_scores(
        blocked, demo_profile, demo_criteria, extraction=ext_distant, semantic_similarity=0.8
    )
    assert s_blocked.status == JobStatus.REJECTED
    assert s_blocked.compatibility_score <= 35
    assert s_blocked.strategic_score <= 30

    # Active SENT stage must never be downgraded to REJECTED / ARCHIVED
    sent_job = job_factory(
        title="Senior Architect",
        pipeline_stage=PipelineStage.SENT,
        status=JobStatus.APPROVED,
    )
    after = scoring_engine.apply_evaluation_to_job(
        sent_job,
        demo_profile,
        demo_criteria,
        extraction=ext_distant,
        semantic_similarity=0.5,
        evaluated_by_llm=True,
    )
    assert after.pipeline_stage == PipelineStage.SENT
    assert after.status == JobStatus.APPROVED
    assert after.archived is False

    # LLM low score below min_approval_score rejects with Deterministic Score Gate
    strict_criteria = dict(demo_criteria)
    strict_criteria["min_approval_score"] = 90
    low_score_job = scoring_engine.apply_evaluation_to_job(
        job_factory(),
        demo_profile,
        strict_criteria,
        extraction=ext_distant,
        semantic_similarity=0.2,
        evaluated_by_llm=True,
    )
    assert low_score_job.status == JobStatus.REJECTED
    assert "Deterministic Score Gate" in low_score_job.rejection_reason


# ---------------------------------------------------------------------------
# Phase 2A: SQLite LLM cache & 3-layer hybrid evaluation funnel (ADR-001)
# ---------------------------------------------------------------------------


def test_hybrid_funnel_layer1_rejection_skips_ollama_and_gemini(
    tmp_db: DatabaseManager,
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ollama_spy = MagicMock()
    gemini_spy = MagicMock()
    monkeypatch.setattr(ollama_evaluator, "extract_job_facts_ollama", ollama_spy)
    monkeypatch.setattr(gemini_evaluator, "extract_job_facts_gemini", gemini_spy)

    job = job_factory(title="Civil Engineer", description="Bridge structural design.")
    result = scoring_engine.evaluate_job_hybrid(
        job,
        demo_profile,
        demo_criteria,
        db=tmp_db,
        gemini_api_key="test-key",
    )
    assert result.layer_reached == 1
    assert result.job.status == JobStatus.REJECTED
    assert ollama_spy.call_count == 0
    assert gemini_spy.call_count == 0


def test_hybrid_funnel_below_threshold_skips_gemini_and_caches_ollama(
    tmp_db: DatabaseManager,
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    criteria = dict(demo_criteria)
    criteria["gemini_min_local_score"] = 95
    monkeypatch.delenv("GEMINI_MIN_LOCAL_SCORE", raising=False)

    ollama_ext = LLMJobExtraction(
        mandatory_skills=["C#", ".NET", "SQL Server"],
        is_entry_level_or_trainee=True,
        mandatory_languages=["English"],
        work_modality=WorkModality.HYBRID,
    )
    ollama_spy = MagicMock(return_value=ollama_ext)
    gemini_spy = MagicMock()
    monkeypatch.setattr(ollama_evaluator, "extract_job_facts_ollama", ollama_spy)
    monkeypatch.setattr(gemini_evaluator, "extract_job_facts_gemini", gemini_spy)

    job = job_factory()
    first = scoring_engine.evaluate_job_hybrid(
        job,
        demo_profile,
        criteria,
        db=tmp_db,
        gemini_api_key="test-key",
        ollama_model="qwen2.5:7b",
    )
    assert first.layer_reached == 2
    assert first.used_cache is False
    assert ollama_spy.call_count == 1
    assert gemini_spy.call_count == 0

    # Unchanged re-scrape hits SQLite cache without invoking Ollama
    second = scoring_engine.evaluate_job_hybrid(
        job_factory(id="rescraped_id"),
        demo_profile,
        criteria,
        db=tmp_db,
        gemini_api_key="test-key",
        ollama_model="qwen2.5:7b",
    )
    assert second.layer_reached == 2
    assert second.used_cache is True
    assert second.cache_evaluator == "ollama"
    assert ollama_spy.call_count == 1
    assert gemini_spy.call_count == 0

    # force=True bypasses cache and invokes Ollama again
    forced = scoring_engine.evaluate_job_hybrid(
        job_factory(id="forced_id"),
        demo_profile,
        criteria,
        db=tmp_db,
        force=True,
        gemini_api_key="test-key",
        ollama_model="qwen2.5:7b",
    )
    assert forced.layer_reached == 2
    assert forced.used_cache is False
    assert ollama_spy.call_count == 2


def test_hybrid_funnel_escalates_to_gemini_structured_output_and_caches(
    tmp_db: DatabaseManager,
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_MIN_LOCAL_SCORE", raising=False)
    monkeypatch.delenv("GEMINI_ENABLE_SEARCH_GROUNDING", raising=False)

    criteria = dict(demo_criteria)
    criteria["gemini_min_local_score"] = 60
    criteria["gemini_enable_search_grounding"] = False

    ollama_ext = LLMJobExtraction(
        mandatory_skills=["C#", ".NET", "ASP.NET Core", "SQL Server", "Git"],
        is_entry_level_or_trainee=True,
        mandatory_languages=["English"],
        work_modality=WorkModality.HYBRID,
    )
    ollama_spy = MagicMock(return_value=ollama_ext)
    monkeypatch.setattr(ollama_evaluator, "extract_job_facts_ollama", ollama_spy)

    gemini_session = MagicMock()
    gemini_resp = MagicMock()
    gemini_resp.raise_for_status.return_value = None
    gemini_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                '{"mandatory_skills": ["C#", ".NET", "SQL Server"], '
                                '"is_entry_level_or_trainee": true, '
                                '"mandatory_languages": ["English"], '
                                '"work_modality": "HYBRID", '
                                '"primary_stack": "C# / .NET / SQL Server", '
                                '"cover_letter_company_hook": "Grounded hook."}'
                            )
                        }
                    ]
                }
            }
        ]
    }
    gemini_session.post.return_value = gemini_resp
    monkeypatch.setattr(gemini_evaluator, "get_gemini_session", lambda: gemini_session)

    job = job_factory()
    res = scoring_engine.evaluate_job_hybrid(
        job,
        demo_profile,
        criteria,
        db=tmp_db,
        gemini_api_key="test-key",
        gemini_model="gemini-2.5-flash",
    )
    assert res.layer_reached == 3
    assert res.used_cache is False
    assert res.job.evaluated_by_cloud is True
    assert res.job.ai_model == "Gemini (gemini-2.5-flash)"
    assert gemini_session.post.call_count == 1
    sent_body = gemini_session.post.call_args.kwargs["json"]
    assert "tools" not in sent_body
    assert sent_body["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseSchema" in sent_body["generationConfig"]

    # Second run hits both Ollama and Gemini caches
    cached = scoring_engine.evaluate_job_hybrid(
        job.model_copy(deep=True),
        demo_profile,
        criteria,
        db=tmp_db,
        gemini_api_key="test-key",
        gemini_model="gemini-2.5-flash",
    )
    assert cached.layer_reached == 3
    assert cached.used_cache is True
    assert cached.cache_evaluator == "gemini"
    assert gemini_session.post.call_count == 1

    # Env var threshold override raises bar above local score and skips Gemini
    monkeypatch.setenv("GEMINI_MIN_LOCAL_SCORE", "99")
    skipped = scoring_engine.evaluate_job_hybrid(
        job.model_copy(deep=True),
        demo_profile,
        criteria,
        db=tmp_db,
        force=True,
        gemini_api_key="test-key",
        gemini_model="gemini-2.5-flash",
    )
    assert skipped.layer_reached == 2
    assert gemini_session.post.call_count == 1


def test_gemini_search_grounding_separate_call_and_graceful_degradation(
    demo_profile: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MagicMock()
    grounding_resp = MagicMock()
    grounding_resp.raise_for_status.return_value = None
    grounding_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Acme Tech builds distributed cloud telemetry systems."}]
                }
            }
        ]
    }
    structured_resp = MagicMock()
    structured_resp.raise_for_status.return_value = None
    structured_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                '{"mandatory_skills": ["C#"], '
                                '"cover_letter_company_hook": "Telemetry platform hook."}'
                            )
                        }
                    ]
                }
            }
        ]
    }
    session.post.side_effect = [grounding_resp, structured_resp]
    monkeypatch.setattr(gemini_evaluator, "get_gemini_session", lambda: session)

    job = job_factory()
    ext = gemini_evaluator.extract_job_facts_gemini(
        job,
        demo_profile,
        api_key="test-key",
        enable_search_grounding=True,
    )
    assert ext.cover_letter_company_hook == "Telemetry platform hook."
    assert session.post.call_count == 2

    first_body = session.post.call_args_list[0].kwargs["json"]
    second_body = session.post.call_args_list[1].kwargs["json"]
    assert first_body["tools"] == [{"google_search": {}}]
    assert "responseSchema" not in first_body.get("generationConfig", {})
    assert "tools" not in second_body
    assert "responseSchema" in second_body["generationConfig"]
    prompt_text = second_body["contents"][0]["parts"][0]["text"]
    assert "Acme Tech builds distributed cloud telemetry systems." in prompt_text

    # Grounding failure degrades gracefully without failing structured extraction
    session.post.reset_mock()
    session.post.side_effect = [requests.Timeout("search timeout"), structured_resp]
    ext_degraded = gemini_evaluator.extract_job_facts_gemini(
        job,
        demo_profile,
        api_key="test-key",
        enable_search_grounding=True,
    )
    assert ext_degraded.mandatory_skills == ["C#"]
    assert session.post.call_count == 2


@pytest.mark.parametrize(
    "gemini_side_effect",
    [
        requests.HTTPError("429 Too Many Requests"),
        requests.Timeout("Gemini read timeout"),
        ValueError("malformed JSON payload"),
    ],
)
def test_hybrid_funnel_graceful_fallback_on_gemini_errors(
    tmp_db: DatabaseManager,
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
    gemini_side_effect: Exception,
) -> None:
    monkeypatch.delenv("GEMINI_MIN_LOCAL_SCORE", raising=False)
    criteria = dict(demo_criteria)
    criteria["gemini_min_local_score"] = 50

    ollama_ext = LLMJobExtraction(
        mandatory_skills=["C#", ".NET", "SQL Server"],
        is_entry_level_or_trainee=True,
        mandatory_languages=["English"],
        work_modality=WorkModality.HYBRID,
    )
    monkeypatch.setattr(
        ollama_evaluator, "extract_job_facts_ollama", MagicMock(return_value=ollama_ext)
    )
    monkeypatch.setattr(
        gemini_evaluator, "extract_job_facts_gemini", MagicMock(side_effect=gemini_side_effect)
    )

    res = scoring_engine.evaluate_job_hybrid(
        job_factory(),
        demo_profile,
        criteria,
        db=tmp_db,
        gemini_api_key="test-key",
        ollama_model="qwen2.5:7b",
    )
    assert res.layer_reached == 2
    assert res.job.evaluated_by_llm is True
    assert res.job.evaluated_by_cloud is False
    assert "gemini_fallback" in res.fallback_reason


def test_hybrid_funnel_missing_key_and_ollama_error_fallback(
    tmp_db: DatabaseManager,
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_MIN_LOCAL_SCORE", raising=False)
    criteria = dict(demo_criteria)
    criteria["gemini_min_local_score"] = 50

    ollama_ext = LLMJobExtraction(
        mandatory_skills=["C#", ".NET", "SQL Server"],
        is_entry_level_or_trainee=True,
        mandatory_languages=["English"],
        work_modality=WorkModality.HYBRID,
    )
    monkeypatch.setattr(
        ollama_evaluator, "extract_job_facts_ollama", MagicMock(return_value=ollama_ext)
    )

    no_key = scoring_engine.evaluate_job_hybrid(
        job_factory(),
        demo_profile,
        criteria,
        db=tmp_db,
        gemini_api_key="",
    )
    assert no_key.layer_reached == 2
    assert "gemini_api_key_missing" in no_key.fallback_reason

    placeholder = scoring_engine.evaluate_job_hybrid(
        job_factory(),
        demo_profile,
        criteria,
        db=tmp_db,
        gemini_api_key="your_gemini_api_key_here",
    )
    assert placeholder.layer_reached == 2
    assert "gemini_api_key_missing" in placeholder.fallback_reason

    # Ollama failure falls back to deterministic scoring cleanly
    monkeypatch.setattr(
        ollama_evaluator,
        "extract_job_facts_ollama",
        MagicMock(side_effect=requests.ConnectionError("ollama down")),
    )
    det_fb = scoring_engine.evaluate_job_hybrid(
        job_factory(
            id="det_fb",
            title="Junior Python Backend Developer",
            description="Build FastAPI microservices in Porto using Python, SQL, and Git.",
        ),
        demo_profile,
        criteria,
        db=tmp_db,
        gemini_api_key="",
    )
    assert det_fb.layer_reached == 2
    assert det_fb.job.evaluated_by_llm is False
    assert det_fb.job.ai_model == "Deterministic Engine"
    assert "ollama_fallback" in det_fb.fallback_reason


# ---------------------------------------------------------------------------
# Gemini usageMetadata telemetry & per-run budget guard tests
# ---------------------------------------------------------------------------


def test_gemini_parse_usage_metadata_and_with_usage_helper(
    demo_profile: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert gemini_evaluator.parse_usage_metadata(None) is None
    assert gemini_evaluator.parse_usage_metadata({}) is None
    assert gemini_evaluator.parse_usage_metadata({"usageMetadata": {}}) is None
    assert (
        gemini_evaluator.parse_usage_metadata(
            {"usageMetadata": {"promptTokenCount": True, "candidatesTokenCount": -5}}
        )
        is None
    )

    computed = gemini_evaluator.parse_usage_metadata(
        {"usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 30}}
    )
    assert computed is not None
    assert computed.to_dict() == {
        "prompt_token_count": 120,
        "candidates_token_count": 30,
        "total_token_count": 150,
    }

    session = MagicMock()
    grounding_resp = MagicMock()
    grounding_resp.raise_for_status.return_value = None
    grounding_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "Acme builds cloud APIs."}]}}],
        "usageMetadata": {
            "promptTokenCount": 50,
            "candidatesTokenCount": 20,
            "totalTokenCount": 70,
        },
    }
    structured_resp = MagicMock()
    structured_resp.raise_for_status.return_value = None
    structured_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"mandatory_skills": ["C#", ".NET"]}'}]}}],
        "usageMetadata": {
            "promptTokenCount": 200,
            "candidatesTokenCount": 80,
            "totalTokenCount": 280,
        },
    }
    session.post.side_effect = [grounding_resp, structured_resp]
    monkeypatch.setattr(gemini_evaluator, "get_gemini_session", lambda: session)

    ext, usage = gemini_evaluator.extract_job_facts_gemini_with_usage(
        job_factory(),
        demo_profile,
        api_key="test-key",
        enable_search_grounding=True,
    )
    assert ext.mandatory_skills == ["C#", ".NET"]
    assert usage is not None
    assert usage.to_dict() == {
        "prompt_token_count": 250,
        "candidates_token_count": 100,
        "total_token_count": 350,
    }


def test_gemini_run_budget_and_hybrid_cap_fallback(
    tmp_db: DatabaseManager,
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = scoring_engine.GeminiRunBudget(max_calls=1)
    assert budget.remaining == 1
    assert budget.exhausted is False
    assert budget.try_acquire() is True
    assert budget.remaining == 0
    assert budget.exhausted is True
    assert budget.try_acquire() is False
    budget.record_cache_hit()
    budget.record_usage(
        {"prompt_token_count": 10, "candidates_token_count": 5, "total_token_count": 15}
    )
    assert budget.summary() == {
        "max_calls": 1,
        "calls_made": 1,
        "cache_hits": 1,
        "fallback_count": 1,
        "prompt_tokens": 10,
        "candidates_tokens": 5,
        "total_tokens": 15,
    }

    monkeypatch.setenv("GEMINI_MIN_LOCAL_SCORE", "50")
    monkeypatch.setenv("GEMINI_MAX_CALLS_PER_RUN", "0")
    ollama_ext = LLMJobExtraction(
        mandatory_skills=["C#", ".NET", "SQL Server"],
        is_entry_level_or_trainee=True,
        mandatory_languages=["English"],
        work_modality=WorkModality.HYBRID,
    )
    monkeypatch.setattr(
        ollama_evaluator, "extract_job_facts_ollama", MagicMock(return_value=ollama_ext)
    )
    gemini_spy = MagicMock()
    monkeypatch.setattr(gemini_evaluator, "extract_job_facts_gemini", gemini_spy)

    capped = scoring_engine.evaluate_job_hybrid(
        job_factory(id="cap0"),
        demo_profile,
        demo_criteria,
        db=tmp_db,
        gemini_api_key="test-key",
    )
    assert capped.layer_reached == 2
    assert capped.job.evaluated_by_cloud is False
    assert "gemini_budget_cap_reached" in capped.fallback_reason
    assert gemini_spy.call_count == 0


def test_worker_cloud_batch_enforces_gemini_budget_and_falls_back(
    tmp_db: DatabaseManager,
    demo_profile: dict[str, Any],
    demo_criteria: dict[str, Any],
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ats_platform.api import workers

    monkeypatch.setenv("GEMINI_MAX_CALLS_PER_RUN", "1")
    monkeypatch.setenv("GEMINI_MIN_LOCAL_SCORE", "50")
    monkeypatch.setattr(workers, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(workers, "load_candidate_profile", lambda demo_mode=False: demo_profile)
    monkeypatch.setattr(workers, "load_evaluation_criteria", lambda demo_mode=False: demo_criteria)

    tmp_db.upsert_job(job_factory(id="wk_1", status=JobStatus.APPROVED), deduplicate=False)
    tmp_db.upsert_job(
        job_factory(
            id="wk_2",
            status=JobStatus.APPROVED,
            company="BetaWorks",
            title="Junior Python Developer",
            description="Build Python APIs and SQL pipelines in Porto, Portugal. English required.",
        ),
        deduplicate=False,
    )

    gemini_session = MagicMock()
    gemini_resp = MagicMock()
    gemini_resp.raise_for_status.return_value = None
    gemini_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                '{"mandatory_skills": ["C#", ".NET"], '
                                '"is_entry_level_or_trainee": true, '
                                '"mandatory_languages": ["English"], '
                                '"work_modality": "HYBRID"}'
                            )
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 40,
            "totalTokenCount": 140,
        },
    }
    gemini_session.post.return_value = gemini_resp
    monkeypatch.setattr(gemini_evaluator, "get_gemini_session", lambda: gemini_session)
    monkeypatch.setattr(gemini_evaluator, "GEMINI_API_KEY", "test-key")

    ollama_ext = LLMJobExtraction(
        mandatory_skills=["Python", "SQL"],
        is_entry_level_or_trainee=True,
        mandatory_languages=["English"],
        work_modality=WorkModality.HYBRID,
    )
    ollama_spy = MagicMock(return_value=ollama_ext)
    monkeypatch.setattr(ollama_evaluator, "extract_job_facts_ollama", ollama_spy)

    mgr = workers.WorkerManager(db=tmp_db, broadcaster=workers.SSEBroadcaster())
    stats = mgr._run_ai_batch(
        action="evaluate_cloud",
        use_cloud=True,
        limit=10,
        should_cancel=lambda: False,
        run_id=0,
    )

    assert stats["processed"] == 2
    assert stats["errors"] == 0
    assert stats["gemini_calls"] == 1
    assert stats["gemini_fallbacks"] == 1
    assert stats["gemini_tokens"] == 140
    assert gemini_session.post.call_count == 1
    assert ollama_spy.call_count == 1

    saved = [tmp_db.get_job_by_id("wk_1"), tmp_db.get_job_by_id("wk_2")]
    assert sum(1 for j in saved if j is not None and j.evaluated_by_cloud) == 1
    assert (
        sum(1 for j in saved if j is not None and j.evaluated_by_llm and not j.evaluated_by_cloud)
        == 1
    )
