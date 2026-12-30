from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from ats_platform.ai import gemini_evaluator, ollama_evaluator, scoring_engine
from ats_platform.ai.semantic_matcher import SemanticMatcher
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
