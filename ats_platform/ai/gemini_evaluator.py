from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ats_platform.ai.scoring_engine import (
    apply_evaluation_to_job,
    get_or_compute_cached_extraction,
)
from ats_platform.ai.semantic_matcher import compute_semantic_match
from ats_platform.core.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    get_logger,
    is_gemini_search_grounding_enabled,
)
from ats_platform.core.schemas import JobRecord, LLMJobExtraction

if TYPE_CHECKING:
    from ats_platform.core.db import DatabaseManager

logger = get_logger("ats_platform.gemini")

_SESSION: requests.Session | None = None
_SESSION_LOCK = threading.Lock()
_USAGE_LOCAL = threading.local()


@dataclass(slots=True)
class GeminiUsageMetadata:
    """Token usage telemetry parsed from a Gemini API usageMetadata object."""

    prompt_token_count: int = 0
    candidates_token_count: int = 0
    total_token_count: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_token_count": self.prompt_token_count,
            "candidates_token_count": self.candidates_token_count,
            "total_token_count": self.total_token_count,
        }

    def add(self, other: GeminiUsageMetadata | None) -> GeminiUsageMetadata:
        if other is None:
            return GeminiUsageMetadata(
                prompt_token_count=self.prompt_token_count,
                candidates_token_count=self.candidates_token_count,
                total_token_count=self.total_token_count,
            )
        return GeminiUsageMetadata(
            prompt_token_count=self.prompt_token_count + other.prompt_token_count,
            candidates_token_count=self.candidates_token_count + other.candidates_token_count,
            total_token_count=self.total_token_count + other.total_token_count,
        )


def _parse_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        try:
            parsed = int(cleaned)
        except ValueError:
            return None
        return parsed if parsed >= 0 else None
    return None


def parse_usage_metadata(payload: Any) -> GeminiUsageMetadata | None:
    """Extract token usage counts from a Gemini generateContent JSON payload."""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("usageMetadata")
    if not isinstance(raw, dict):
        return None
    prompt = _parse_non_negative_int(raw.get("promptTokenCount"))
    candidates = _parse_non_negative_int(raw.get("candidatesTokenCount"))
    total = _parse_non_negative_int(raw.get("totalTokenCount"))
    if prompt is None and candidates is None and total is None:
        return None
    prompt_val = prompt or 0
    candidates_val = candidates or 0
    total_val = total if total is not None else (prompt_val + candidates_val)
    return GeminiUsageMetadata(
        prompt_token_count=prompt_val,
        candidates_token_count=candidates_val,
        total_token_count=total_val,
    )


def clear_last_gemini_usage() -> None:
    """Clear any thread-local Gemini usage telemetry from a previous call."""
    _USAGE_LOCAL.last_usage = None


def get_last_gemini_usage() -> GeminiUsageMetadata | None:
    """Return the most recent thread-local Gemini usage telemetry without clearing it."""
    val = getattr(_USAGE_LOCAL, "last_usage", None)
    return val if isinstance(val, GeminiUsageMetadata) else None


def consume_last_gemini_usage() -> GeminiUsageMetadata | None:
    """Return and clear the most recent thread-local Gemini usage telemetry."""
    val = get_last_gemini_usage()
    clear_last_gemini_usage()
    return val


def get_gemini_session() -> requests.Session:
    global _SESSION
    if _SESSION is not None:
        return _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            session = requests.Session()
            retry = Retry(
                total=3,
                backoff_factor=1.0,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=frozenset({"POST"}),
                respect_retry_after_header=True,
            )
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=retry)
            session.mount("https://", adapter)
            _SESSION = session
        return _SESSION


def _sanitize_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """
    Build a Gemini-compatible OpenAPI 3.0 responseSchema from LLMJobExtraction,
    inlining enum definitions so the REST API accepts it cleanly.
    """
    defs = schema.get("$defs", {})

    def _resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_name = str(node["$ref"]).split("/")[-1]
            if ref_name in defs:
                return _resolve(dict(defs[ref_name]))
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in ("$defs", "additionalProperties", "title", "default"):
                continue
            out[k] = _resolve(v)
        return out

    resolved = _resolve(schema)
    if isinstance(resolved, dict):
        resolved.pop("$defs", None)
    return resolved


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def fetch_company_context_with_grounding(
    company: str,
    role_title: str = "",
    location: str = "",
    api_key: str | None = None,
    model: str = GEMINI_MODEL,
    timeout: float = 20.0,
) -> str:
    """
    Fetch brief grounded company context in a separate lightweight call using
    Google Search Grounding (without responseSchema to avoid API incompatibilities).
    Gracefully returns an empty string on any error.
    """
    key = (api_key if api_key is not None else GEMINI_API_KEY).strip()
    if not key or key == "your_gemini_api_key_here" or not company.strip():
        return ""

    prompt = (
        f"Provide a brief factual summary (max 3 sentences) about the company '{company.strip()}'"
        f"{f' in {location.strip()}' if location.strip() else ''}"
        f"{f' relevant to a {role_title.strip()} applicant' if role_title.strip() else ''}: "
        "its core product/domain and engineering focus."
    )
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.1},
    }

    try:
        resp = get_gemini_session().post(
            endpoint,
            headers={"x-goog-api-key": key},
            json=body,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        grounding_usage = parse_usage_metadata(payload)
        if grounding_usage is not None:
            _USAGE_LOCAL.last_usage = grounding_usage
            logger.info(
                "Gemini grounding usage | model=%s prompt_tokens=%d candidates_tokens=%d total_tokens=%d",
                model,
                grounding_usage.prompt_token_count,
                grounding_usage.candidates_token_count,
                grounding_usage.total_token_count,
            )
        candidates = payload.get("candidates", []) if isinstance(payload, dict) else []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text") or "") for p in parts).strip()
        return text[:800]
    except Exception as exc:
        logger.warning(
            "Gemini Search Grounding unavailable for '%s'; degrading gracefully: %s",
            company,
            exc,
        )
        return ""


def extract_job_facts_gemini(
    job: JobRecord,
    profile: dict[str, Any],
    api_key: str | None = None,
    model: str = GEMINI_MODEL,
    timeout: float = 45.0,
    enable_search_grounding: bool = False,
    company_context: str = "",
) -> LLMJobExtraction:
    """Extract structured job facts using Gemini native responseSchema JSON output."""
    clear_last_gemini_usage()
    key = (api_key if api_key is not None else GEMINI_API_KEY).strip()
    if not key or key == "your_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY is not configured in .env.")

    grounding_usage: GeminiUsageMetadata | None = None
    context_text = company_context.strip()
    if enable_search_grounding and not context_text:
        context_text = fetch_company_context_with_grounding(
            company=job.company,
            role_title=job.title,
            location=job.location,
            api_key=key,
            model=model,
        )
        grounding_usage = consume_last_gemini_usage()

    whitelist = ", ".join(str(x) for x in profile.get("skill_whitelist", [])[:30])
    education = profile.get("education", {})
    degree = education.get("degree", "B.Sc. in Computer Engineering")

    grounding_block = (
        "\nGROUNDED COMPANY CONTEXT (use ONLY to enrich cover_letter_company_hook; "
        "keep all requirements strictly grounded in the job posting):\n"
        f"{context_text}\n"
        if context_text
        else ""
    )

    prompt = (
        "You are an objective Technical Recruitment Fact Extractor.\n"
        "Extract ONLY verifiable facts from the job posting below. "
        "Do NOT invent numeric compatibility scores.\n\n"
        f"CANDIDATE VERIFIED PROFILE:\n"
        f"- Degree: {degree}\n"
        f"- Verified Skills Whitelist: {whitelist}\n"
        f"- Languages: Portuguese (Native), English (C1)\n"
        f"{grounding_block}\n"
        f"JOB POSTING:\n"
        f"- Title: {job.title}\n"
        f"- Company: {job.company}\n"
        f"- Location: {job.location} ({job.country})\n"
        f"- Modality Hint: {job.work_modality.value}\n"
        f"- Description:\n{job.description[:7500]}\n"
    )

    response_schema = _sanitize_gemini_schema(LLMJobExtraction.model_json_schema())
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
        },
    }

    resp = get_gemini_session().post(
        endpoint,
        headers={"x-goog-api-key": key},
        json=body,
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    extraction_usage = parse_usage_metadata(payload)
    combined_usage = (
        grounding_usage.add(extraction_usage) if grounding_usage is not None else extraction_usage
    )
    if combined_usage is not None:
        _USAGE_LOCAL.last_usage = combined_usage
    if extraction_usage is not None:
        logger.info(
            "Gemini extraction usage | model=%s prompt_tokens=%d candidates_tokens=%d total_tokens=%d",
            model,
            extraction_usage.prompt_token_count,
            extraction_usage.candidates_token_count,
            extraction_usage.total_token_count,
        )
    candidates = payload.get("candidates", [])
    if not candidates:
        raise ValueError("Gemini API returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts", [])
    raw_text = "".join(str(p.get("text") or "") for p in parts)
    cleaned = _strip_code_fences(raw_text)
    if not cleaned:
        raise ValueError("Gemini API returned empty JSON text.")
    return LLMJobExtraction.model_validate_json(cleaned)


def extract_job_facts_gemini_with_usage(
    job: JobRecord,
    profile: dict[str, Any],
    api_key: str | None = None,
    model: str = GEMINI_MODEL,
    timeout: float = 45.0,
    enable_search_grounding: bool = False,
    company_context: str = "",
) -> tuple[LLMJobExtraction, GeminiUsageMetadata | None]:
    """Extract structured job facts and return `(extraction, usage_metadata)`."""
    extraction = extract_job_facts_gemini(
        job=job,
        profile=profile,
        api_key=api_key,
        model=model,
        timeout=timeout,
        enable_search_grounding=enable_search_grounding,
        company_context=company_context,
    )
    return extraction, get_last_gemini_usage()


def evaluate_job_with_gemini(
    job: JobRecord,
    profile: dict[str, Any],
    criteria: dict[str, Any],
    api_key: str | None = None,
    model: str = GEMINI_MODEL,
    enable_search_grounding: bool | None = None,
    db: DatabaseManager | None = None,
    force: bool = False,
) -> JobRecord:
    """Run Gemini structured fact extraction followed by deterministic Python scoring."""
    grounding = (
        is_gemini_search_grounding_enabled(criteria)
        if enable_search_grounding is None
        else enable_search_grounding
    )
    extraction, _ = get_or_compute_cached_extraction(
        job=job,
        evaluator="gemini",
        model_name=model,
        extractor_fn=lambda: extract_job_facts_gemini(
            job,
            profile,
            api_key=api_key,
            model=model,
            enable_search_grounding=grounding,
        ),
        db=db,
        force=force,
    )
    sim, _ = compute_semantic_match(job.title, job.description)
    return apply_evaluation_to_job(
        job=job,
        profile=profile,
        criteria=criteria,
        extraction=extraction,
        semantic_similarity=sim,
        ai_model_name=f"Gemini ({model})",
        evaluated_by_llm=True,
        evaluated_by_cloud=True,
    )


def generate_interview_prep(
    job: JobRecord,
    profile: dict[str, Any],
    api_key: str | None = None,
    model: str = GEMINI_MODEL,
) -> str:
    """Generate a tailored technical & behavioral interview preparation dossier."""
    bio = profile.get("interview_prep_bio", {})
    key = (api_key if api_key is not None else GEMINI_API_KEY).strip()
    if key and key != "your_gemini_api_key_here":
        prompt = (
            "Create a concise, actionable technical interview preparation guide in clean Markdown (English).\n"
            f"Role: {job.title} at {job.company} ({job.location}, {job.work_modality.value})\n"
            f"Primary Stack: {job.primary_stack}\n"
            f"Matched Skills: {', '.join(job.matched_skills)}\n"
            f"Missing Skills / Gaps: {', '.join(job.missing_skills)}\n"
            f"Candidate Bio: {bio.get('pitch_opening', '')}\n"
            f"Research Bridge: {bio.get('bridge_research', '')}\n"
            f"Stamina Strategy: {bio.get('stamina_strategy', '')}\n"
            "Include: 1) 60-second Elevator Pitch, 2) Likely Technical Questions & How to Answer Honestly, "
            "3) Handling Skill Gaps, 4) Smart Questions to Ask the Interviewer."
        )
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )
        try:
            resp = get_gemini_session().post(
                endpoint,
                headers={"x-goog-api-key": key},
                json={
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.2},
                },
                timeout=35.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            prep_usage = parse_usage_metadata(payload)
            if prep_usage is not None:
                logger.info(
                    "Gemini interview prep usage | model=%s prompt_tokens=%d candidates_tokens=%d total_tokens=%d",
                    model,
                    prep_usage.prompt_token_count,
                    prep_usage.candidates_token_count,
                    prep_usage.total_token_count,
                )
            parts = payload.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(str(p.get("text") or "") for p in parts).strip()
            if text:
                return text
        except Exception as exc:
            logger.warning("Gemini interview prep fallback triggered: %s", exc)

    matched_str = ", ".join(job.matched_skills) or job.primary_stack
    missing_str = ", ".join(job.missing_skills) or "None identified"
    return (
        f"### Interview Prep Dossier: {job.title} @ {job.company}\n\n"
        f"**1. 60-Second Opening Pitch**\n"
        f"{bio.get('pitch_opening', 'Computer Engineering finalist with backend and data pipeline foundations.')}\n\n"
        f"**2. Core Technical Strengths to Highlight**\n"
        f"- Verified alignment: {matched_str}\n"
        f"- Research & metrics: {bio.get('bridge_research', 'Emphasize empirical benchmarking and clean architecture.')}\n\n"
        f"**3. Addressing Potential Gaps**\n"
        f"- Focus areas: {missing_str}\n"
        f"- Strategy: Frame transferable fundamentals ({bio.get('project_strategy', 'OOP, SQL, Linux, Git')}) and rapid onboarding.\n\n"
        f"**4. Behavioral & Operational Reliability**\n"
        f"{bio.get('stamina_strategy', 'Highlight composure under pressure and international teamwork.')}"
    )
