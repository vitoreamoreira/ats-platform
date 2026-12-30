from __future__ import annotations

import json
import re
import threading
import time
from typing import TYPE_CHECKING, Any

import requests
from requests.adapters import HTTPAdapter

from ats_platform.ai.scoring_engine import (
    apply_evaluation_to_job,
    get_or_compute_cached_extraction,
)
from ats_platform.ai.semantic_matcher import compute_semantic_match
from ats_platform.core.config import OLLAMA_HOST, OLLAMA_MODEL, get_logger
from ats_platform.core.schemas import JobRecord, LLMJobExtraction

if TYPE_CHECKING:
    from ats_platform.core.db import DatabaseManager

logger = get_logger("ats_platform.ollama")

_SESSION: requests.Session | None = None
_SESSION_LOCK = threading.Lock()
_HEALTH_LOCK = threading.Lock()
_HEALTH_CACHE: dict[str, tuple[float, bool, bool]] = {}


def get_ollama_session() -> requests.Session:
    global _SESSION
    if _SESSION is not None:
        return _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            session = requests.Session()
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8)
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            _SESSION = session
        return _SESSION


def _model_name_matches(requested: str, installed: str) -> bool:
    req = requested.strip().lower()
    inst = installed.strip().lower()
    if req == inst:
        return True
    if ":" not in req and inst == f"{req}:latest":
        return True
    if ":" not in inst and req == f"{inst}:latest":
        return True
    return False


def check_ollama_model_ready(
    model: str = OLLAMA_MODEL,
    timeout: float = 2.0,
) -> tuple[bool, bool]:
    """Return `(daemon_online, model_installed)` by querying Ollama `/api/tags`."""
    try:
        resp = get_ollama_session().get(f"{OLLAMA_HOST}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return False, False
        payload = resp.json()
        models = payload.get("models", []) if isinstance(payload, dict) else []
        for entry in models:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or entry.get("model") or "")
            if name and _model_name_matches(model, name):
                return True, True
        return True, False
    except (requests.RequestException, ValueError):
        return False, False


def get_cached_ollama_status(
    model: str = OLLAMA_MODEL,
    ttl_seconds: float = 10.0,
    timeout: float = 1.5,
) -> tuple[bool, bool]:
    """Cached wrapper around `check_ollama_model_ready()` to keep `/api/status` snappy."""
    now = time.monotonic()
    with _HEALTH_LOCK:
        cached = _HEALTH_CACHE.get(model)
        if cached is not None and (now - cached[0]) < ttl_seconds:
            return cached[1], cached[2]

    online, model_ok = check_ollama_model_ready(model=model, timeout=timeout)
    with _HEALTH_LOCK:
        _HEALTH_CACHE[model] = (time.monotonic(), online, model_ok)
    return online, model_ok


def check_ollama_health(timeout: float = 2.5) -> bool:
    """Return True if the local Ollama daemon responds to /api/tags."""
    online, _ = check_ollama_model_ready(timeout=timeout)
    return online


def _build_extraction_prompt(job: JobRecord, profile: dict[str, Any]) -> str:
    whitelist = ", ".join(str(x) for x in profile.get("skill_whitelist", [])[:25])
    education = profile.get("education", {})
    degree = education.get("degree", "B.Sc. in Computer Engineering")
    return (
        "You are an objective Technical Recruitment Fact Extractor.\n"
        "Extract ONLY verifiable facts from the job posting below into the strict JSON schema.\n"
        "DO NOT invent numeric compatibility scores. Leave all scoring to Python.\n\n"
        f"CANDIDATE VERIFIED PROFILE SUMMARY:\n"
        f"- Degree: {degree}\n"
        f"- Verified Skills Whitelist: {whitelist}\n"
        f"- Languages: Portuguese (Native), English (C1)\n\n"
        f"JOB POSTING:\n"
        f"- Title: {job.title}\n"
        f"- Company: {job.company}\n"
        f"- Location: {job.location} ({job.country})\n"
        f"- Modality Hint: {job.work_modality.value}\n"
        f"- Description:\n{job.description[:5500]}\n"
    )


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_job_facts_ollama(
    job: JobRecord,
    profile: dict[str, Any],
    model: str = OLLAMA_MODEL,
    timeout: float = 90.0,
) -> LLMJobExtraction:
    """Extract structured job facts from Ollama using native Pydantic JSON Schema output."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Extract structured job posting facts strictly matching the JSON schema. "
                    "Use clean English. Never hallucinate candidate skills not in the whitelist."
                ),
            },
            {
                "role": "user",
                "content": _build_extraction_prompt(job, profile),
            },
        ],
        "stream": False,
        "format": LLMJobExtraction.model_json_schema(),
        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
        },
        "keep_alive": "15m",
    }

    resp = get_ollama_session().post(
        f"{OLLAMA_HOST}/api/chat",
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    content = ""
    if isinstance(data, dict):
        msg = data.get("message")
        if isinstance(msg, dict):
            content = str(msg.get("content") or "")
        elif "response" in data:
            content = str(data.get("response") or "")

    cleaned_json = _strip_code_fences(content)
    if not cleaned_json:
        raise ValueError("Ollama returned an empty structured response.")
    return LLMJobExtraction.model_validate_json(cleaned_json)


def evaluate_job_with_ollama(
    job: JobRecord,
    profile: dict[str, Any],
    criteria: dict[str, Any],
    model: str = OLLAMA_MODEL,
    db: DatabaseManager | None = None,
    force: bool = False,
) -> JobRecord:
    """Run Ollama structured extraction followed by deterministic Python scoring."""
    extraction, _ = get_or_compute_cached_extraction(
        job=job,
        evaluator="ollama",
        model_name=model,
        extractor_fn=lambda: extract_job_facts_ollama(job, profile, model=model),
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
        ai_model_name=f"Ollama ({model})",
        evaluated_by_llm=True,
        evaluated_by_cloud=False,
    )


def build_offline_extraction_fallback(job: JobRecord) -> LLMJobExtraction:
    """Deterministic extraction object used when neither Ollama nor Gemini is reachable."""
    return LLMJobExtraction(
        primary_stack=job.primary_stack or "Software Engineering",
        work_modality=job.work_modality,
        cover_letter_company_hook=(
            f"I am excited to apply for the {job.title} position at {job.company}, "
            "bringing a strong academic foundation in software architecture and applied systems research."
        ),
        cover_letter_technical_bridge=(
            "My engineering background spans backend services, relational databases, and data pipelines, "
            "combining clean code practices with methodical problem solving."
        ),
    )


def parse_extraction_dict(raw: dict[str, Any]) -> LLMJobExtraction:
    """Validate an already-parsed dictionary into LLMJobExtraction."""
    return LLMJobExtraction.model_validate(json.loads(json.dumps(raw)))
