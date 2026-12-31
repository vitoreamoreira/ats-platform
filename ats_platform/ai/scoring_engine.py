from __future__ import annotations

import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from ats_platform.core.config import (
    GEMINI_MODEL,
    OLLAMA_MODEL,
    get_gemini_max_calls_per_run,
    get_gemini_min_local_score,
    get_logger,
    is_gemini_search_grounding_enabled,
)
from ats_platform.core.schemas import (
    JobRecord,
    JobStatus,
    LLMJobExtraction,
    PipelineStage,
    RoleArchetype,
    WorkModality,
)
from ats_platform.core.text_cleaner import (
    compute_description_hash,
    compute_location_tier,
    normalize_text,
)
from ats_platform.domain.rules import DomainGateEvaluation, evaluate_domain_gates

if TYPE_CHECKING:
    from ats_platform.ai.gemini_evaluator import GeminiUsageMetadata
    from ats_platform.core.db import DatabaseManager

logger = get_logger("ats_platform.scoring")

_DEFAULT_KNOWN_TECH_TERMS: tuple[str, ...] = (
    "c#",
    ".net",
    "asp.net core",
    "asp.net",
    "python",
    "sql",
    "sql server",
    "mysql",
    "postgresql",
    "c++",
    "c",
    "java",
    "spring boot",
    "go",
    "golang",
    "javascript",
    "typescript",
    "react",
    "angular",
    "vue",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "linux",
    "git",
    "restful apis",
    "tensorflow",
    "keras",
    "pytorch",
    "deep learning",
    "machine learning",
    "computer vision",
    "data pipelines",
    "power bi",
    "php",
    "ruby",
)


@dataclass(slots=True)
class ScoringResult:
    compatibility_score: int
    strategic_score: int
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    status: JobStatus = JobStatus.PENDING
    rejection_reason: str = ""
    score_breakdown: str = ""


def _build_whitelist_index(profile: dict[str, Any]) -> tuple[list[str], dict[str, list[str]]]:
    whitelist_raw = profile.get("skill_whitelist", [])
    whitelist = [str(s).strip() for s in whitelist_raw if str(s).strip()]

    equiv_raw = profile.get("skill_equivalences", {})
    equivalences: dict[str, list[str]] = {}
    if isinstance(equiv_raw, dict):
        for canonical, aliases in equiv_raw.items():
            key = normalize_text(str(canonical))
            if not key:
                continue
            alias_list = [key]
            if isinstance(aliases, list):
                for a in aliases:
                    na = normalize_text(str(a))
                    if na and na not in alias_list:
                        alias_list.append(na)
            equivalences[key] = alias_list

    for item in whitelist:
        norm = normalize_text(item)
        if norm and norm not in equivalences:
            equivalences[norm] = [norm]

    return whitelist, equivalences


def _term_in_text(term: str, text_norm: str) -> bool:
    """Boundary-aware substring check avoiding false hits like 'c' inside 'react'."""
    if not term or not text_norm:
        return False
    escaped = re.escape(term)
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return bool(re.search(pattern, text_norm))


def _skill_matches_whitelist(
    required_skill: str,
    whitelist: list[str],
    equivalences: dict[str, list[str]],
) -> str | None:
    """Return canonical candidate skill name if required_skill matches whitelist/equivalences."""
    req_norm = normalize_text(required_skill)
    if not req_norm:
        return None

    for canon_display in whitelist:
        canon_norm = normalize_text(canon_display)
        if req_norm == canon_norm:
            return canon_display
        aliases = equivalences.get(canon_norm, [canon_norm])
        for alias in aliases:
            if (
                req_norm == alias
                or _term_in_text(alias, req_norm)
                or _term_in_text(req_norm, alias)
            ):
                return canon_display

    for canon_norm, aliases in equivalences.items():
        if req_norm == canon_norm or any(
            req_norm == a or _term_in_text(a, req_norm) for a in aliases
        ):
            for disp in whitelist:
                if normalize_text(disp) == canon_norm:
                    return disp
            return canon_norm

    return None


def _extract_heuristic_skills_from_text(title: str, description: str) -> list[str]:
    blob = normalize_text(f"{title}\n{description[:3000]}")
    found: list[str] = []
    for term in _DEFAULT_KNOWN_TECH_TERMS:
        if _term_in_text(term, blob):
            found.append(term)
    return found


def compute_deterministic_scores(
    job: JobRecord,
    profile: dict[str, Any],
    criteria: dict[str, Any],
    extraction: LLMJobExtraction | None = None,
    semantic_similarity: float = 0.0,
    gate_eval: DomainGateEvaluation | None = None,
    evaluated_by_llm: bool | None = None,
) -> ScoringResult:
    """
    Pure deterministic Python scoring engine computing calibrated `compatibility_score`
    and `strategic_score` with strict ceilings (92 max LLM-verified, 78 max heuristic-only)
    and graduated realism deductions (missing skills, experience friction, market competition).
    """
    is_llm_verified = (
        evaluated_by_llm
        if evaluated_by_llm is not None
        else (extraction is not None or job.evaluated_by_llm)
    )
    max_years = float(criteria.get("max_experience_years", 3.0))
    if gate_eval is None:
        gate_eval = evaluate_domain_gates(
            job,
            max_experience_years=max_years,
            extracted_languages=extraction.mandatory_languages if extraction else None,
            detected_min_years=extraction.detected_min_years if extraction else None,
            is_entry_level=extraction.is_entry_level_or_trainee if extraction else None,
        )

    whitelist, equivalences = _build_whitelist_index(profile)

    if extraction is not None and (extraction.mandatory_skills or extraction.nice_to_have_skills):
        mandatory = list(extraction.mandatory_skills)
        nice_to_have = list(extraction.nice_to_have_skills)
    else:
        # Always include explicit tech terms from the job title; only mine the full body
        # heuristically when no LLM-verified skill list exists yet.
        title_skills = _extract_heuristic_skills_from_text(job.title, "")
        body_skills = (
            _extract_heuristic_skills_from_text(job.title, job.description[:1500])
            if not (is_llm_verified and (job.matched_skills or job.missing_skills))
            else []
        )
        combined_existing = list(job.matched_skills) + list(job.missing_skills)
        seen_norm: set[str] = set()
        mandatory = []
        for term in [*combined_existing, *title_skills, *body_skills]:
            tn = normalize_text(term)
            if tn and tn not in seen_norm:
                seen_norm.add(tn)
                mandatory.append(term)
        nice_to_have = []

    matched: list[str] = []
    missing: list[str] = []

    for skill in mandatory:
        hit = _skill_matches_whitelist(skill, whitelist, equivalences)
        if hit:
            if hit not in matched:
                matched.append(hit)
        else:
            clean_s = skill.strip()
            if clean_s and clean_s not in missing:
                missing.append(clean_s)

    nice_matches = 0
    for skill in nice_to_have:
        hit = _skill_matches_whitelist(skill, whitelist, equivalences)
        if hit:
            nice_matches += 1
            if hit not in matched:
                matched.append(hit)

    total_mandatory = len(mandatory)
    if total_mandatory > 0:
        matched_mandatory_count = sum(
            1 for s in mandatory if _skill_matches_whitelist(s, whitelist, equivalences) is not None
        )
        mandatory_ratio = min(1.0, matched_mandatory_count / total_mandatory)
    else:
        mandatory_ratio = 0.55 if gate_eval.is_entry_level_or_trainee else 0.45

    # Graduated missing-skill penalty (-5 to -12 pts per missing core requirement, capped at -28)
    tech_domains = criteria.get("tech_domains", {})
    distant_tags = {normalize_text(t) for t in tech_domains.get("DISTANT", {}).get("tags", [])}
    transferable_tags = {
        normalize_text(t) for t in tech_domains.get("TRANSFERABLE", {}).get("tags", [])
    }

    missing_penalty = 0.0
    for miss in missing:
        m_norm = normalize_text(miss)
        if any(_term_in_text(dt, m_norm) for dt in distant_tags if dt):
            missing_penalty += 9.5
        elif any(_term_in_text(tt, m_norm) for tt in transferable_tags if tt):
            missing_penalty += 5.0
        else:
            missing_penalty += 5.5
    missing_penalty = min(20.0, missing_penalty)

    # Experience friction penalty
    yrs = gate_eval.detected_min_years
    if yrs <= 0.5:
        exp_penalty = 0.0
    elif yrs <= 1.5:
        exp_penalty = 1.0 if gate_eval.is_entry_level_or_trainee else 3.0
    elif yrs <= 2.5:
        exp_penalty = 2.0 if gate_eval.is_entry_level_or_trainee else 7.0
    else:
        exp_penalty = 12.0

    # Market competition factor (-5 outside Tier 1 North Portugal)
    loc_tier = compute_location_tier(job.country, job.location)
    competition_penalty = 0.0 if loc_tier == "PT_NORTH" else 5.0

    # Substantive weakness friction (excluding generic salary-undisclosed remarks)
    weakness_penalty = 0.0
    if is_llm_verified and job.weaknesses and not missing:
        substantive_weaknesses = [
            w
            for w in job.weaknesses
            if "salary not disclosed" not in normalize_text(w)
            and "minor concern" not in normalize_text(w)
        ]
        weakness_penalty = min(5.0, len(substantive_weaknesses) * 1.5)

    # Calibrated base (top 1-2% reaches 84-92, strong 72-83, moderate 55-71)
    base_offset = 51.5
    skill_component = mandatory_ratio * 21.0
    skill_depth_bonus = min(6.0, len(matched) * 1.4)
    sem_clamped = max(0.0, min(1.0, semantic_similarity))
    sem_norm = max(0.0, min(1.0, (sem_clamped - 0.25) / 0.52))
    semantic_component = sem_norm * 13.0
    entry_component = 6.0 if gate_eval.is_entry_level_or_trainee else 3.0
    nice_component = min(2.0, nice_matches * 0.75)

    raw_compat = (
        base_offset
        + skill_component
        + skill_depth_bonus
        + semantic_component
        + entry_component
        + nice_component
        - missing_penalty
        - exp_penalty
        - competition_penalty
        - weakness_penalty
    )

    if not is_llm_verified:
        raw_compat *= 0.85

    if not gate_eval.passed:
        raw_compat = min(raw_compat, 35.0)

    hard_ceiling = 92 if is_llm_verified else 78
    compatibility_score = max(0, min(hard_ceiling, int(round(raw_compat))))

    # Strategic score (career ROI, mobility, compensation transparency, stack alignment)
    strategic = float(compatibility_score) * 0.80
    if gate_eval.is_entry_level_or_trainee:
        strategic += 10.0
    if gate_eval.inferred_modality == WorkModality.REMOTE:
        strategic += 6.0
    elif gate_eval.inferred_modality == WorkModality.HYBRID:
        strategic += 4.0
    if (extraction and extraction.salary_disclosed) or job.salary_disclosed:
        strategic += 4.0
    if gate_eval.role_archetype in (
        RoleArchetype.DOTNET_BACKEND,
        RoleArchetype.AI_DATA_VISION,
        RoleArchetype.PYTHON_BACKEND_SYSTEMS,
    ):
        strategic += 4.0
    if not is_llm_verified:
        strategic = min(strategic, 78.0)
    if not gate_eval.passed:
        strategic = min(strategic, 30.0)

    strategic_cap = 92 if is_llm_verified else 78
    strategic_score = max(0, min(strategic_cap, int(round(strategic))))

    min_approval = int(criteria.get("min_approval_score", 55))
    if not gate_eval.passed:
        status = JobStatus.REJECTED
        reason = gate_eval.rejection_reason
    elif compatibility_score < min_approval and extraction is not None:
        status = JobStatus.REJECTED
        reason = (
            f"Deterministic Score Gate: Compatibility {compatibility_score}/100 "
            f"below threshold {min_approval}/100 (missing: {', '.join(missing[:4]) or 'core stack match'})."
        )
    elif compatibility_score >= min_approval or gate_eval.is_entry_level_or_trainee:
        status = JobStatus.APPROVED
        reason = ""
    else:
        status = JobStatus.PENDING
        reason = ""

    breakdown = (
        f"ratio={mandatory_ratio:.2f}(26w), sem={sem_clamped:.2f}(16w), "
        f"entry={entry_component:.0f}, miss=-{missing_penalty:.1f}, "
        f"exp=-{exp_penalty:.0f}, comp=-{competition_penalty:.0f}, cap={hard_ceiling}"
    )

    return ScoringResult(
        compatibility_score=compatibility_score,
        strategic_score=strategic_score,
        matched_skills=matched,
        missing_skills=missing,
        status=status,
        rejection_reason=reason,
        score_breakdown=breakdown,
    )


def apply_evaluation_to_job(
    job: JobRecord,
    profile: dict[str, Any],
    criteria: dict[str, Any],
    extraction: LLMJobExtraction | None = None,
    semantic_similarity: float = 0.0,
    ai_model_name: str = "Deterministic Engine",
    evaluated_by_llm: bool = False,
    evaluated_by_cloud: bool = False,
) -> JobRecord:
    """Apply domain gates, extraction facts, and deterministic scoring onto a JobRecord."""
    max_years = float(criteria.get("max_experience_years", 3.0))
    gate_eval = evaluate_domain_gates(
        job,
        max_experience_years=max_years,
        extracted_languages=extraction.mandatory_languages if extraction else None,
        detected_min_years=extraction.detected_min_years if extraction else None,
        is_entry_level=extraction.is_entry_level_or_trainee if extraction else None,
    )

    scoring = compute_deterministic_scores(
        job=job,
        profile=profile,
        criteria=criteria,
        extraction=extraction,
        semantic_similarity=semantic_similarity,
        gate_eval=gate_eval,
        evaluated_by_llm=evaluated_by_llm,
    )

    job.work_modality = (
        extraction.work_modality
        if (extraction and extraction.work_modality != WorkModality.UNKNOWN)
        else gate_eval.inferred_modality
    )
    job.role_archetype = gate_eval.role_archetype
    job.detected_min_years = gate_eval.detected_min_years
    job.is_entry_level_or_trainee = gate_eval.is_entry_level_or_trainee
    job.salary_benchmark = gate_eval.salary_benchmark
    job.semantic_similarity = round(max(0.0, min(1.0, semantic_similarity)), 4)

    job.compatibility_score = scoring.compatibility_score
    job.strategic_score = scoring.strategic_score
    job.matched_skills = scoring.matched_skills
    job.missing_skills = scoring.missing_skills
    job.evaluated_by_llm = evaluated_by_llm
    job.evaluated_by_cloud = evaluated_by_cloud
    job.ai_model = ai_model_name

    if extraction is not None:
        job.mandatory_languages = extraction.mandatory_languages
        job.salary_disclosed = extraction.salary_disclosed
        job.salary_range = extraction.salary_range or "Undisclosed"
        job.primary_stack = extraction.primary_stack or job.primary_stack
        job.core_responsibilities = extraction.core_responsibilities
        job.red_flags = extraction.red_flags
        job.strengths = extraction.strengths
        job.weaknesses = extraction.weaknesses
        if extraction.cover_letter_company_hook:
            job.cover_letter_company_hook = extraction.cover_letter_company_hook
        if extraction.cover_letter_technical_bridge:
            job.cover_letter_technical_bridge = extraction.cover_letter_technical_bridge
        job.ai_reasoning = f"[{ai_model_name}] {scoring.score_breakdown}"
    else:
        job.ai_reasoning = f"[Deterministic Pre-Score] {scoring.score_breakdown}"

    # Preserve active SENT / INTERVIEW / OFFER applications from automated rejection
    if job.pipeline_stage not in (
        PipelineStage.SENT,
        PipelineStage.INTERVIEW,
        PipelineStage.OFFER,
    ):
        job.status = scoring.status
        job.rejection_reason = scoring.rejection_reason
        if scoring.status == JobStatus.REJECTED:
            job.archived = True
            job.pipeline_stage = PipelineStage.ARCHIVED

    return job.resolve_lifecycle_state()


@dataclass
class GeminiRunBudget:
    """Thread-safe per-run budget cap and token telemetry tracker for Gemini Layer 3 calls."""

    max_calls: int
    calls_made: int = 0
    cache_hits: int = 0
    fallback_count: int = 0
    prompt_tokens: int = 0
    candidates_tokens: int = 0
    total_tokens: int = 0
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self.max_calls = max(0, int(self.max_calls))

    @classmethod
    def from_criteria(cls, criteria: dict[str, Any] | None = None) -> GeminiRunBudget:
        return cls(max_calls=get_gemini_max_calls_per_run(criteria))

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.max_calls - self.calls_made)

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return self.calls_made >= self.max_calls

    def try_acquire(self) -> bool:
        """Reserve one Gemini API call slot if under cap; otherwise count a fallback."""
        with self._lock:
            if self.calls_made < self.max_calls:
                self.calls_made += 1
                return True
            self.fallback_count += 1
            return False

    def record_cache_hit(self) -> None:
        with self._lock:
            self.cache_hits += 1

    def record_usage(self, usage: GeminiUsageMetadata | dict[str, int] | None) -> None:
        if usage is None:
            return
        if isinstance(usage, dict):
            prompt = max(0, int(usage.get("prompt_token_count", 0)))
            candidates = max(0, int(usage.get("candidates_token_count", 0)))
            total = max(0, int(usage.get("total_token_count", prompt + candidates)))
        else:
            prompt = max(0, int(usage.prompt_token_count))
            candidates = max(0, int(usage.candidates_token_count))
            total = max(0, int(usage.total_token_count))
        with self._lock:
            self.prompt_tokens += prompt
            self.candidates_tokens += candidates
            self.total_tokens += total

    def summary(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_calls": self.max_calls,
                "calls_made": self.calls_made,
                "cache_hits": self.cache_hits,
                "fallback_count": self.fallback_count,
                "prompt_tokens": self.prompt_tokens,
                "candidates_tokens": self.candidates_tokens,
                "total_tokens": self.total_tokens,
            }


@dataclass(slots=True)
class HybridEvaluationResult:
    """Outcome summary returned by the 3-layer hybrid evaluation funnel (ADR-001)."""

    job: JobRecord
    layer_reached: int
    used_cache: bool = False
    cache_evaluator: str = ""
    fallback_reason: str = ""
    gemini_usage: dict[str, int] | None = None


def get_valid_cached_extraction(
    db: DatabaseManager | None,
    job: JobRecord,
    evaluator: str,
    model_name: str,
) -> LLMJobExtraction | None:
    """Return a validated cached LLMJobExtraction if present in SQLite, else None."""
    if db is None:
        return None
    desc_hash = compute_description_hash(job.title, job.company, job.description)
    cached_payload = db.get_cached_llm_evaluation(desc_hash, evaluator, model_name)
    if cached_payload is None:
        return None
    try:
        return LLMJobExtraction.model_validate(cached_payload)
    except ValidationError as exc:
        logger.warning(
            "Invalid cached LLM payload for %s/%s (%s); recomputing.",
            evaluator,
            model_name,
            exc,
        )
        return None


def get_or_compute_cached_extraction(
    job: JobRecord,
    evaluator: str,
    model_name: str,
    extractor_fn: Callable[[], LLMJobExtraction],
    db: DatabaseManager | None = None,
    force: bool = False,
) -> tuple[LLMJobExtraction, bool]:
    """Return `(extraction, cache_hit)` using the SQLite description-hash cache unless `force=True`."""
    if not force:
        cached = get_valid_cached_extraction(db, job, evaluator, model_name)
        if cached is not None:
            return cached, True

    extraction = extractor_fn()
    if db is not None:
        desc_hash = compute_description_hash(job.title, job.company, job.description)
        db.store_cached_llm_evaluation(
            desc_hash,
            evaluator,
            model_name,
            extraction.model_dump(mode="json"),
        )
    return extraction, False


def evaluate_job_hybrid(
    job: JobRecord,
    profile: dict[str, Any],
    criteria: dict[str, Any],
    *,
    db: DatabaseManager | None = None,
    force: bool = False,
    allow_ollama: bool = True,
    allow_gemini: bool = True,
    gemini_api_key: str | None = None,
    ollama_model: str | None = None,
    gemini_model: str | None = None,
    enable_search_grounding: bool | None = None,
    gemini_budget: GeminiRunBudget | None = None,
) -> HybridEvaluationResult:
    """
    Execute the 3-layer hybrid evaluation funnel (ADR-001):
    - Layer 1: Deterministic hard domain, seniority, language, and geography rules.
    - Layer 2: Local semantic matching + local Ollama structured extraction (cached).
    - Layer 3: Cloud Gemini structured extraction (+ optional Search Grounding, cached)
      only when API key is configured, local score >= threshold, and per-run budget allows.
    """
    max_years = float(criteria.get("max_experience_years", 3.0))
    gate_eval = evaluate_domain_gates(job, max_experience_years=max_years)
    if not gate_eval.passed:
        rejected = apply_evaluation_to_job(
            job=job,
            profile=profile,
            criteria=criteria,
            extraction=None,
            semantic_similarity=0.0,
            ai_model_name="Deterministic Gate (Layer 1)",
            evaluated_by_llm=False,
            evaluated_by_cloud=False,
        )
        return HybridEvaluationResult(job=rejected, layer_reached=1)

    from ats_platform.ai import gemini_evaluator, ollama_evaluator
    from ats_platform.ai.semantic_matcher import compute_semantic_match

    resolved_ollama_model = (ollama_model or OLLAMA_MODEL).strip()
    resolved_gemini_model = (gemini_model or GEMINI_MODEL).strip()
    grounding = (
        is_gemini_search_grounding_enabled(criteria)
        if enable_search_grounding is None
        else enable_search_grounding
    )
    fallback_reasons: list[str] = []

    sim, _ = compute_semantic_match(job.title, job.description)
    local_extraction: LLMJobExtraction | None = None
    local_used_cache = False

    if allow_ollama:
        try:
            local_extraction, local_used_cache = get_or_compute_cached_extraction(
                job=job,
                evaluator="ollama",
                model_name=resolved_ollama_model,
                extractor_fn=lambda: ollama_evaluator.extract_job_facts_ollama(
                    job, profile, model=resolved_ollama_model
                ),
                db=db,
                force=force,
            )
        except Exception as exc:
            logger.warning("Layer 2 Ollama fallback for %s: %s", job.id, exc)
            fallback_reasons.append(f"ollama_fallback: {exc}")

    local_job = apply_evaluation_to_job(
        job=job.model_copy(deep=True),
        profile=profile,
        criteria=criteria,
        extraction=local_extraction,
        semantic_similarity=sim,
        ai_model_name=(
            f"Ollama ({resolved_ollama_model})"
            if local_extraction is not None
            else "Deterministic Engine"
        ),
        evaluated_by_llm=local_extraction is not None,
        evaluated_by_cloud=False,
    )

    effective_key = (
        gemini_api_key if gemini_api_key is not None else gemini_evaluator.GEMINI_API_KEY
    ).strip()
    has_gemini_key = bool(effective_key and effective_key != "your_gemini_api_key_here")
    min_local_score = get_gemini_min_local_score(criteria)

    qualifies_for_cloud = (
        allow_gemini
        and local_job.status != JobStatus.REJECTED
        and local_job.compatibility_score >= min_local_score
    )
    if not qualifies_for_cloud or not has_gemini_key:
        if qualifies_for_cloud and not has_gemini_key:
            fallback_reasons.append("gemini_api_key_missing")
        return HybridEvaluationResult(
            job=local_job,
            layer_reached=2,
            used_cache=local_used_cache,
            cache_evaluator="ollama" if local_used_cache else "",
            fallback_reason="; ".join(fallback_reasons),
        )

    if not force:
        cached_cloud = get_valid_cached_extraction(db, local_job, "gemini", resolved_gemini_model)
        if cached_cloud is not None:
            if gemini_budget is not None:
                gemini_budget.record_cache_hit()
            cloud_job = apply_evaluation_to_job(
                job=local_job.model_copy(deep=True),
                profile=profile,
                criteria=criteria,
                extraction=cached_cloud,
                semantic_similarity=sim,
                ai_model_name=f"Gemini ({resolved_gemini_model})",
                evaluated_by_llm=True,
                evaluated_by_cloud=True,
            )
            return HybridEvaluationResult(
                job=cloud_job,
                layer_reached=3,
                used_cache=True,
                cache_evaluator="gemini",
            )

    if gemini_budget is not None:
        allowed = gemini_budget.try_acquire()
        calls_made = gemini_budget.calls_made
        max_calls = gemini_budget.max_calls
    else:
        max_calls = get_gemini_max_calls_per_run(criteria)
        calls_made = 0
        allowed = max_calls > 0

    if not allowed:
        logger.warning(
            "Gemini per-run budget cap reached; falling back to Layer 2 local evaluation | "
            "job_id=%s calls_made=%d max_calls=%d",
            job.id,
            calls_made,
            max_calls,
        )
        fallback_reasons.append(f"gemini_budget_cap_reached ({calls_made}/{max_calls})")
        return HybridEvaluationResult(
            job=local_job,
            layer_reached=2,
            used_cache=local_used_cache,
            cache_evaluator="ollama" if local_used_cache else "",
            fallback_reason="; ".join(fallback_reasons),
        )

    try:
        gemini_evaluator.clear_last_gemini_usage()
        cloud_extraction = gemini_evaluator.extract_job_facts_gemini(
            local_job,
            profile,
            api_key=effective_key,
            model=resolved_gemini_model,
            enable_search_grounding=grounding,
        )
        usage = gemini_evaluator.consume_last_gemini_usage()
        usage_dict = usage.to_dict() if usage is not None else None
        if usage is not None and gemini_budget is not None:
            gemini_budget.record_usage(usage)
        if db is not None:
            desc_hash = compute_description_hash(
                local_job.title, local_job.company, local_job.description
            )
            db.store_cached_llm_evaluation(
                desc_hash,
                "gemini",
                resolved_gemini_model,
                cloud_extraction.model_dump(mode="json"),
            )
        cloud_job = apply_evaluation_to_job(
            job=local_job.model_copy(deep=True),
            profile=profile,
            criteria=criteria,
            extraction=cloud_extraction,
            semantic_similarity=sim,
            ai_model_name=f"Gemini ({resolved_gemini_model})",
            evaluated_by_llm=True,
            evaluated_by_cloud=True,
        )
        return HybridEvaluationResult(
            job=cloud_job,
            layer_reached=3,
            used_cache=False,
            cache_evaluator="",
            gemini_usage=usage_dict,
        )
    except Exception as exc:
        logger.warning(
            "Layer 3 Gemini fallback to Layer 2 local result for %s: %s",
            job.id,
            exc,
        )
        fallback_reasons.append(f"gemini_fallback: {exc}")
        return HybridEvaluationResult(
            job=local_job,
            layer_reached=2,
            used_cache=local_used_cache,
            cache_evaluator="ollama" if local_used_cache else "",
            fallback_reason="; ".join(fallback_reasons),
        )


def evaluate_jobs_hybrid(
    jobs: Sequence[JobRecord],
    profile: dict[str, Any],
    criteria: dict[str, Any],
    *,
    db: DatabaseManager | None = None,
    force: bool = False,
    allow_ollama: bool = True,
    allow_gemini: bool = True,
    gemini_api_key: str | None = None,
    ollama_model: str | None = None,
    gemini_model: str | None = None,
    enable_search_grounding: bool | None = None,
    gemini_budget: GeminiRunBudget | None = None,
) -> tuple[list[HybridEvaluationResult], GeminiRunBudget]:
    """Run `evaluate_job_hybrid` across a batch while enforcing one shared Gemini call budget."""
    budget = gemini_budget if gemini_budget is not None else GeminiRunBudget.from_criteria(criteria)
    results: list[HybridEvaluationResult] = []
    for job in jobs:
        results.append(
            evaluate_job_hybrid(
                job,
                profile,
                criteria,
                db=db,
                force=force,
                allow_ollama=allow_ollama,
                allow_gemini=allow_gemini,
                gemini_api_key=gemini_api_key,
                ollama_model=ollama_model,
                gemini_model=gemini_model,
                enable_search_grounding=enable_search_grounding,
                gemini_budget=budget,
            )
        )
    if budget.calls_made or budget.cache_hits or budget.fallback_count:
        logger.info(
            "Hybrid batch Gemini telemetry | calls=%d/%d cache_hits=%d fallbacks=%d "
            "prompt_tokens=%d candidates_tokens=%d total_tokens=%d",
            budget.calls_made,
            budget.max_calls,
            budget.cache_hits,
            budget.fallback_count,
            budget.prompt_tokens,
            budget.candidates_tokens,
            budget.total_tokens,
        )
    return results, budget
