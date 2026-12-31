from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class JobStatus(StrEnum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    PENDING = "PENDING"


class PipelineStage(StrEnum):
    TODO = "TODO"
    READY_TO_APPLY = "READY_TO_APPLY"
    SENT = "SENT"
    INTERVIEW = "INTERVIEW"
    OFFER = "OFFER"
    ARCHIVED = "ARCHIVED"
    QUARANTINE = "QUARANTINE"
    EMPLOYER_REJECTED = "EMPLOYER_REJECTED"


class WorkModality(StrEnum):
    REMOTE = "REMOTE"
    HYBRID = "HYBRID"
    ONSITE = "ONSITE"
    UNKNOWN = "UNKNOWN"


class WorkerStatus(StrEnum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


class RoleArchetype(StrEnum):
    DOTNET_BACKEND = "DOTNET_BACKEND"
    AI_DATA_VISION = "AI_DATA_VISION"
    PYTHON_BACKEND_SYSTEMS = "PYTHON_BACKEND_SYSTEMS"
    GENERAL_SOFTWARE_ENG = "GENERAL_SOFTWARE_ENG"


class LLMJobExtraction(BaseModel):
    """Structured fact extraction schema enforced on Ollama Qwen and Google Gemini."""

    model_config = ConfigDict(extra="ignore")

    mandatory_skills: list[str] = Field(
        default_factory=list,
        description="Explicitly required technical skills, languages, frameworks, or databases.",
    )
    nice_to_have_skills: list[str] = Field(
        default_factory=list,
        description="Optional, preferred, or bonus technical skills.",
    )
    detected_min_years: float = Field(
        default=0.0,
        ge=0.0,
        le=30.0,
        description="Minimum required years of professional experience (0 if entry-level/unspecified).",
    )
    is_entry_level_or_trainee: bool = Field(
        default=False,
        description="True if the role explicitly targets Junior, Graduate, Trainee, or Entry-Level candidates.",
    )
    mandatory_languages: list[str] = Field(
        default_factory=list,
        description="Mandatory spoken/written human languages required for the role (e.g., English, Portuguese, German).",
    )
    work_modality: WorkModality = Field(
        default=WorkModality.UNKNOWN,
        description="Detected work modality: REMOTE, HYBRID, ONSITE, or UNKNOWN.",
    )
    salary_disclosed: bool = Field(
        default=False,
        description="True if a concrete salary range or compensation figure is stated in the job description.",
    )
    salary_range: str = Field(
        default="Undisclosed",
        description="Extracted salary range or 'Undisclosed'.",
    )
    primary_stack: str = Field(
        default="Software Engineering",
        description="Concise summary of the core technology stack (e.g., 'C# / .NET / SQL Server' or 'Python / TensorFlow').",
    )
    core_responsibilities: list[str] = Field(
        default_factory=list,
        description="Up to 4 concise bullet points summarizing key engineering responsibilities.",
    )
    red_flags: list[str] = Field(
        default_factory=list,
        description="Objective blockers or risks detected in the posting (e.g., 'Requires 5+ years experience', 'Mandatory German C1').",
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="Concrete alignment points between the job requirements and the candidate's verified profile.",
    )
    weaknesses: list[str] = Field(
        default_factory=list,
        description="Concrete gaps between the job requirements and the candidate's verified profile.",
    )
    cover_letter_company_hook: str = Field(
        default="",
        description="1-2 sentences tailored to the company's engineering mission and the specific role.",
    )
    cover_letter_technical_bridge: str = Field(
        default="",
        description="2-3 sentences connecting the candidate's verified projects/skills to the job's core technical stack.",
    )


class JobRecord(BaseModel):
    """Canonical job entity persisted in SQLite and returned via REST API."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    id: str
    fingerprint_hash: str = ""
    title: str
    company: str
    location: str = "Remote"
    country: str = "Portugal"
    url: str
    source: str = "Manual"
    sources: list[str] = Field(default_factory=list)
    work_modality: WorkModality = WorkModality.UNKNOWN
    role_archetype: RoleArchetype = RoleArchetype.GENERAL_SOFTWARE_ENG

    status: JobStatus = JobStatus.PENDING
    pipeline_stage: PipelineStage = PipelineStage.TODO
    archived: bool = False
    incomplete_description: bool = False

    compatibility_score: int = Field(default=0, ge=0, le=100)
    strategic_score: int = Field(default=0, ge=0, le=100)
    semantic_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    evaluated_by_llm: bool = False
    evaluated_by_cloud: bool = False
    ai_model: str = "Deterministic Engine"

    primary_stack: str = "Software Engineering"
    salary_disclosed: bool = False
    salary_range: str = "Undisclosed"
    salary_benchmark: str = ""
    detected_min_years: float = 0.0
    is_entry_level_or_trainee: bool = False

    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    mandatory_languages: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    core_responsibilities: list[str] = Field(default_factory=list)

    rejection_reason: str = ""
    ai_reasoning: str = ""
    cover_letter_company_hook: str = ""
    cover_letter_technical_bridge: str = ""
    interview_prep_guide: str = ""

    description: str = ""
    notes: str = ""
    cv_path: str = ""
    cover_letter_path: str = ""
    application_dir: str = ""
    applied_at: str = ""
    publication_date: str = Field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    )
    discovered_at: str = Field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    )
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"))

    def resolve_lifecycle_state(self) -> JobRecord:
        """
        Deterministic state machine resolver guaranteeing consistent lifecycle transitions:
        1. Active application stages (SENT, INTERVIEW, OFFER) -> forces status=APPROVED and archived=False.
        2. EMPLOYER_REJECTED -> forces status=REJECTED, pipeline_stage=ARCHIVED, and archived=True.
        3. incomplete_description == True (when not rejected) -> forces pipeline_stage=QUARANTINE and archived=False.
        4. status == REJECTED and archived == True -> forces pipeline_stage=ARCHIVED.
        """
        if self.pipeline_stage in (
            PipelineStage.SENT,
            PipelineStage.INTERVIEW,
            PipelineStage.OFFER,
        ):
            self.status = JobStatus.APPROVED
            self.archived = False
            self.incomplete_description = False
            if self.pipeline_stage == PipelineStage.SENT and not self.applied_at:
                self.applied_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
            return self

        if self.pipeline_stage == PipelineStage.EMPLOYER_REJECTED:
            self.status = JobStatus.REJECTED
            self.pipeline_stage = PipelineStage.ARCHIVED
            self.archived = True
            if not self.rejection_reason:
                self.rejection_reason = "Rejected by employer after application."
            return self

        if self.incomplete_description and self.status != JobStatus.REJECTED:
            self.pipeline_stage = PipelineStage.QUARANTINE
            self.archived = False
            return self

        if self.status == JobStatus.REJECTED:
            if self.archived or self.pipeline_stage not in (
                PipelineStage.SENT,
                PipelineStage.INTERVIEW,
                PipelineStage.OFFER,
            ):
                self.archived = True
                self.pipeline_stage = PipelineStage.ARCHIVED
            return self

        if self.archived:
            self.pipeline_stage = PipelineStage.ARCHIVED
        elif self.pipeline_stage in (PipelineStage.ARCHIVED, PipelineStage.QUARANTINE):
            if not self.incomplete_description:
                self.pipeline_stage = (
                    PipelineStage.READY_TO_APPLY
                    if (self.cv_path or self.cover_letter_path)
                    else PipelineStage.TODO
                )

        return self


class JobUpdateRequest(BaseModel):
    """Payload for updating mutable fields of a job from the Control Center."""

    model_config = ConfigDict(extra="ignore")

    status: JobStatus | None = None
    pipeline_stage: PipelineStage | None = None
    archived: bool | None = None
    notes: str | None = None
    applied_at: str | None = None
    rejection_reason: str | None = None
    title: str | None = None
    company: str | None = None
    location: str | None = None
    country: str | None = None
    work_modality: WorkModality | None = None
    description: str | None = None


class JobArchiveRequest(BaseModel):
    """Payload for archiving or unarchiving a job."""

    model_config = ConfigDict(extra="ignore")

    archived: bool = True
    reason: str | None = None


class DashboardKPIs(BaseModel):
    """Single-pass aggregated KPI counters for the Control Center header and tabs."""

    total_jobs: int = 0
    approved_active: int = 0
    todo_count: int = 0
    high_match_count: int = 0
    ready_to_apply_count: int = 0
    sent_count: int = 0
    interview_count: int = 0
    offer_count: int = 0
    quarantine_count: int = 0
    archived_count: int = 0
    rejected_count: int = 0
    pending_ai_count: int = 0
    evaluated_llm_count: int = 0
    avg_compatibility_score: float = 0.0


class PaginatedJobsResponse(BaseModel):
    """Paginated response returned by GET /api/jobs."""

    items: list[dict[str, Any]]
    total: int
    page: int
    page_size: int
    total_pages: int
    kpis: DashboardKPIs | None = None


class CandidateIdentificationConfig(BaseModel):
    """Minimal validated candidate identity block for config readiness checks."""

    model_config = ConfigDict(extra="allow")

    full_name: str = Field(min_length=1)
    email: str = Field(min_length=1)
    location: str = ""


class CandidateProfileConfig(BaseModel):
    """Read-only validation schema for candidate_profile JSON files."""

    model_config = ConfigDict(extra="allow")

    identification: CandidateIdentificationConfig
    education: dict[str, Any] = Field(default_factory=dict)
    technical_skills: dict[str, Any] = Field(default_factory=dict)


class EvaluationCriteriaConfig(BaseModel):
    """Read-only validation schema for evaluation_criteria JSON files."""

    model_config = ConfigDict(extra="allow")

    tech_domains: dict[str, Any] = Field(min_length=1)
    max_experience_years: float = Field(default=3.0, ge=0.0, le=30.0)
    min_approval_score: int = Field(default=65, ge=0, le=100)
    gemini_min_local_score: int = Field(default=70, ge=0, le=100)
    gemini_enable_search_grounding: bool = False
    gemini_max_calls_per_run: int = Field(default=25, ge=0)
    geographic_rules: dict[str, Any] = Field(default_factory=dict)
    knockout_languages: dict[str, Any] = Field(default_factory=dict)
