from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfReader

from ats_platform.ai.scoring_engine import apply_evaluation_to_job
from ats_platform.ai.semantic_matcher import compute_semantic_match
from ats_platform.api.server import create_app
from ats_platform.core.config import (
    CANDIDATE_PROFILE_PATH,
    TECTONIC_BIN_PATH,
    WEB_DIR,
    get_logger,
    load_candidate_profile,
    load_evaluation_criteria,
)
from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import (
    JobRecord,
    JobStatus,
    LLMJobExtraction,
    PipelineStage,
    WorkModality,
)
from ats_platform.core.text_cleaner import compute_job_fingerprint, normalize_publication_date
from ats_platform.domain.rules import (
    check_domain_block,
    check_geographic_block,
    check_language_knockout,
    check_seniority_knockout,
)
from ats_platform.latex.generator import (
    _render_cover_letter_tex,
    _render_cv_tex,
    generate_application_documents,
)
from ats_platform.scrapers.resilient_extractor import validate_public_http_url

logger = get_logger("ats_platform.audit")


def _verify_subsystem_1_sqlite_and_dedup(tmp_dir: Path) -> None:
    db_path = tmp_dir / "audit_test.db"
    db = DatabaseManager(db_path)

    with db.get_connection() as conn:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        assert mode == "wal", f"Expected WAL mode, got {mode}"
        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='jobs'"
            ).fetchall()
        }
        for req_idx in (
            "idx_jobs_filter_sort",
            "idx_jobs_pub_date",
            "idx_jobs_fingerprint",
            "idx_jobs_eval_llm",
            "idx_jobs_pipeline",
        ):
            assert req_idx in indexes, f"Missing index {req_idx}"

    assert normalize_publication_date("29/09/2026").startswith("2026-09-29")
    assert len(normalize_publication_date("há 2 dias")) == 19
    assert len(normalize_publication_date("yesterday")) == 19

    fp1 = compute_job_fingerprint(
        "Acme Tech Lda", "Junior .NET Developer (M/F)", "Portugal", "Porto"
    )
    fp2 = compute_job_fingerprint(
        "Acme Tech", "Junior .NET Developer", "Portugal", "Porto, Portugal"
    )
    assert fp1 == fp2, "Semantic fingerprint failed to match cross-board duplicate"

    job1 = JobRecord(
        id="job001",
        fingerprint_hash=fp1,
        title="Junior .NET Developer (M/F)",
        company="Acme Tech Lda",
        location="Porto",
        country="Portugal",
        url="https://linkedin.com/jobs/view/123?utm_source=test",
        source="LinkedIn",
        work_modality=WorkModality.HYBRID,
        status=JobStatus.APPROVED,
        compatibility_score=85,
        strategic_score=80,
        matched_skills=["C#", ".NET", "SQL"],
        description="Build ASP.NET Core RESTful APIs with SQL Server and C# in Porto.",
    )
    _, is_new_1 = db.upsert_job(job1, deduplicate=True)
    assert is_new_1 is True

    job2 = JobRecord(
        id="job002",
        fingerprint_hash=fp2,
        title="Junior .NET Developer",
        company="Acme Tech",
        location="Porto, Portugal",
        country="Portugal",
        url="https://net-empregos.com/999",
        source="Net-Empregos",
        work_modality=WorkModality.HYBRID,
        status=JobStatus.APPROVED,
        compatibility_score=85,
        description="Build ASP.NET Core RESTful APIs with SQL Server and C# in Porto.",
    )
    merged, is_new_2 = db.upsert_job(job2, deduplicate=True)
    assert is_new_2 is False, "Cross-board duplicate should merge instead of inserting"
    assert set(merged.sources) == {"LinkedIn", "Net-Empregos"}, (
        f"Unexpected sources: {merged.sources}"
    )

    fts_res = db.query_jobs_paginated(tab="active", search="ASP.NET", page=1, page_size=10)
    assert fts_res.total == 1, f"Expected 1 FTS5 match, got {fts_res.total}"
    assert "description" not in fts_res.items[0], "List query should omit heavy full description"
    assert "interview_prep_guide" not in fts_res.items[0], (
        "List query should omit interview_prep_guide"
    )

    # Special token C# search must NOT match unrelated jobs starting with 'c'
    non_csharp = JobRecord(
        id="job_cloud_only",
        title="Cloud Company Coordinator",
        company="CloudCorp",
        location="Guimarães",
        country="Portugal",
        url="https://example.com/cloud-only",
        source="Manual",
        work_modality=WorkModality.HYBRID,
        status=JobStatus.APPROVED,
        compatibility_score=70,
        description="Coordinate cloud platform migrations and client communication.",
    )
    usa_job = JobRecord(
        id="job_usa_only",
        title="Graduate Software Engineer",
        company="USCorp",
        location="New York",
        country="USA",
        url="https://example.com/usa-only",
        source="Manual",
        work_modality=WorkModality.ONSITE,
        status=JobStatus.APPROVED,
        compatibility_score=65,
        description="Software engineering in New York.",
    )
    db.upsert_job(non_csharp, deduplicate=False)
    db.upsert_job(usa_job, deduplicate=False)

    csharp_res = db.query_jobs_paginated(tab="active", search="C#", page=1, page_size=10)
    assert csharp_res.total == 1 and csharp_res.items[0]["id"] == "job001", (
        f"Expected strictly 1 C# match (job001), got {csharp_res.total}"
    )

    # Region filters: accented Guimarães in PT_NORTH, USA & Portugal excluded from EUROPE
    pt_north_res = db.query_jobs_paginated(tab="active", region="PT_NORTH", page=1, page_size=10)
    pt_north_ids = {item["id"] for item in pt_north_res.items}
    assert "job_cloud_only" in pt_north_ids and "job001" in pt_north_ids, (
        f"Expected Guimarães and Porto in PT_NORTH, got {pt_north_ids}"
    )
    europe_res = db.query_jobs_paginated(tab="active", region="EUROPE", page=1, page_size=10)
    europe_ids = {item["id"] for item in europe_res.items}
    assert "job_usa_only" not in europe_ids and "job001" not in europe_ids, (
        f"EUROPE filter leaked non-EU rows: {europe_ids}"
    )

    # upsert_job must preserve LLM evaluations across heuristic re-scrapes
    llm_job = JobRecord(
        id="job_llm_keep",
        fingerprint_hash="fp_llm_keep",
        title="Junior Python Engineer",
        company="AI Labs",
        location="Porto",
        country="Portugal",
        url="https://example.com/llm-keep",
        source="Greenhouse",
        status=JobStatus.APPROVED,
        pipeline_stage=PipelineStage.READY_TO_APPLY,
        evaluated_by_llm=True,
        ai_model="Gemini (gemini-2.5-flash)",
        compatibility_score=84,
        strategic_score=81,
        strengths=["Strong Python alignment"],
        description="Python backend engineering.",
    )
    db.upsert_job(llm_job, deduplicate=True)
    rescraped = JobRecord(
        id="job_llm_keep_2",
        fingerprint_hash="fp_llm_keep",
        title="Junior Python Engineer",
        company="AI Labs",
        location="Porto",
        country="Portugal",
        url="https://example.com/llm-keep",
        source="LinkedIn",
        status=JobStatus.PENDING,
        evaluated_by_llm=False,
        compatibility_score=52,
        description="Python backend engineering.",
    )
    kept, is_new_keep = db.upsert_job(rescraped, deduplicate=True)
    assert is_new_keep is False
    assert kept.evaluated_by_llm is True and kept.compatibility_score == 84
    assert kept.pipeline_stage == PipelineStage.READY_TO_APPLY
    assert set(kept.sources) == {"Greenhouse", "LinkedIn"}

    # deduplicate_fingerprints collapses duplicate rows
    dup_a = JobRecord(
        id="dup_a",
        fingerprint_hash="fp_dup_test",
        title="Backend Dev",
        company="DupCo",
        url="https://example.com/dup-a",
        source="SourceA",
        status=JobStatus.APPROVED,
        pipeline_stage=PipelineStage.SENT,
        description="Short.",
    )
    dup_b = JobRecord(
        id="dup_b",
        fingerprint_hash="fp_dup_test",
        title="Backend Dev",
        company="DupCo",
        url="https://example.com/dup-b",
        source="SourceB",
        status=JobStatus.REJECTED,
        description="Much longer job description for merging.",
    )
    db.upsert_job(dup_a, deduplicate=False)
    db.upsert_job(dup_b, deduplicate=False)
    removed = db.deduplicate_fingerprints()
    assert removed == 1, f"Expected 1 duplicate removed, got {removed}"
    surv = db.get_job_by_id("dup_a")
    assert surv is not None and surv.pipeline_stage == PipelineStage.SENT
    assert set(surv.sources) == {"SourceA", "SourceB"}
    assert "Much longer" in surv.description

    # State machine invariants
    sent_job = db.update_job(
        "job001",
        {"pipeline_stage": PipelineStage.SENT, "status": JobStatus.REJECTED, "archived": True},
    )
    assert sent_job is not None
    assert sent_job.status == JobStatus.APPROVED and sent_job.archived is False

    emp_rej = db.update_job("job001", {"pipeline_stage": PipelineStage.EMPLOYER_REJECTED})
    assert emp_rej is not None
    assert (
        emp_rej.status == JobStatus.REJECTED
        and emp_rej.archived is True
        and emp_rej.pipeline_stage == PipelineStage.ARCHIVED
    )

    quarantine_job = JobRecord(
        id="job_q",
        title="Graduate Python Dev",
        company="Beta",
        url="https://example.com/q",
        incomplete_description=True,
    ).resolve_lifecycle_state()
    assert quarantine_job.pipeline_stage == PipelineStage.QUARANTINE and not quarantine_job.archived

    print(
        "[PASS] Subsystem 1: SQLite WAL, Indexes, Fingerprint Deduplication, FTS5 & State Invariants"
    )


def _verify_subsystem_2_domain_and_scoring() -> None:
    # 3-Tier Geography Gate
    assert check_geographic_block("Portugal", "Porto", WorkModality.ONSITE).passed is True
    assert check_geographic_block("Portugal", "Lisbon", WorkModality.ONSITE).passed is False
    assert check_geographic_block("Portugal", "Lisbon", WorkModality.REMOTE).passed is True
    assert check_geographic_block("Switzerland", "Zurich", WorkModality.ONSITE).passed is True
    assert check_geographic_block("USA", "New York", WorkModality.ONSITE).passed is False
    assert (
        check_geographic_block(
            "USA", "Remote Worldwide", WorkModality.REMOTE, "Work from anywhere worldwide"
        ).passed
        is True
    )

    # Language Gate
    assert check_language_knockout("Junior Dev", "English and Portuguese required.").passed is True
    assert (
        check_language_knockout(
            "Junior Dev", "Requirements:\nFluent German (C1) is mandatory."
        ).passed
        is False
    )
    assert (
        check_language_knockout("Junior Dev", "Requirements:\nAlemão (C1) obrigatório.").passed
        is False
    )
    assert (
        check_language_knockout("Junior Dev", "Requirements:\nNative French required.").passed
        is False
    )
    assert (
        check_language_knockout("Junior Dev", "Requirements:\nFrancês fluente obrigatório.").passed
        is False
    )
    assert check_language_knockout("Junior Dev", "German is a nice to have bonus.").passed is True

    # Seniority & Domain Gates
    assert (
        check_seniority_knockout("Junior .NET Software Engineer", "0-2 years experience").passed
        is True
    )
    assert (
        check_seniority_knockout(
            "Junior Dev", "We have 10 years in business serving clients."
        ).passed
        is True
    )
    assert (
        check_seniority_knockout("Software Developer", "We have 10 years in the industry.").passed
        is True
    )
    assert check_seniority_knockout("Senior Associate Manager", "Lead a team").passed is False
    assert (
        check_seniority_knockout("Senior Backend Engineer", "5+ years experience").passed is False
    )
    assert (
        check_seniority_knockout(
            "Software Developer", "Minimum 4 years of experience required."
        ).passed
        is False
    )
    assert (
        check_domain_block("OutSystems Developer", "Low-code OutSystems platform").passed is False
    )
    assert check_domain_block("Accountant", "Manage invoices and payroll").passed is False

    # Deterministic Scoring Engine
    profile = load_candidate_profile(demo_mode=True)
    criteria = load_evaluation_criteria(demo_mode=True)
    job = JobRecord(
        id="score_test",
        title="Graduate C# / .NET Backend Engineer",
        company="EuroCloud",
        location="Porto, Portugal",
        country="Portugal",
        url="https://example.com/dotnet",
        work_modality=WorkModality.HYBRID,
        description="Looking for a Graduate C# and ASP.NET Core developer with SQL Server and Git.",
    )
    extraction = LLMJobExtraction(
        mandatory_skills=["C#", "ASP.NET Core", "MS SQL", "Git"],
        nice_to_have_skills=["Linux", "REST API"],
        detected_min_years=0.0,
        is_entry_level_or_trainee=True,
        mandatory_languages=["English", "Portuguese"],
        work_modality=WorkModality.HYBRID,
        primary_stack="C# / .NET / SQL Server",
    )
    sim, _ = compute_semantic_match(job.title, job.description)
    evaluated = apply_evaluation_to_job(
        job,
        profile,
        criteria,
        extraction=extraction,
        semantic_similarity=sim,
        ai_model_name="Audit-Deterministic",
        evaluated_by_llm=True,
    )
    assert evaluated.status == JobStatus.APPROVED
    assert 72 <= evaluated.compatibility_score <= 92, (
        f"Expected 72..92, got {evaluated.compatibility_score}"
    )
    assert "C#" in evaluated.matched_skills and "SQL" in str(evaluated.matched_skills)

    heuristic_only = apply_evaluation_to_job(
        job.model_copy(deep=True),
        profile,
        criteria,
        extraction=None,
        semantic_similarity=0.95,
        evaluated_by_llm=False,
    )
    assert heuristic_only.compatibility_score <= 78, (
        f"Expected <=78 heuristic cap, got {heuristic_only.compatibility_score}"
    )

    print(
        "[PASS] Subsystem 2: Precompiled Domain Rules (Geo/Lang/Seniority/Domain) & Deterministic Scoring"
    )


def _verify_subsystem_3_latex_generation(tmp_dir: Path) -> None:
    profile_demo = load_candidate_profile(demo_mode=True)
    job = JobRecord(
        id="latex01",
        title="Junior .NET & Python Engineer",
        company="Helvetia Systems AG",
        location="Zurich",
        country="Switzerland",
        url="https://example.com/zurich",
        matched_skills=["C#", ".NET", "Python", "SQL"],
        cover_letter_company_hook="I am excited to contribute to Helvetia Systems AG's reliable engineering platform in Zurich.",
        cover_letter_technical_bridge="My engineering background spans C#, .NET, Python, and SQL Server pipelines with reproducible benchmark rigor.",
    )

    cv_tex = _render_cv_tex(job, profile_demo, compact_level=0)
    cl_tex = _render_cover_letter_tex(job, profile_demo, compact_level=0)
    assert "VAR_" not in cv_tex, "Unreplaced VAR_ token found in CV template"
    assert "VAR_" not in cl_tex, "Unreplaced VAR_ token found in Cover Letter template"
    assert "Alex Rivera" in cv_tex and "Alex Rivera" in cl_tex

    tectonic_available = TECTONIC_BIN_PATH.is_file() or bool(shutil.which("tectonic"))
    if tectonic_available:
        demo_out = tmp_dir / "demo_pdfs"
        artifacts = generate_application_documents(job, demo_mode=True, output_dir=demo_out)
        assert artifacts.cv_pdf_path.is_file() and artifacts.cover_letter_pdf_path.is_file()
        assert artifacts.cv_pages == 1, f"Demo CV exceeded 1 page: {artifacts.cv_pages}"
        assert artifacts.cover_letter_pages == 1, (
            f"Demo CL exceeded 1 page: {artifacts.cover_letter_pages}"
        )
        assert len(PdfReader(str(artifacts.cv_pdf_path)).pages) == 1
        assert len(PdfReader(str(artifacts.cover_letter_pdf_path)).pages) == 1

        if CANDIDATE_PROFILE_PATH.is_file():
            real_out = tmp_dir / "real_pdfs"
            real_artifacts = generate_application_documents(
                job, demo_mode=False, output_dir=real_out
            )
            assert real_artifacts.cv_pages == 1, (
                f"Real CV exceeded 1 page: {real_artifacts.cv_pages}"
            )
            assert real_artifacts.cover_letter_pages == 1, (
                f"Real CL exceeded 1 page: {real_artifacts.cover_letter_pages}"
            )
            print(
                "[PASS] Subsystem 3: Parameterized 1-Page LaTeX PDF Compilation (Demo + Real Profile)"
            )
        else:
            print("[PASS] Subsystem 3: Parameterized 1-Page LaTeX PDF Compilation (Demo Profile)")
    else:
        print(
            "[PASS] Subsystem 3: Parameterized LaTeX Template Rendering (Tectonic binary absent in environment)"
        )


def _verify_subsystem_4_fastapi_and_web(tmp_dir: Path) -> None:
    db = DatabaseManager(tmp_dir / "api_audit.db")
    seed = JobRecord(
        id="api_job_1",
        title="Junior Python Backend Engineer",
        company="Porto Cloud Labs",
        location="Porto",
        country="Portugal",
        url="https://example.com/api-job-1",
        status=JobStatus.APPROVED,
        compatibility_score=88,
        strategic_score=84,
        matched_skills=["Python", "SQL", "Linux"],
        description="Build FastAPI services and PostgreSQL/SQL pipelines in Porto.",
    )
    db.upsert_job(seed)

    app = create_app(db_manager=db, demo_mode=True)
    client = TestClient(app)

    # Security lockdown: external Origin / Host must return HTTP 403 Forbidden
    evil_origin_resp = client.get("/api/status", headers={"Origin": "https://evil.com"})
    assert evil_origin_resp.status_code == 403, (
        f"Expected 403 for evil origin, got {evil_origin_resp.status_code}"
    )

    evil_host_resp = client.get("/api/status", headers={"Host": "evil.com:5050"})
    assert evil_host_resp.status_code == 403, (
        f"Expected 403 for evil host, got {evil_host_resp.status_code}"
    )

    # Valid localhost endpoints
    status_resp = client.get("/api/status", headers={"Origin": "http://127.0.0.1:5050"})
    assert status_resp.status_code == 200
    assert status_resp.json()["version"] == "2.0.0"

    kpis_resp = client.get("/api/kpis")
    assert kpis_resp.status_code == 200
    assert kpis_resp.json()["approved_active"] == 1

    jobs_resp = client.get(
        "/api/jobs?tab=ALL_ACTIVE&search=Python&region=PT_NORTH&ai_status=ALL&sort_by=date_desc"
    )
    assert jobs_resp.status_code == 200
    assert jobs_resp.json()["total"] == 1

    upd_resp = client.post(
        "/api/job/api_job_1/update",
        json={"pipeline_stage": "SENT", "notes": "Applied via portal."},
    )
    assert upd_resp.status_code == 200
    assert upd_resp.json()["pipeline_stage"] == "SENT"

    # SSRF validation guard
    for bad_url in (
        "http://127.0.0.1:5050/api/status",
        "http://localhost:8000/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/admin",
        "file:///etc/passwd",
    ):
        try:
            validate_public_http_url(bad_url)
            raise AssertionError(f"SSRF guard failed to block '{bad_url}'")
        except ValueError:
            pass

    # PDF directory confinement check (outside APPLICATIONS_DIR -> HTTP 403)
    outside_pdf = tmp_dir / "outside_secret.pdf"
    outside_pdf.write_bytes(b"%PDF-1.4\n")
    db.update_job("api_job_1", {"cv_path": str(outside_pdf)})
    pdf_resp = client.get("/api/job/api_job_1/download/cv")
    assert pdf_resp.status_code == 403, (
        f"Expected 403 for outside PDF path, got {pdf_resp.status_code}"
    )

    # Unarchiving a REJECTED job must transition it out of ARCHIVED
    rej_seed = JobRecord(
        id="api_job_rej",
        title="Rejected Role",
        company="TestCo",
        location="Porto",
        country="Portugal",
        url="https://example.com/api-job-rej",
        status=JobStatus.REJECTED,
        archived=True,
        pipeline_stage=PipelineStage.ARCHIVED,
        rejection_reason="Test rejection",
    )
    db.upsert_job(rej_seed)
    unarch_resp = client.post("/api/job/api_job_rej/archive", json={"archived": False})
    assert unarch_resp.status_code == 200
    unarch_data = unarch_resp.json()
    assert unarch_data["archived"] is False and unarch_data["status"] == "PENDING", (
        f"Expected unarchived PENDING job, got {unarch_data}"
    )

    # Web assets purity check
    for filename in ("index.html", "styles.css", "app.js"):
        asset = WEB_DIR / filename
        assert asset.is_file(), f"Missing web asset {asset}"
        content = asset.read_text(encoding="utf-8")
        assert "VAR_" not in content and "<<" not in content, (
            f"Template token leaked into {filename}"
        )

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "Autonomous ATS Platform" in index_resp.text

    print(
        "[PASS] Subsystem 4: FastAPI Endpoints, Localhost Origin Lockdown (403), & Web Assets Purity"
    )


def run_full_audit() -> bool:
    """Execute the 4-subsystem certification suite inside an isolated temp directory."""
    with tempfile.TemporaryDirectory(prefix="ats_v2_audit_") as tmp:
        tmp_path = Path(tmp)
        _verify_subsystem_1_sqlite_and_dedup(tmp_path)
        _verify_subsystem_2_domain_and_scoring()
        _verify_subsystem_3_latex_generation(tmp_path)
        _verify_subsystem_4_fastapi_and_web(tmp_path)
    print("ALL 4 SUBSYSTEMS CERTIFIED (100% PASS)")
    return True


if __name__ == "__main__":
    ok = run_full_audit()
    raise SystemExit(0 if ok else 1)
