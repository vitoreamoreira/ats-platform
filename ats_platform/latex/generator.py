from __future__ import annotations

import re
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pypdf import PdfReader

from ats_platform.core.config import (
    APPLICATIONS_DIR,
    TECTONIC_BIN_PATH,
    TEMPLATES_DIR,
    get_logger,
    load_candidate_profile,
)
from ats_platform.core.schemas import JobRecord, PipelineStage, RoleArchetype
from ats_platform.core.text_cleaner import normalize_text

logger = get_logger("ats_platform.latex")

_SLUG_CLEAN_RE = re.compile(r"[^A-Za-z0-9]+")

_LATEX_ESCAPE_MAP: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_LATEX_ESCAPE_RE = re.compile("|".join(re.escape(ch) for ch in _LATEX_ESCAPE_MAP))
_LINE_BREAK_RE = re.compile(r"\s*[\r\n\t]+\s*")
_DANGEROUS_TEX_CMD_RE = re.compile(
    r"\\(write18|input|includeonly|include|immediate|openout|closeout|openin|closein|"
    r"read|write|catcode|lccode|uccode|scantokens|csname|endcsname|def|edef|gdef|xdef|"
    r"let|futurelet|makeatletter|everypar|everydisplay|everycr|special|directlua|"
    r"pdffiledump)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class ApplicationArtifacts:
    cv_tex_path: Path
    cv_pdf_path: Path
    cv_pages: int
    cover_letter_tex_path: Path
    cover_letter_pdf_path: Path
    cover_letter_pages: int
    output_dir: Path


def _strip_unsafe_control_chars(text: str) -> str:
    """Remove null, ASCII control, bidi formatting, surrogate, and unassigned Unicode chars."""
    out: list[str] = []
    for ch in text:
        if ch == "\u00a0":
            out.append(" ")
            continue
        if ch in ("\n", "\r", "\t"):
            out.append(ch)
            continue
        code = ord(ch)
        if code < 32 or code == 127:
            continue
        if unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Co", "Cn"}:
            continue
        out.append(ch)
    return "".join(out)


def _sanitize_latex_url(raw_url: str) -> str:
    """Validate and sanitize a URL placed inside a LaTeX \\href{...} argument."""
    cleaned = _strip_unsafe_control_chars(str(raw_url or "")).strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return ""
    return (
        cleaned.replace("%", "%25")
        .replace("\\", "%5C")
        .replace("{", "%7B")
        .replace("}", "%7D")
        .replace("#", "%23")
    )


def _replace_tokens_single_pass(template: str, replacements: dict[str, str]) -> str:
    """Substitute template tokens in a single regex pass to avoid cross-token re-expansion."""
    if not replacements:
        return template
    pattern = re.compile(
        "|".join(sorted((re.escape(k) for k in replacements), key=len, reverse=True))
    )
    return pattern.sub(lambda match: replacements[match.group(0)], template)


def escape_latex(text: str, preserve_commands: bool = False) -> str:
    """Escape LaTeX special characters and neutralize dangerous primitives safely."""
    if not text:
        return ""
    s = _strip_unsafe_control_chars(str(text))
    if preserve_commands:
        # Neutralize dangerous TeX primitives even inside trusted profile markup.
        s = _DANGEROUS_TEX_CMD_RE.sub(lambda match: f"\\textbackslash{{}}{match.group(1)}", s)
        # Escape only unescaped &, %, #, $
        s = re.sub(r"(?<!\\)&", r"\\&", s)
        s = re.sub(r"(?<!\\)%", r"\\%", s)
        s = re.sub(r"(?<!\\)#", r"\\#", s)
        s = re.sub(r"(?<!\\)\$", r"\\$", s)
        return s

    s = _LINE_BREAK_RE.sub(" ", s)
    return _LATEX_ESCAPE_RE.sub(lambda match: _LATEX_ESCAPE_MAP[match.group(0)], s)


def _find_tectonic_binary() -> Path:
    if TECTONIC_BIN_PATH.is_file():
        return TECTONIC_BIN_PATH
    which = shutil.which("tectonic")
    if which:
        return Path(which)
    raise FileNotFoundError(
        f"Tectonic compiler not found at '{TECTONIC_BIN_PATH}' or in system PATH."
    )


def _slugify(text: str, max_len: int = 32) -> str:
    cleaned = _SLUG_CLEAN_RE.sub("_", text).strip("_")
    return cleaned[:max_len] or "Role"


def _select_group_key(job: JobRecord) -> str:
    if job.role_archetype == RoleArchetype.AI_DATA_VISION:
        return "GROUP_1"
    if job.role_archetype == RoleArchetype.PYTHON_BACKEND_SYSTEMS:
        blob = normalize_text(f"{job.title} {job.primary_stack} {job.description[:1000]}")
        if any(k in blob for k in ("network", "distributed", "kubernetes", "infrastructure")):
            return "GROUP_4"
        return "GROUP_2"
    if job.role_archetype == RoleArchetype.DOTNET_BACKEND:
        return "GROUP_3"
    return "GROUP_3"


def _order_skills_by_relevance(
    skills: list[str],
    job: JobRecord,
    equivalences: dict[str, list[str]],
) -> list[str]:
    """Order pre-verified whitelist skills by relevance to the target job without inventing any."""
    job_blob = normalize_text(
        f"{job.title} {job.primary_stack} {' '.join(job.matched_skills)} {job.description[:3000]}"
    )
    matched_norm = {normalize_text(m) for m in job.matched_skills}

    def _score_skill(idx_skill: tuple[int, str]) -> tuple[int, int]:
        idx, skill = idx_skill
        s_norm = normalize_text(skill)
        aliases = [normalize_text(a) for a in equivalences.get(s_norm, [])] + [s_norm]
        if s_norm in matched_norm or any(a in matched_norm for a in aliases):
            return (0, idx)
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", job_blob) for a in aliases if a
        ):
            return (1, idx)
        return (2, idx)

    ranked = sorted(enumerate(skills), key=_score_skill)
    return [s for _, s in ranked]


def _build_research_block(profile: dict[str, Any]) -> str:
    projects = profile.get("research_projects", [])
    if not isinstance(projects, list) or not projects:
        return ""
    blocks: list[str] = []
    for proj in projects:
        if not isinstance(proj, dict):
            continue
        title = escape_latex(str(proj.get("title", "")), preserve_commands=True)
        role = escape_latex(str(proj.get("role", "")), preserve_commands=True)
        subtitle = escape_latex(str(proj.get("subtitle_latex", "")).strip(), preserve_commands=True)
        dates = escape_latex(str(proj.get("dates", "")), preserve_commands=True)
        bullets = proj.get("bullets", [])

        lines = [
            "    \\resumeSubheading",
            f"      {{{title}}}{{{role}}}",
            f"      {{{subtitle}}}{{{dates}}}",
            "      \\resumeItemListStart",
        ]
        for b in bullets:
            lines.append(f"        \\resumeItem{{{escape_latex(str(b), preserve_commands=True)}}}")
        lines.append("      \\resumeItemListEnd")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def _build_experience_block(profile: dict[str, Any]) -> str:
    exps = profile.get("professional_experience", [])
    if not isinstance(exps, list) or not exps:
        return ""
    blocks: list[str] = []
    for exp in exps:
        if not isinstance(exp, dict):
            continue
        company = escape_latex(str(exp.get("company", "")), preserve_commands=True)
        location = escape_latex(str(exp.get("location", "")), preserve_commands=True)
        role = escape_latex(str(exp.get("role", "")), preserve_commands=True)
        dates = escape_latex(str(exp.get("dates", "")), preserve_commands=True)
        bullets = exp.get("bullets", [])

        lines = [
            "    \\resumeSubheading",
            f"      {{{company}}}{{{location}}}",
            f"      {{{role}}}{{{dates}}}",
            "      \\resumeItemListStart",
        ]
        for b in bullets:
            lines.append(f"        \\resumeItem{{{escape_latex(str(b), preserve_commands=True)}}}")
        lines.append("      \\resumeItemListEnd")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def _render_cv_tex(
    job: JobRecord,
    profile: dict[str, Any],
    compact_level: int = 0,
) -> str:
    template = (TEMPLATES_DIR / "cv_template.tex").read_text(encoding="utf-8")
    ident = profile.get("identification", {})
    edu = profile.get("education", {})
    tech = profile.get("technical_skills", {})
    equivalences = profile.get("skill_equivalences", {})

    group_key = _select_group_key(job)
    opening_title = escape_latex(
        str(ident.get("professional_title", "Computer Engineering Finalist"))
    )
    summary_templates = profile.get("summary_templates", {})
    raw_summary = str(
        summary_templates.get(group_key)
        or profile.get("professional_summary", {}).get("standard_opening", "")
    )
    summary = escape_latex(
        raw_summary.replace("{opening_title}", opening_title),
        preserve_commands=True,
    )

    coursework_groups = edu.get("coursework_groups", {})
    coursework = escape_latex(
        str(coursework_groups.get(group_key) or ", ".join(edu.get("relevant_courses", []))),
        preserve_commands=True,
    )

    langs_list = _order_skills_by_relevance(
        [str(x) for x in tech.get("whitelist_languages", [])],
        job,
        equivalences,
    )
    systems_list = _order_skills_by_relevance(
        [str(x) for x in tech.get("whitelist_systems", [])],
        job,
        equivalences,
    )

    if compact_level == 0:
        spacing = {
            "VAR_FONT_SIZE": "11pt",
            "VAR_GEOMETRY_MARGINS": "left=1.25cm, right=1.25cm, top=0.95cm, bottom=0.95cm",
            "VAR_RULE_VSPACE": "2pt",
            "VAR_SEC_TOP_SPACE": "3pt",
            "VAR_SEC_BOT_SPACE": "1pt",
            "VAR_SUBHEADING_VSPACE": "1pt",
            "VAR_LIST_ITEMSEP": "1pt",
            "VAR_INNER_ITEMSEP": "0.5pt",
            "VAR_ITEMLIST_END_VSPACE": "1pt",
        }
    elif compact_level == 1:
        spacing = {
            "VAR_FONT_SIZE": "10pt",
            "VAR_GEOMETRY_MARGINS": "left=1.1cm, right=1.1cm, top=0.8cm, bottom=0.8cm",
            "VAR_RULE_VSPACE": "1pt",
            "VAR_SEC_TOP_SPACE": "2pt",
            "VAR_SEC_BOT_SPACE": "1pt",
            "VAR_SUBHEADING_VSPACE": "0pt",
            "VAR_LIST_ITEMSEP": "0.5pt",
            "VAR_INNER_ITEMSEP": "0pt",
            "VAR_ITEMLIST_END_VSPACE": "0.5pt",
        }
    else:
        spacing = {
            "VAR_FONT_SIZE": "10pt",
            "VAR_GEOMETRY_MARGINS": "left=0.95cm, right=0.95cm, top=0.65cm, bottom=0.65cm",
            "VAR_RULE_VSPACE": "0.5pt",
            "VAR_SEC_TOP_SPACE": "1.5pt",
            "VAR_SEC_BOT_SPACE": "0.5pt",
            "VAR_SUBHEADING_VSPACE": "0pt",
            "VAR_LIST_ITEMSEP": "0pt",
            "VAR_INNER_ITEMSEP": "0pt",
            "VAR_ITEMLIST_END_VSPACE": "0pt",
        }

    replacements: dict[str, str] = {
        **spacing,
        "VAR_CANDIDATE_NAME": escape_latex(str(ident.get("full_name", ""))),
        "VAR_CANDIDATE_PHONE": escape_latex(str(ident.get("phone", ""))),
        "VAR_CANDIDATE_EMAIL": escape_latex(str(ident.get("email", ""))),
        "VAR_CANDIDATE_LOCATION": escape_latex(str(ident.get("location", ""))),
        "VAR_CANDIDATE_LINKEDIN_URL": _sanitize_latex_url(str(ident.get("linkedin_url", ""))),
        "VAR_CANDIDATE_LINKEDIN_LABEL": escape_latex(str(ident.get("linkedin_label", ""))),
        "VAR_CANDIDATE_GITHUB_URL": _sanitize_latex_url(str(ident.get("github_url", ""))),
        "VAR_CANDIDATE_GITHUB_LABEL": escape_latex(str(ident.get("github_label", ""))),
        "VAR_CANDIDATE_MOBILITY": escape_latex(
            str(ident.get("mobility", "Immediate availability for European relocation."))
        ),
        "VAR_PROFESSIONAL_SUMMARY": summary,
        "VAR_RESEARCH_PROJECTS_BLOCK": _build_research_block(profile),
        "VAR_EDUCATION_INSTITUTION": escape_latex(str(edu.get("institution", ""))),
        "VAR_EDUCATION_LOCATION": escape_latex(str(edu.get("location", ""))),
        "VAR_EDUCATION_DEGREE": escape_latex(str(edu.get("cv_degree") or edu.get("degree", ""))),
        "VAR_EDUCATION_DATES": escape_latex(str(edu.get("dates") or edu.get("period", ""))),
        "VAR_EDUCATION_HONORS": escape_latex(str(edu.get("honors", "")), preserve_commands=True),
        "VAR_RELEVANT_COURSEWORK": coursework,
        "VAR_EXPERIENCE_BLOCK": _build_experience_block(profile),
        "VAR_SKILLS_LANGUAGES": escape_latex(", ".join(langs_list) + "."),
        "VAR_SKILLS_SYSTEMS": escape_latex(", ".join(systems_list) + "."),
        "VAR_SKILLS_AI_ML": escape_latex(str(tech.get("ai_data_engineering", ""))),
        "VAR_SKILLS_PRACTICES": escape_latex(str(tech.get("engineering_practices", ""))),
        "VAR_LANGUAGES_LINE": escape_latex(str(profile.get("languages_line", ""))),
    }

    return _replace_tokens_single_pass(template, replacements)


def _select_intl_paragraph_key(country: str, location: str) -> str:
    blob = normalize_text(f"{country} {location}")
    if any(
        k in blob
        for k in (
            "france",
            "paris",
            "lyon",
            "belgium",
            "brussels",
            "luxembourg",
            "geneva",
            "lausanne",
        )
    ):
        return "FRENCH"
    if any(
        k in blob
        for k in (
            "switzerland",
            "zurich",
            "basel",
            "zug",
            "germany",
            "munich",
            "berlin",
            "austria",
            "vienna",
        )
    ):
        return "DACH"
    return "INTERNATIONAL"


def _select_category_summary_key(job: JobRecord) -> str:
    if job.role_archetype == RoleArchetype.DOTNET_BACKEND:
        return "DOTNET_BACKEND"
    if job.role_archetype == RoleArchetype.AI_DATA_VISION:
        return "DATA_AI"
    if "sql" in normalize_text(job.title):
        return "DATABASE"
    if any(k in normalize_text(job.title) for k in ("c++", "embedded", "firmware", "systems")):
        return "LOW_LEVEL_SYSTEMS"
    return "GENERAL"


def _render_cover_letter_tex(
    job: JobRecord,
    profile: dict[str, Any],
    compact_level: int = 0,
) -> str:
    template = (TEMPLATES_DIR / "cover_letter_template.tex").read_text(encoding="utf-8")
    ident = profile.get("identification", {})
    cl_tpl = profile.get("cover_letter_templates", {})
    prof_sum = profile.get("professional_summary", {})

    hook = job.cover_letter_company_hook.strip()
    if not hook:
        hook = (
            f"I am writing to express my strong interest in the {job.title} role at {job.company}. "
            f"With a strong foundation in software architecture, backend development, and empirical research, "
            f"I am eager to contribute to {job.company}'s engineering teams."
        )

    cat_key = _select_category_summary_key(job)
    foundation = str(
        cl_tpl.get("category_summaries", {}).get(cat_key) or prof_sum.get("standard_opening", "")
    )

    bridge = job.cover_letter_technical_bridge.strip()
    if not bridge:
        matched_str = (
            ", ".join(job.matched_skills[:6]) or job.primary_stack or "C#, .NET, Python, and SQL"
        )
        bridge = (
            f"My technical background aligns closely with your stack, particularly in {matched_str}. "
            f"Through applied research benchmarking and backend project engineering, I have built "
            f"maintainable services, relational data pipelines, and reproducible validation workflows."
        )

    intl_key = _select_intl_paragraph_key(job.country, job.location)
    intl_para = str(cl_tpl.get("intl_paragraphs", {}).get(intl_key, ""))

    closing_tpl = str(
        prof_sum.get(
            "standard_closing",
            "With immediate availability, I welcome the opportunity to discuss how my engineering skills can support {company}.",
        )
    )
    closing = closing_tpl.replace("{company}", job.company)

    if compact_level == 0:
        spacing = {
            "VAR_FONT_SIZE": "11pt",
            "VAR_GEOMETRY_MARGINS": "left=1.25cm, right=1.25cm, top=1.1cm, bottom=1.1cm",
            "VAR_CL_SPACE_LG": "10pt",
            "VAR_CL_SPACE_MD": "7pt",
            "VAR_CL_PAR_GAP": "5pt",
        }
    else:
        spacing = {
            "VAR_FONT_SIZE": "10pt",
            "VAR_GEOMETRY_MARGINS": "left=1.1cm, right=1.1cm, top=0.85cm, bottom=0.85cm",
            "VAR_CL_SPACE_LG": "7pt",
            "VAR_CL_SPACE_MD": "5pt",
            "VAR_CL_PAR_GAP": "3pt",
        }

    replacements: dict[str, str] = {
        **spacing,
        "VAR_CANDIDATE_NAME": escape_latex(str(ident.get("full_name", ""))),
        "VAR_CANDIDATE_PHONE": escape_latex(str(ident.get("phone", ""))),
        "VAR_CANDIDATE_EMAIL": escape_latex(str(ident.get("email", ""))),
        "VAR_CANDIDATE_LOCATION": escape_latex(str(ident.get("location", ""))),
        "VAR_CANDIDATE_LINKEDIN_URL": _sanitize_latex_url(str(ident.get("linkedin_url", ""))),
        "VAR_CANDIDATE_LINKEDIN_LABEL": escape_latex(str(ident.get("linkedin_label", ""))),
        "VAR_CANDIDATE_GITHUB_URL": _sanitize_latex_url(str(ident.get("github_url", ""))),
        "VAR_CANDIDATE_GITHUB_LABEL": escape_latex(str(ident.get("github_label", ""))),
        "VAR_HIRING_TEAM": escape_latex(f"{job.company} Engineering Hiring Team"),
        "VAR_COMPANY_NAME": escape_latex(job.company),
        "VAR_JOB_TITLE": escape_latex(job.title),
        "VAR_SALUTATION_TARGET": escape_latex(f"{job.company} Hiring Team"),
        "VAR_PARAGRAPH_HOOK_AND_MISSION": escape_latex(hook),
        "VAR_PARAGRAPH_TECHNICAL_FOUNDATION": escape_latex(foundation),
        "VAR_PARAGRAPH_TECHNICAL_BRIDGE": escape_latex(bridge),
        "VAR_PARAGRAPH_INTERNATIONAL_RESILIENCE": escape_latex(intl_para),
        "VAR_PARAGRAPH_AVAILABILITY_CLOSE": escape_latex(closing),
    }

    return _replace_tokens_single_pass(template, replacements)


def _compile_tex_to_pdf(tex_path: Path, tectonic_bin: Path) -> tuple[Path, int]:
    """Compile a .tex file via Tectonic and return `(pdf_path, page_count)`."""
    cmd = [str(tectonic_bin), str(tex_path)]
    proc = subprocess.run(
        cmd,
        cwd=str(tex_path.parent),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    pdf_path = tex_path.with_suffix(".pdf")
    if proc.returncode != 0 or not pdf_path.is_file():
        raise RuntimeError(
            f"Tectonic compilation failed for '{tex_path.name}' (exit {proc.returncode}): "
            f"{proc.stderr or proc.stdout}"
        )
    reader = PdfReader(str(pdf_path))
    return pdf_path, len(reader.pages)


def _compile_with_one_page_guarantee(
    tex_path: Path,
    render_fn: Any,
    max_compact_level: int,
    tectonic_bin: Path,
) -> tuple[Path, int]:
    last_pdf = tex_path.with_suffix(".pdf")
    last_pages = 0
    for level in range(max_compact_level + 1):
        tex_content = render_fn(level)
        tex_path.write_text(tex_content, encoding="utf-8")
        last_pdf, last_pages = _compile_tex_to_pdf(tex_path, tectonic_bin)
        if last_pages == 1:
            return last_pdf, last_pages
        logger.info(
            "Document '%s' compiled to %d pages at compact_level=%d; tightening spacing...",
            tex_path.name,
            last_pages,
            level,
        )
    if last_pages != 1:
        raise RuntimeError(
            f"1-Page PDF Guarantee violated for '{tex_path.name}': got {last_pages} pages."
        )
    return last_pdf, last_pages


def generate_application_documents(
    job: JobRecord,
    demo_mode: bool = False,
    output_dir: Path | None = None,
) -> ApplicationArtifacts:
    """
    Generate zero-hallucination 1-page CV and slot-filled 1-page Cover Letter PDFs.
    Updates `job` paths and advances pipeline_stage to READY_TO_APPLY if applicable.
    """
    profile = load_candidate_profile(demo_mode=demo_mode)
    tectonic_bin = _find_tectonic_binary()
    ident = profile.get("identification", {})
    candidate_slug = _slugify(
        str(ident.get("slug") or ident.get("full_name") or "Candidate"), max_len=28
    )

    if output_dir is None:
        safe_job_id = _slugify(job.id, 32)
        folder_name = f"{_slugify(job.company, 24)}_{_slugify(job.title, 28)}_{safe_job_id}"
        allowed_root = APPLICATIONS_DIR.resolve()
        target_dir = (allowed_root / folder_name).resolve()
        if target_dir == allowed_root or not target_dir.is_relative_to(allowed_root):
            raise ValueError("Resolved application output directory escapes APPLICATIONS_DIR.")
    else:
        target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    cv_tex = target_dir / f"CV_{candidate_slug}.tex"
    cl_tex = target_dir / f"Cover_Letter_{candidate_slug}.tex"

    cv_pdf, cv_pages = _compile_with_one_page_guarantee(
        cv_tex,
        lambda lvl: _render_cv_tex(job, profile, compact_level=lvl),
        max_compact_level=2,
        tectonic_bin=tectonic_bin,
    )
    cl_pdf, cl_pages = _compile_with_one_page_guarantee(
        cl_tex,
        lambda lvl: _render_cover_letter_tex(job, profile, compact_level=lvl),
        max_compact_level=1,
        tectonic_bin=tectonic_bin,
    )

    job.cv_path = str(cv_pdf)
    job.cover_letter_path = str(cl_pdf)
    job.application_dir = str(target_dir)
    if job.pipeline_stage in (PipelineStage.TODO, PipelineStage.QUARANTINE):
        job.pipeline_stage = PipelineStage.READY_TO_APPLY
    job.resolve_lifecycle_state()

    return ApplicationArtifacts(
        cv_tex_path=cv_tex,
        cv_pdf_path=cv_pdf,
        cv_pages=cv_pages,
        cover_letter_tex_path=cl_tex,
        cover_letter_pdf_path=cl_pdf,
        cover_letter_pages=cl_pages,
        output_dir=target_dir,
    )
