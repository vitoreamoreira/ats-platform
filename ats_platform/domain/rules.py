from __future__ import annotations

import functools
import re
from dataclasses import dataclass

from ats_platform.core.schemas import JobRecord, RoleArchetype, WorkModality
from ats_platform.core.text_cleaner import normalize_text

# ---------------------------------------------------------------------------
# Precompiled Regex Patterns (Module Import Time)
# ---------------------------------------------------------------------------

_ENTRY_LEVEL_TITLE_RE = re.compile(
    r"\b(?:junior|jr\.?|entry[- ]?level|graduate|grad|trainee|estagio|estagiario|"
    r"intern|internship|associate|apprentice|early career|new grad)\b",
    re.IGNORECASE,
)

_SENIOR_TITLE_RE = re.compile(
    r"\b(?:senior|sr\.?|lead|tech lead|team lead|principal|staff|architect|"
    r"head of|director|vp|vice president|cto|engineering manager|manager|chief|"
    r"expert|specialist iii|level iii|level 3|mid[- ]?senior)\b",
    re.IGNORECASE,
)

_YEARS_PATTERN_RE = re.compile(
    r"(?:(?:minimum\s+(?:of\s+)?|at\s+least\s+|min\.?\s*|require[sd]?\s+|with\s+)"
    r"(\d{1,2})\s*(?:\+|plus|or\s+more)?\s*(?:-\s*\d{1,2}\s*)?(?:years?|yrs?|anos)"
    r"(?:\s+of\s+(?:relevant\s+|professional\s+|industry\s+|software\s+|work\s+)?experience|\s+experience)?\b"
    r"|(\d{1,2})\s*(?:\+|plus|or\s+more)?\s*(?:-\s*\d{1,2}\s*)?(?:years?|yrs?|anos)"
    r"\s+(?:of\s+)?(?:relevant\s+|professional\s+|industry\s+|software\s+|work\s+|hands[- ]on\s+)?experience\b)",
    re.IGNORECASE,
)

_PROPRIETARY_LOCKIN_RE = re.compile(
    r"\b(?:sap\s+abap|sap\s+hana|sap\s+fiori|sap\s+basis|salesforce\s+apex|"
    r"salesforce\s+developer|outsystems|servicenow|mendix|workday\s+studio|cobol|"
    r"pega\s+developer|appian|power\s+platform\s+developer|dynamics\s+365\s+fo)\b",
    re.IGNORECASE,
)

_NON_IT_TITLE_RE = re.compile(
    r"\b(?:accountant|contabilista|sales\s+representative|account\s+executive|"
    r"business\s+development\s+representative|bdr|sdr|recruiter|talent\s+acquisition|"
    r"human\s+resources|hr\s+manager|nurse|enfermeiro|pharmacist|driver|motorista|"
    r"warehouse|armazem|cashier|cook|chef|cleaner|receptionist|marketing\s+manager|"
    r"social\s+media|graphic\s+designer|ui/ux\s+designer|product\s+designer|"
    r"civil\s+engineer|mechanical\s+engineer|electrical\s+engineer|chemical\s+engineer|"
    r"customer\s+support\s+agent|call\s+center|legal\s+counsel|lawyer|advogado)\b",
    re.IGNORECASE,
)

_IT_TITLE_WHITELIST_RE = re.compile(
    r"\b(?:software|developer|engineer|programmer|programador|backend|back-end|"
    r"full[- ]?stack|fullstack|frontend|front-end|python|c#|dotnet|\.net|c\+\+|"
    r"data|machine\s+learning|ml|ai|artificial\s+intelligence|computer\s+vision|"
    r"devops|sre|cloud|platform|systems|embedded|firmware|qa|test\s+automation|"
    r"security|cybersecurity|database|sql|analyst|it\s+graduate|tech\s+trainee)\b",
    re.IGNORECASE,
)

_REQ_SECTION_HEADER_RE = re.compile(
    r"(?:requirements|qualifications|what you bring|who you are|your profile|"
    r"skills|must have|required|requisito|perfil|competencias|o que procuramos|"
    r"language|idioma)",
    re.IGNORECASE,
)

_LANG_KNOCKOUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "German",
        re.compile(
            r"\b(?:fluent|fluente|native|nativ[oa]|proficient|business[- ]fluent|mandatory|obrigatori[oa]|required|exigid[oa]|"
            r"must\s+speak|c1|c2|b2|mother\s+tongue)\b[^.\n]{0,40}\b(?:german|deutsch|alemao)\b"
            r"|\b(?:german|deutsch|alemao)\b[^.\n]{0,40}\b(?:fluent|fluente|native|nativ[oa]|proficient|"
            r"mandatory|obrigatori[oa]|required|exigid[oa]|must|c1|c2|b2|level|speaking|written)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "French",
        re.compile(
            r"\b(?:fluent|fluente|native|nativ[oa]|proficient|business[- ]fluent|mandatory|obrigatori[oa]|required|exigid[oa]|"
            r"must\s+speak|c1|c2|mother\s+tongue)\b[^.\n]{0,40}\b(?:french|francais|frances)\b"
            r"|\b(?:french|francais|frances)\b[^.\n]{0,40}\b(?:fluent|fluente|native|nativ[oa]|proficient|"
            r"mandatory|obrigatori[oa]|required|exigid[oa]|must|c1|c2|level|speaking|written)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Dutch",
        re.compile(
            r"\b(?:fluent|fluente|native|nativ[oa]|proficient|mandatory|obrigatori[oa]|required|exigid[oa]|c1|c2|b2)\b[^.\n]{0,40}\b(?:dutch|nederlands|flemish|holandes)\b"
            r"|\b(?:dutch|nederlands|flemish|holandes)\b[^.\n]{0,40}\b(?:fluent|fluente|native|nativ[oa]|proficient|mandatory|obrigatori[oa]|required|exigid[oa]|c1|c2|b2)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Italian",
        re.compile(
            r"\b(?:fluent|fluente|native|nativ[oa]|proficient|mandatory|obrigatori[oa]|required|exigid[oa]|c1|c2|b2)\b[^.\n]{0,40}\b(?:italian|italiano)\b"
            r"|\b(?:italian|italiano)\b[^.\n]{0,40}\b(?:fluent|fluente|native|nativ[oa]|proficient|mandatory|obrigatori[oa]|required|exigid[oa]|c1|c2|b2)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Polish",
        re.compile(
            r"\b(?:fluent|fluente|native|nativ[oa]|proficient|mandatory|obrigatori[oa]|required|exigid[oa]|c1|c2|b2)\b[^.\n]{0,40}\b(?:polish|polski|polaco)\b"
            r"|\b(?:polish|polski|polaco)\b[^.\n]{0,40}\b(?:fluent|fluente|native|nativ[oa]|proficient|mandatory|obrigatori[oa]|required|exigid[oa]|c1|c2|b2)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Nordic",
        re.compile(
            r"\b(?:fluent|fluente|native|nativ[oa]|proficient|mandatory|obrigatori[oa]|required|exigid[oa]|c1|c2|b2)\b[^.\n]{0,40}\b(?:swedish|norwegian|danish|finnish|svenska|norsk|dansk|suomi)\b"
            r"|\b(?:swedish|norwegian|danish|finnish|svenska|norsk|dansk|suomi)\b[^.\n]{0,40}\b(?:fluent|fluente|native|nativ[oa]|proficient|mandatory|obrigatori[oa]|required|exigid[oa]|c1|c2|b2)\b",
            re.IGNORECASE,
        ),
    ),
)

_LANG_NICE_TO_HAVE_RE = re.compile(
    r"\b(?:nice to have|bonus|plus|preferred|advantage|desirable|optional)\b",
    re.IGNORECASE,
)

_NORTH_PT_KEYWORDS: tuple[str, ...] = (
    "porto",
    "braga",
    "aveiro",
    "vila real",
    "viana do castelo",
    "marco de canaveses",
    "penafiel",
    "paredes",
    "amarante",
    "guimaraes",
    "famalicao",
    "maia",
    "matosinhos",
    "gaia",
    "vila nova de gaia",
    "gondomar",
    "valongo",
    "trofa",
    "santo tirso",
    "felgueiras",
    "lousada",
    "pacos de ferreira",
    "cinfaes",
    "baiao",
    "espinho",
    "santa maria da feira",
    "oliveira de azemeis",
    "barcelos",
)

_DISTANT_PT_KEYWORDS: tuple[str, ...] = (
    "lisbon",
    "lisboa",
    "oeiras",
    "cascais",
    "amadora",
    "almada",
    "setubal",
    "coimbra",
    "faro",
    "algarve",
    "evora",
    "leiria",
    "santarem",
    "castelo branco",
    "beja",
    "portalegre",
    "madeira",
    "funchal",
    "azores",
    "acores",
    "ponta delgada",
    "taguspark",
    "lagoas park",
    "carnaxide",
    "alfragide",
)

_EUROPE_KEYWORDS: tuple[str, ...] = (
    "europe",
    "eu",
    "eea",
    "emea",
    "switzerland",
    "suica",
    "zurich",
    "geneva",
    "basel",
    "bern",
    "lausanne",
    "zug",
    "germany",
    "deutschland",
    "munich",
    "munchen",
    "berlin",
    "frankfurt",
    "hamburg",
    "stuttgart",
    "cologne",
    "dusseldorf",
    "netherlands",
    "holland",
    "amsterdam",
    "rotterdam",
    "eindhoven",
    "utrecht",
    "the hague",
    "ireland",
    "dublin",
    "cork",
    "galway",
    "belgium",
    "brussels",
    "antwerp",
    "ghent",
    "leuven",
    "france",
    "paris",
    "lyon",
    "toulouse",
    "nice",
    "sophia antipolis",
    "luxembourg",
    "spain",
    "espana",
    "madrid",
    "barcelona",
    "malaga",
    "valencia",
    "seville",
    "bilbao",
    "united kingdom",
    "uk",
    "england",
    "london",
    "manchester",
    "edinburgh",
    "cambridge",
    "oxford",
    "bristol",
    "austria",
    "vienna",
    "graz",
    "denmark",
    "copenhagen",
    "aarhus",
    "sweden",
    "stockholm",
    "gothenburg",
    "malmo",
    "norway",
    "oslo",
    "bergen",
    "finland",
    "helsinki",
    "tampere",
    "poland",
    "warsaw",
    "krakow",
    "wroclaw",
    "gdansk",
    "czech",
    "prague",
    "brno",
    "italy",
    "milan",
    "rome",
    "turin",
    "bologna",
    "estonia",
    "tallinn",
    "latvia",
    "riga",
    "lithuania",
    "vilnius",
    "romania",
    "bucharest",
    "cluj",
    "greece",
    "athens",
    "hungary",
    "budapest",
    "slovakia",
    "bratislava",
    "slovenia",
    "ljubljana",
    "croatia",
    "zagreb",
    "malta",
    "cyprus",
)

_REMOTE_SIGNAL_RE = re.compile(
    r"\b(?:100%\s*remote|fully\s+remote|remote\s+first|work\s+from\s+anywhere|"
    r"remote\s+worldwide|global\s+remote|teletrabalho\s+100%|full\s+remote)\b",
    re.IGNORECASE,
)

_HYBRID_SIGNAL_RE = re.compile(
    r"\b(?:hybrid|hibrido|days?\s+(?:in|per\s+week\s+in)\s+(?:the\s+)?office|on[- ]?site\s+and\s+remote)\b",
    re.IGNORECASE,
)

_ONSITE_SIGNAL_RE = re.compile(
    r"\b(?:on[- ]?site\s+only|100%\s+on[- ]?site|presencial|in[- ]?office\s+role|"
    r"must\s+work\s+from\s+our\s+office)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class GateCheckResult:
    passed: bool
    reason: str = ""


@dataclass(slots=True)
class DomainGateEvaluation:
    passed: bool
    rejection_reason: str
    detected_min_years: float
    is_entry_level_or_trainee: bool
    inferred_modality: WorkModality
    role_archetype: RoleArchetype
    salary_benchmark: str


def infer_work_modality(
    title: str,
    location: str,
    description: str,
    current_modality: WorkModality = WorkModality.UNKNOWN,
) -> WorkModality:
    """Infer work modality consistently from title, location, and description."""
    header = f"{title} {location}".lower()
    if "hybrid" in header or "híbrido" in header or "hibrido" in header:
        return WorkModality.HYBRID
    if "on-site" in header or "onsite" in header or "presencial" in header:
        return WorkModality.ONSITE
    if "remote" in header or "remoto" in header or "teletrabalho" in header:
        if _HYBRID_SIGNAL_RE.search(description):
            return WorkModality.HYBRID
        return WorkModality.REMOTE

    if current_modality != WorkModality.UNKNOWN:
        return current_modality

    if _REMOTE_SIGNAL_RE.search(description):
        return WorkModality.REMOTE
    if _HYBRID_SIGNAL_RE.search(description):
        return WorkModality.HYBRID
    if _ONSITE_SIGNAL_RE.search(description):
        return WorkModality.ONSITE
    return WorkModality.UNKNOWN


def check_geographic_block(
    country: str,
    location: str,
    work_modality: WorkModality,
    description: str = "",
) -> GateCheckResult:
    """
    3-Tier Geography Gate:
    - Tier 1 North Portugal commuting zone -> allows Onsite, Hybrid, Remote.
    - Tier 2 Distant Portugal (Lisbon, Coimbra, Faro, etc.) -> allows strictly 100% Remote.
    - Tier 3 EU/EEA/Switzerland/UK -> allows Remote, Hybrid, and Onsite (relocation ready).
    - Outside Europe -> rejects unless 100% Worldwide Remote.
    """
    loc_norm = normalize_text(location)
    country_norm = normalize_text(country)
    combined = f"{country_norm} {loc_norm}".strip()
    desc_norm = normalize_text(description[:2500])

    is_remote = work_modality == WorkModality.REMOTE or bool(
        _REMOTE_SIGNAL_RE.search(f"{location} {description[:1500]}")
    )

    in_north_pt = any(tok in combined for tok in _NORTH_PT_KEYWORDS)
    in_distant_pt = any(tok in combined for tok in _DISTANT_PT_KEYWORDS)
    in_portugal = "portugal" in combined or in_north_pt or in_distant_pt
    in_europe = any(tok in combined for tok in _EUROPE_KEYWORDS)

    if in_portugal:
        if in_distant_pt and not in_north_pt:
            if work_modality == WorkModality.REMOTE or (
                is_remote and work_modality not in (WorkModality.ONSITE, WorkModality.HYBRID)
            ):
                return GateCheckResult(True)
            return GateCheckResult(
                False,
                f"Geographic Gate (Tier 2 PT): Distant Portugal '{location}' requires 100% Remote (found {work_modality.value}).",
            )
        return GateCheckResult(True)

    if in_europe:
        return GateCheckResult(True)

    # Extra-European posting (USA, Canada, Asia, Rest of World, or generic 'Remote')
    is_global_remote = is_remote and (
        "worldwide" in combined
        or "anywhere" in combined
        or "global" in combined
        or "work from anywhere" in desc_norm
        or "remote worldwide" in desc_norm
        or "emea" in desc_norm
        or (
            "remote" in combined
            and "us only" not in desc_norm
            and "united states only" not in desc_norm
        )
    )
    if is_global_remote and work_modality == WorkModality.REMOTE:
        return GateCheckResult(True)

    return GateCheckResult(
        False,
        f"Geographic Gate (Extra-Europe): '{country} / {location}' is outside Europe and not verified 100% Global Remote.",
    )


@functools.lru_cache(maxsize=2048)
def _extract_language_requirement_sections(description: str) -> tuple[str, ...]:
    """Cached extraction of requirement/language lines from job description."""
    if not description:
        return ()
    lines = [line.strip() for line in description.splitlines() if line.strip()]
    relevant: list[str] = []
    in_req_block = False
    for line in lines:
        if _REQ_SECTION_HEADER_RE.search(line):
            in_req_block = True
            relevant.append(line)
            continue
        if in_req_block or any(
            kw in line.lower()
            for kw in (
                "german",
                "deutsch",
                "french",
                "francais",
                "dutch",
                "nederlands",
                "italian",
                "italiano",
                "polish",
                "swedish",
                "norwegian",
                "danish",
                "finnish",
                "language",
                "idioma",
                "fluent",
                "native",
                "c1",
                "c2",
                "b2",
            )
        ):
            relevant.append(line)
    return tuple(relevant[:80])


def check_language_knockout(
    title: str,
    description: str,
    extracted_languages: list[str] | None = None,
) -> GateCheckResult:
    """
    Mandatory Language Gate:
    Allow PT, EN, ES; reject mandatory DE, FR, NL, IT, PL, Nordic.
    """
    allowed_set = {
        "portuguese",
        "portugues",
        "pt",
        "english",
        "ingles",
        "en",
        "spanish",
        "espanhol",
        "es",
    }
    knockout_map = {
        "german": "German",
        "deutsch": "German",
        "french": "French",
        "francais": "French",
        "dutch": "Dutch",
        "nederlands": "Dutch",
        "italian": "Italian",
        "italiano": "Italian",
        "polish": "Polish",
        "swedish": "Nordic (Swedish)",
        "norwegian": "Nordic (Norwegian)",
        "danish": "Nordic (Danish)",
        "finnish": "Nordic (Finnish)",
    }

    if extracted_languages:
        for lang in extracted_languages:
            norm = normalize_text(lang)
            if any(a in norm for a in allowed_set):
                continue
            for key, label in knockout_map.items():
                if key in norm:
                    return GateCheckResult(
                        False,
                        f"Language Gate: Mandatory {label} language requirement detected.",
                    )

    sections = _extract_language_requirement_sections(description)
    combined_text = f"{title}\n" + "\n".join(sections)

    for line in combined_text.splitlines():
        norm_line = normalize_text(line)
        if _LANG_NICE_TO_HAVE_RE.search(norm_line):
            continue
        for label, pattern in _LANG_KNOCKOUT_PATTERNS:
            if pattern.search(norm_line):
                return GateCheckResult(
                    False,
                    f"Language Gate: Mandatory {label} requirement detected ('{line[:80].strip()}').",
                )

    return GateCheckResult(True)


def extract_min_years_from_text(title: str, description: str) -> float:
    """Extract maximum required years mentioned in requirement contexts."""
    if _ENTRY_LEVEL_TITLE_RE.search(title):
        return 0.0
    max_years = 0.0
    for match in _YEARS_PATTERN_RE.finditer(description):
        try:
            raw_num = match.group(1) or match.group(2)
            if not raw_num:
                continue
            yrs = float(raw_num)
            if 0.0 < yrs <= 15.0 and yrs > max_years:
                max_years = yrs
        except (ValueError, IndexError):
            continue
    return max_years


def check_seniority_knockout(
    title: str,
    description: str,
    detected_min_years: float | None = None,
    is_entry_level: bool = False,
    max_allowed_years: float = 3.0,
) -> GateCheckResult:
    """
    Seniority Gate:
    Explicitly approve Junior, Entry Level, Graduate, Intern, and Trainee programs;
    reject Senior/Lead/Principal/Staff/Director/VP/Architect titles or > 3 years experience.
    """
    if _SENIOR_TITLE_RE.search(title):
        return GateCheckResult(False, f"Seniority Gate: Title '{title}' exceeds entry-level scope.")

    title_is_entry = bool(_ENTRY_LEVEL_TITLE_RE.search(title))
    if title_is_entry or is_entry_level:
        return GateCheckResult(True)

    years = (
        detected_min_years
        if (detected_min_years is not None and detected_min_years > 0)
        else extract_min_years_from_text(title, description)
    )
    if years > max_allowed_years:
        return GateCheckResult(
            False,
            f"Seniority Gate: Requires {years:.0f}+ years experience (max threshold {max_allowed_years:.0f} yrs).",
        )
    return GateCheckResult(True)


def check_domain_block(title: str, description: str) -> GateCheckResult:
    """Reject non-IT roles and proprietary low-code/ERP lock-in stacks."""
    if _PROPRIETARY_LOCKIN_RE.search(title) or _PROPRIETARY_LOCKIN_RE.search(description[:1500]):
        match = _PROPRIETARY_LOCKIN_RE.search(title) or _PROPRIETARY_LOCKIN_RE.search(
            description[:1500]
        )
        matched_term = match.group(0) if match else "proprietary stack"
        return GateCheckResult(
            False,
            f"Domain Gate: Proprietary lock-in stack excluded ('{matched_term}').",
        )

    if _NON_IT_TITLE_RE.search(title) and not _IT_TITLE_WHITELIST_RE.search(title):
        return GateCheckResult(
            False,
            f"Domain Gate: Non-IT role title excluded ('{title}').",
        )

    return GateCheckResult(True)


def classify_role_archetype(
    title: str, primary_stack: str = "", description: str = ""
) -> RoleArchetype:
    """Deterministically map a job into one of the 4 canonical RoleArchetypes."""
    blob = normalize_text(f"{title} {primary_stack} {description[:1200]}")
    if any(k in blob for k in ("c#", ".net", "dotnet", "asp.net", "entity framework", "blazor")):
        return RoleArchetype.DOTNET_BACKEND
    if any(
        k in blob
        for k in (
            "machine learning",
            "deep learning",
            "computer vision",
            "tensorflow",
            "keras",
            "pytorch",
            "data scientist",
            "data engineer",
            "ai engineer",
            "ml engineer",
            "nlp",
        )
    ):
        return RoleArchetype.AI_DATA_VISION
    if any(
        k in blob
        for k in ("python", "fastapi", "django", "flask", "c++", "systems engineer", "linux")
    ):
        return RoleArchetype.PYTHON_BACKEND_SYSTEMS
    return RoleArchetype.GENERAL_SOFTWARE_ENG


def compute_salary_benchmark(country: str, location: str) -> str:
    """Provide realistic local entry-level compensation benchmarks by region."""
    combined = normalize_text(f"{country} {location}")
    if (
        "switzerland" in combined
        or "suica" in combined
        or "zurich" in combined
        or "geneva" in combined
    ):
        return "CHF 80k-95k / year (CH Entry Benchmark)"
    if (
        "germany" in combined
        or "munich" in combined
        or "berlin" in combined
        or "austria" in combined
    ):
        return "EUR 45k-55k / year (DACH Entry Benchmark)"
    if (
        "netherlands" in combined
        or "amsterdam" in combined
        or "ireland" in combined
        or "dublin" in combined
    ):
        return "EUR 42k-54k / year (EU West Entry Benchmark)"
    if "uk" in combined or "london" in combined or "united kingdom" in combined:
        return "GBP 35k-48k / year (UK Entry Benchmark)"
    if (
        "portugal" in combined
        or any(tok in combined for tok in _NORTH_PT_KEYWORDS)
        or any(tok in combined for tok in _DISTANT_PT_KEYWORDS)
    ):
        return "EUR 1,250-1,550 / mo x14 (PT Junior Benchmark)"
    return "EUR 35k-50k / year (EU Remote Benchmark)"


def evaluate_domain_gates(
    job: JobRecord,
    max_experience_years: float = 3.0,
    extracted_languages: list[str] | None = None,
    detected_min_years: float | None = None,
    is_entry_level: bool | None = None,
) -> DomainGateEvaluation:
    """Run all deterministic knockout gates in sequence and return full metadata."""
    inferred_mod = infer_work_modality(job.title, job.location, job.description, job.work_modality)
    entry_flag = (
        is_entry_level
        if is_entry_level is not None
        else (job.is_entry_level_or_trainee or bool(_ENTRY_LEVEL_TITLE_RE.search(job.title)))
    )
    years = (
        detected_min_years
        if (detected_min_years is not None and detected_min_years > 0)
        else (
            job.detected_min_years
            if job.detected_min_years > 0
            else extract_min_years_from_text(job.title, job.description)
        )
    )
    archetype = classify_role_archetype(job.title, job.primary_stack, job.description)
    benchmark = compute_salary_benchmark(job.country, job.location)

    for check in (
        check_domain_block(job.title, job.description),
        check_seniority_knockout(
            job.title,
            job.description,
            detected_min_years=years,
            is_entry_level=entry_flag,
            max_allowed_years=max_experience_years,
        ),
        check_language_knockout(
            job.title,
            job.description,
            extracted_languages=extracted_languages or job.mandatory_languages,
        ),
        check_geographic_block(job.country, job.location, inferred_mod, job.description),
    ):
        if not check.passed:
            return DomainGateEvaluation(
                passed=False,
                rejection_reason=check.reason,
                detected_min_years=years,
                is_entry_level_or_trainee=entry_flag,
                inferred_modality=inferred_mod,
                role_archetype=archetype,
                salary_benchmark=benchmark,
            )

    return DomainGateEvaluation(
        passed=True,
        rejection_reason="",
        detected_min_years=years,
        is_entry_level_or_trainee=entry_flag,
        inferred_modality=inferred_mod,
        role_archetype=archetype,
        salary_benchmark=benchmark,
    )
