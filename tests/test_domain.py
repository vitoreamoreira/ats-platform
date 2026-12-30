from __future__ import annotations

from collections.abc import Callable

import pytest

from ats_platform.core.schemas import JobRecord, RoleArchetype, WorkModality
from ats_platform.domain.rules import (
    check_domain_block,
    check_geographic_block,
    check_language_knockout,
    check_seniority_knockout,
    classify_role_archetype,
    compute_salary_benchmark,
    evaluate_domain_gates,
    extract_min_years_from_text,
    infer_work_modality,
)


@pytest.mark.parametrize(
    ("title", "location", "description", "current", "expected"),
    [
        ("Junior Dev (Hybrid)", "Porto", "", WorkModality.UNKNOWN, WorkModality.HYBRID),
        ("Junior Dev", "Porto (Híbrido)", "", WorkModality.UNKNOWN, WorkModality.HYBRID),
        ("Junior Dev", "Zurich On-site", "", WorkModality.UNKNOWN, WorkModality.ONSITE),
        ("Junior Dev", "Braga Presencial", "", WorkModality.UNKNOWN, WorkModality.ONSITE),
        ("Junior Dev", "Remote", "Work from anywhere.", WorkModality.UNKNOWN, WorkModality.REMOTE),
        (
            "Junior Dev",
            "Remote",
            "2 days per week in office, hybrid model.",
            WorkModality.UNKNOWN,
            WorkModality.HYBRID,
        ),
        ("Junior Dev", "Porto", "No hints here.", WorkModality.HYBRID, WorkModality.HYBRID),
        ("Junior Dev", "Porto", "100% remote team.", WorkModality.UNKNOWN, WorkModality.REMOTE),
        ("Junior Dev", "Porto", "On-site only role.", WorkModality.UNKNOWN, WorkModality.ONSITE),
        ("Junior Dev", "Porto", "No modality stated.", WorkModality.UNKNOWN, WorkModality.UNKNOWN),
    ],
)
def test_infer_work_modality(
    title: str,
    location: str,
    description: str,
    current: WorkModality,
    expected: WorkModality,
) -> None:
    assert infer_work_modality(title, location, description, current) == expected


@pytest.mark.parametrize(
    ("country", "location", "modality", "description", "expected_pass"),
    [
        ("Portugal", "Porto", WorkModality.ONSITE, "", True),
        ("Portugal", "Braga", WorkModality.HYBRID, "", True),
        ("Portugal", "Aveiro", WorkModality.REMOTE, "", True),
        ("Portugal", "Guimarães", WorkModality.ONSITE, "", True),
        ("Portugal", "Vila Nova de Gaia", WorkModality.HYBRID, "", True),
        ("Portugal", "Lisbon", WorkModality.ONSITE, "", False),
        ("Portugal", "Lisboa", WorkModality.HYBRID, "", False),
        ("Portugal", "Coimbra", WorkModality.HYBRID, "", False),
        ("Portugal", "Faro", WorkModality.ONSITE, "", False),
        ("Portugal", "Taguspark", WorkModality.ONSITE, "", False),
        ("Portugal", "Lisbon", WorkModality.REMOTE, "", True),
        ("Switzerland", "Zurich", WorkModality.ONSITE, "", True),
        ("Germany", "Berlin", WorkModality.HYBRID, "", True),
        ("Netherlands", "Amsterdam", WorkModality.REMOTE, "", True),
        ("Ireland", "Dublin", WorkModality.ONSITE, "", True),
        ("United Kingdom", "London", WorkModality.HYBRID, "", True),
        ("USA", "New York", WorkModality.ONSITE, "", False),
        ("Canada", "Toronto", WorkModality.HYBRID, "", False),
        ("USA", "Remote Worldwide", WorkModality.REMOTE, "Work from anywhere.", True),
        ("USA", "Remote", WorkModality.REMOTE, "US only candidates please.", False),
    ],
)
def test_check_geographic_block(
    country: str,
    location: str,
    modality: WorkModality,
    description: str,
    expected_pass: bool,
) -> None:
    result = check_geographic_block(country, location, modality, description)
    assert result.passed is expected_pass
    if not expected_pass:
        assert "Geographic Gate" in result.reason


@pytest.mark.parametrize(
    ("description", "extracted_langs", "expected_pass"),
    [
        ("Fluent English and native Portuguese.", ["English", "Portuguese"], True),
        ("Spanish is acceptable for this team.", ["Spanish"], True),
        ("Fluent German (C1) is mandatory.", None, False),
        ("Must speak French at C1 level.", None, False),
        ("Dutch native required.", None, False),
        ("Requirements:\nItalian fluent required.", None, False),
        ("Polish C1 mandatory.", None, False),
        ("Swedish fluent required.", None, False),
        ("English required.", ["German"], False),
        ("Requirements:\nGerman is a nice to have bonus.", None, True),
        ("Collaborate with our German office in English.", None, True),
    ],
)
def test_check_language_knockout(
    description: str,
    extracted_langs: list[str] | None,
    expected_pass: bool,
) -> None:
    result = check_language_knockout("Junior Software Engineer", description, extracted_langs)
    assert result.passed is expected_pass
    if not expected_pass:
        assert "Language Gate" in result.reason


def test_extract_min_years_and_seniority_knockout() -> None:
    assert (
        extract_min_years_from_text("Junior Developer", "Requires 5+ years of experience.") == 0.0
    )
    assert (
        extract_min_years_from_text("Software Engineer", "We require at least 4 years of Python.")
        == 4.0
    )
    assert (
        extract_min_years_from_text("Software Engineer", "2 years of hands-on experience in SQL.")
        == 2.0
    )

    for senior_title in (
        "Senior Backend Engineer",
        "Sr. Python Developer",
        "Tech Lead",
        "Principal Software Engineer",
        "Staff Engineer",
        "Software Architect",
        "Director of Engineering",
        "VP Engineering",
        "Engineering Manager",
        "Mid-Senior .NET Developer",
    ):
        res = check_seniority_knockout(senior_title, "")
        assert res.passed is False, f"Expected rejection for '{senior_title}'"

    assert (
        check_seniority_knockout("Junior Software Engineer", "5+ years experience").passed is True
    )
    assert check_seniority_knockout("Graduate Trainee Developer", "4+ years").passed is True
    assert (
        check_seniority_knockout("Software Engineer", "Requires 5+ years of experience.").passed
        is False
    )
    assert (
        check_seniority_knockout("Software Engineer", "2 years of experience in C#.").passed is True
    )
    assert (
        check_seniority_knockout(
            "Software Engineer",
            "No text years",
            detected_min_years=4.0,
            max_allowed_years=3.0,
        ).passed
        is False
    )
    assert (
        check_seniority_knockout(
            "Software Engineer",
            "No text years",
            detected_min_years=4.0,
            max_allowed_years=5.0,
        ).passed
        is True
    )


@pytest.mark.parametrize(
    ("title", "description", "expected_pass"),
    [
        ("SAP ABAP Developer", "Build enterprise ERP reports.", False),
        ("OutSystems Developer", "Low-code delivery.", False),
        ("Junior Developer", "Work on Salesforce Apex integrations.", False),
        ("ServiceNow Engineer", "ITSM workflows.", False),
        ("COBOL Programmer", "Legacy mainframe.", False),
        ("Senior Accountant", "Financial close.", False),
        ("Sales Representative", "Outbound pipeline.", False),
        ("Technical Recruiter", "Hire engineers.", False),
        ("HR Manager", "Manage payroll and benefits.", False),
        ("Junior Software Engineer", "Build Python APIs.", True),
        ("Backend Developer", "C# and SQL Server.", True),
        ("Junior Data Analyst", "SQL and Power BI.", True),
    ],
)
def test_check_domain_block(title: str, description: str, expected_pass: bool) -> None:
    result = check_domain_block(title, description)
    assert result.passed is expected_pass


@pytest.mark.xfail(
    strict=True,
    reason="Known Phase 2 bug: _IT_TITLE_WHITELIST_RE matches bare 'engineer' in 'Civil Engineer'",
)
def test_check_domain_block_civil_engineer_known_bug() -> None:
    assert check_domain_block("Civil Engineer", "Bridge design.").passed is False


@pytest.mark.parametrize(
    ("title", "stack", "description", "expected"),
    [
        ("Junior Backend Dev", "C# / .NET", "ASP.NET Core APIs", RoleArchetype.DOTNET_BACKEND),
        (
            "Junior ML Engineer",
            "Python",
            "PyTorch and computer vision",
            RoleArchetype.AI_DATA_VISION,
        ),
        (
            "Junior Systems Engineer",
            "C++",
            "Linux and FastAPI services",
            RoleArchetype.PYTHON_BACKEND_SYSTEMS,
        ),
        (
            "Graduate Software Engineer",
            "Software Engineering",
            "Build maintainable applications",
            RoleArchetype.GENERAL_SOFTWARE_ENG,
        ),
    ],
)
def test_classify_role_archetype(
    title: str,
    stack: str,
    description: str,
    expected: RoleArchetype,
) -> None:
    assert classify_role_archetype(title, stack, description) == expected


@pytest.mark.parametrize(
    ("country", "location", "expected_fragment"),
    [
        ("Switzerland", "Zurich", "CHF 80k-95k"),
        ("Germany", "Berlin", "EUR 45k-55k"),
        ("Netherlands", "Amsterdam", "EUR 42k-54k"),
        ("United Kingdom", "London", "GBP 35k-48k"),
        ("Portugal", "Porto", "PT Junior Benchmark"),
        ("Spain", "Remote", "EU Remote Benchmark"),
    ],
)
def test_compute_salary_benchmark(country: str, location: str, expected_fragment: str) -> None:
    assert expected_fragment in compute_salary_benchmark(country, location)


def test_evaluate_domain_gates_pass_and_fail_fast(
    job_factory: Callable[..., JobRecord],
) -> None:
    good = job_factory()
    ev = evaluate_domain_gates(good)
    assert ev.passed is True
    assert ev.rejection_reason == ""
    assert ev.is_entry_level_or_trainee is True
    assert ev.inferred_modality == WorkModality.HYBRID
    assert ev.role_archetype == RoleArchetype.DOTNET_BACKEND
    assert "PT Junior Benchmark" in ev.salary_benchmark

    bad_lang = job_factory(description="Fluent German C1 mandatory for all engineers.")
    ev_bad = evaluate_domain_gates(bad_lang)
    assert ev_bad.passed is False
    assert "Language Gate" in ev_bad.rejection_reason
