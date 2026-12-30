from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ats_platform.core.schemas import JobRecord, PipelineStage, RoleArchetype
from ats_platform.latex import generator


def test_escape_latex_full_and_preserve_commands() -> None:
    assert generator.escape_latex("") == ""

    raw = r"& % $ # _ { } ~ ^"
    escaped = generator.escape_latex(raw, preserve_commands=False)
    assert r"\&" in escaped
    assert r"\%" in escaped
    assert r"\$" in escaped
    assert r"\#" in escaped
    assert r"\_" in escaped
    assert r"\{" in escaped
    assert r"\}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"\textasciicircum{}" in escaped

    cmd_text = r"\textbf{C# & 100% SQL $5} already \& \%"
    preserved = generator.escape_latex(cmd_text, preserve_commands=True)
    assert r"\textbf{" in preserved
    assert r"C\# \& 100\% SQL \$5" in preserved
    assert r"\\&" not in preserved
    assert r"\\%" not in preserved


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("\\", r"\textbackslash{}"),
        (r"\textbf{C# & 100%}", r"\textbackslash{}textbf\{C\# \& 100\%\}"),
        (
            r"C:\Users\dev\{a_b}~^",
            r"C:\textbackslash{}Users\textbackslash{}dev\textbackslash{}\{a\_b\}\textasciitilde{}\textasciicircum{}",
        ),
        (r"{}\~^", r"\{\}\textbackslash{}\textasciitilde{}\textasciicircum{}"),
    ],
)
def test_escape_latex_backslash_and_brace_combinations(raw: str, expected: str) -> None:
    assert generator.escape_latex(raw, preserve_commands=False) == expected


def test_selection_helpers_and_skill_ordering(
    job_factory: Callable[..., JobRecord],
) -> None:
    ai_job = job_factory(role_archetype=RoleArchetype.AI_DATA_VISION)
    net_job = job_factory(role_archetype=RoleArchetype.DOTNET_BACKEND)
    sys_job = job_factory(
        role_archetype=RoleArchetype.PYTHON_BACKEND_SYSTEMS,
        title="Junior Distributed Systems Engineer",
    )
    py_job = job_factory(
        role_archetype=RoleArchetype.PYTHON_BACKEND_SYSTEMS,
        title="Junior Python Backend Engineer",
    )
    assert generator._select_group_key(ai_job) == "GROUP_1"
    assert generator._select_group_key(net_job) == "GROUP_3"
    assert generator._select_group_key(sys_job) == "GROUP_4"
    assert generator._select_group_key(py_job) == "GROUP_2"

    assert generator._select_intl_paragraph_key("France", "Paris") == "FRENCH"
    assert generator._select_intl_paragraph_key("Switzerland", "Zurich") == "DACH"
    assert generator._select_intl_paragraph_key("Ireland", "Dublin") == "INTERNATIONAL"

    assert generator._select_category_summary_key(net_job) == "DOTNET_BACKEND"
    assert generator._select_category_summary_key(ai_job) == "DATA_AI"
    assert (
        generator._select_category_summary_key(
            job_factory(role_archetype=RoleArchetype.GENERAL_SOFTWARE_ENG, title="SQL Developer")
        )
        == "DATABASE"
    )
    assert (
        generator._select_category_summary_key(
            job_factory(role_archetype=RoleArchetype.GENERAL_SOFTWARE_ENG, title="C++ Firmware Dev")
        )
        == "LOW_LEVEL_SYSTEMS"
    )
    assert (
        generator._select_category_summary_key(
            job_factory(role_archetype=RoleArchetype.GENERAL_SOFTWARE_ENG, title="Junior Developer")
        )
        == "GENERAL"
    )

    ordered = generator._order_skills_by_relevance(
        ["Java", "SQL", "Python", "C#"],
        job_factory(matched_skills=["C#"], description="Experience with Python required."),
        {"c#": ["c#", "csharp"]},
    )
    assert ordered[0] == "C#"
    assert ordered[1] == "Python"
    assert set(ordered) == {"Java", "SQL", "Python", "C#"}


def test_render_cv_tex_and_compact_levels(
    demo_profile: dict[str, Any],
    job_factory: Callable[..., JobRecord],
) -> None:
    job = job_factory(
        role_archetype=RoleArchetype.DOTNET_BACKEND,
        matched_skills=["C#", ".NET"],
    )
    lvl0 = generator._render_cv_tex(job, demo_profile, compact_level=0)
    lvl1 = generator._render_cv_tex(job, demo_profile, compact_level=1)
    lvl2 = generator._render_cv_tex(job, demo_profile, compact_level=2)

    for content in (lvl0, lvl1, lvl2):
        assert "VAR_" not in content
        assert r"\begin{document}" in content
        assert r"\end{document}" in content

    assert r"\documentclass[a4paper,11pt]{article}" in lvl0
    assert r"\documentclass[a4paper,10pt]{article}" in lvl1
    assert "left=1.1cm" in lvl1
    assert "left=0.95cm" in lvl2


def test_render_cover_letter_tex_escapes_special_chars(
    demo_profile: dict[str, Any],
    job_factory: Callable[..., JobRecord],
) -> None:
    job = job_factory(
        company="R&D Tech #1",
        title="Junior C# & SQL Developer (100% Remote_OK)",
        country="Switzerland",
        location="Zurich",
        cover_letter_company_hook="Excited about R&D's 100% uptime #mission.",
        cover_letter_technical_bridge="Built C# & SQL pipelines with 99% coverage_rate.",
    )
    cl0 = generator._render_cover_letter_tex(job, demo_profile, compact_level=0)
    cl1 = generator._render_cover_letter_tex(job, demo_profile, compact_level=1)

    for content in (cl0, cl1):
        assert "VAR_" not in content
        assert r"R\&D Tech \#1" in content
        assert r"100\% Remote\_OK" in content
        assert r"R\&D's 100\% uptime \#mission." in content
        assert r"C\# \& SQL pipelines" in content

    assert r"\documentclass[a4paper,11pt]{article}" in cl0
    assert r"\documentclass[a4paper,10pt]{article}" in cl1


def test_find_tectonic_binary_missing_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(generator, "TECTONIC_BIN_PATH", tmp_path / "missing_tectonic.exe")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="Tectonic compiler not found"):
        generator._find_tectonic_binary()


def test_generate_application_documents_mocked_compiler(
    tmp_path: Path,
    job_factory: Callable[..., JobRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bin = tmp_path / "tectonic"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(generator, "_find_tectonic_binary", lambda: fake_bin)

    def _fake_compile_ok(tex_path: Path, tectonic_bin: Path) -> tuple[Path, int]:
        pdf_path = tex_path.with_suffix(".pdf")
        pdf_path.write_bytes(b"%PDF-1.4 mock")
        return pdf_path, 1

    monkeypatch.setattr(generator, "_compile_tex_to_pdf", _fake_compile_ok)

    job = job_factory(pipeline_stage=PipelineStage.TODO)
    out_dir = tmp_path / "out_app"
    artifacts = generator.generate_application_documents(job, demo_mode=True, output_dir=out_dir)

    assert artifacts.cv_tex_path.is_file()
    assert artifacts.cover_letter_tex_path.is_file()
    assert artifacts.cv_pdf_path.is_file()
    assert artifacts.cover_letter_pdf_path.is_file()
    assert artifacts.cv_pages == 1
    assert artifacts.cover_letter_pages == 1
    assert job.pipeline_stage == PipelineStage.READY_TO_APPLY
    assert job.cv_path == str(artifacts.cv_pdf_path)

    # Retry compaction succeeds on second attempt (level 0 -> 2 pages, level 1 -> 1 page)
    attempts = {"count": 0}

    def _fake_compile_retry(tex_path: Path, tectonic_bin: Path) -> tuple[Path, int]:
        attempts["count"] += 1
        pdf_path = tex_path.with_suffix(".pdf")
        pdf_path.write_bytes(b"%PDF-1.4 mock")
        return pdf_path, 2 if attempts["count"] == 1 else 1

    monkeypatch.setattr(generator, "_compile_tex_to_pdf", _fake_compile_retry)
    retry_tex = tmp_path / "retry.tex"
    _, pages = generator._compile_with_one_page_guarantee(
        retry_tex, lambda lvl: f"level={lvl}", max_compact_level=2, tectonic_bin=fake_bin
    )
    assert pages == 1
    assert attempts["count"] == 2
    assert retry_tex.read_text(encoding="utf-8") == "level=1"

    # Always 2 pages raises RuntimeError
    def _fake_compile_overflow(tex_path: Path, tectonic_bin: Path) -> tuple[Path, int]:
        return tex_path.with_suffix(".pdf"), 2

    monkeypatch.setattr(generator, "_compile_tex_to_pdf", _fake_compile_overflow)
    with pytest.raises(RuntimeError, match="1-Page PDF Guarantee violated"):
        generator._compile_with_one_page_guarantee(
            tmp_path / "overflow.tex",
            lambda lvl: f"level={lvl}",
            max_compact_level=1,
            tectonic_bin=fake_bin,
        )


def test_sanitize_latex_url_and_single_pass_tokens() -> None:
    assert generator._sanitize_latex_url("javascript:alert(1)") == ""
    assert generator._sanitize_latex_url("https://example.com/{a}#b%c") == (
        "https://example.com/%7Ba%7D%23b%25c"
    )
    out = generator._replace_tokens_single_pass(
        "A=VAR_A B=VAR_B",
        {"VAR_A": "VAR_B", "VAR_B": "EXPANDED"},
    )
    assert out == "A=VAR_B B=EXPANDED"
