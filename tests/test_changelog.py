from __future__ import annotations

from pathlib import Path

import pytest

from scripts import generate_changelog

ROOT_DIR: Path = Path(__file__).resolve().parent.parent


def test_parse_conventional_commits_all_supported_types() -> None:
    lines = [
        "",
        "   ",
        "1111111111111111111111111111111111111111\x1ffeat(ai,cli): add budget guard",
        "2222222 fix(api): defer DB initialization",
        "refactor(db): split repository modules",
        "perf(db): add composite indexes",
        "docs(readme): update quickstart",
        "test: add offline E2E pipeline tests",
        "ci: add release notes workflow",
        "chore: trigger refresh",
        "security!: rotate token handling",
        "feat(security,web): eliminate XSS sinks",
    ]
    entries = generate_changelog.parse_commit_lines(lines)
    assert len(entries) == 10

    assert entries[0].commit_hash == "1111111111111111111111111111111111111111"
    assert entries[0].commit_type == "feat"
    assert entries[0].scopes == ("ai", "cli")
    assert entries[0].section == "Added"
    assert entries[0].is_conventional is True
    assert entries[0].breaking is False

    assert entries[1].commit_hash == "2222222"
    assert entries[1].section == "Fixed"

    assert entries[2].section == "Changed"
    assert entries[3].section == "Changed"
    assert entries[4].section == "Documentation"
    assert entries[5].section == "Testing"
    assert entries[6].section == "CI / Infrastructure"
    assert entries[7].section == "CI / Infrastructure"

    assert entries[8].commit_type == "security"
    assert entries[8].breaking is True
    assert entries[8].section == "Security"

    assert entries[9].commit_type == "feat"
    assert entries[9].scopes == ("security", "web")
    assert entries[9].section == "Security"


def test_group_commits_maps_and_orders_sections() -> None:
    lines = [
        "chore: housekeeping task",
        "docs: add architecture guide",
        "fix(security): block private IP redirects",
        "feat: add SQLite LLM cache",
        "test: cover parser fallback",
    ]
    grouped = generate_changelog.group_commits(generate_changelog.parse_commit_lines(lines))
    assert list(grouped.keys()) == [
        "Added",
        "Security",
        "Documentation",
        "Testing",
        "CI / Infrastructure",
    ]
    assert "Changed" not in grouped
    assert "Fixed" not in grouped


def test_non_conventional_commit_fallback_and_dash_normalization() -> None:
    em_dash = "\u2014"
    en_dash = "\u2013"
    entries = generate_changelog.parse_commit_lines(
        [
            f"abcdef1 Update parser behavior {em_dash} handle edge cases {en_dash} safely",
            "wip(misc): temporary snapshot",
        ]
    )
    assert len(entries) == 2
    for entry in entries:
        assert entry.is_conventional is False
        assert entry.commit_type is None
        assert entry.section == "Changed"

    bullet = generate_changelog.format_entry_bullet(entries[0])
    assert em_dash not in bullet
    assert en_dash not in bullet
    assert "(`abcdef1`)" in bullet


def test_release_notes_cli_output_with_mocked_git_log(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sample_lines = [
        "aaaaaaa\x1ffeat(cli): add cache-stats command",
        "bbbbbbb\x1ffix(api): validate origin header",
        "ccccccc\x1fMiscellaneous cleanup commit",
    ]
    captured_ranges: list[str | None] = []

    def fake_read_git_log(
        rev_range: str | None = None,
        repo_root: Path | None = None,
    ) -> list[str]:
        captured_ranges.append(rev_range)
        return sample_lines

    monkeypatch.setattr(generate_changelog, "read_git_log", fake_read_git_log)

    exit_code = generate_changelog.main(["--release-notes"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "## Release Notes" in out
    assert "### Added" in out
    assert "### Changed" in out
    assert "### Fixed" in out
    assert "**cli**: add cache-stats command (`aaaaaaa`)" in out
    assert "**api**: validate origin header (`bbbbbbb`)" in out
    assert "Miscellaneous cleanup commit (`ccccccc`)" in out
    assert captured_ranges == [None]

    exit_code_ranged = generate_changelog.main(["--range", "v1.0.0..HEAD", "--release-notes"])
    assert exit_code_ranged == 0
    ranged_out = capsys.readouterr().out
    assert "Range: `v1.0.0..HEAD`" in ranged_out
    assert captured_ranges == [None, "v1.0.0..HEAD"]

    monkeypatch.setattr(
        generate_changelog,
        "read_git_log",
        lambda rev_range=None, repo_root=None: [],
    )
    assert generate_changelog.main(["--release-notes"]) == 0
    empty_out = capsys.readouterr().out
    assert "No commits found for the selected revision range." in empty_out


def test_read_git_log_rejects_option_injection(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="must not start with '-'"):
        generate_changelog.read_git_log("--exec=evil")

    exit_code = generate_changelog.main(["--range=--all", "--release-notes"])
    assert exit_code == 1
    assert "Error:" in capsys.readouterr().err


def test_check_cli_passes_for_valid_and_repo_changelog(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sample = (
        "# Changelog\n\n"
        "## [Unreleased]\n\n"
        "### Added\n"
        "- Add automated release note generation.\n\n"
        "## [2.0.0] - 2026-12-31\n\n"
        "### Fixed\n"
        "- Fix request validation edge case.\n"
    )
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(sample, encoding="utf-8")

    assert generate_changelog.main(["--check", str(changelog)]) == 0
    assert "CHANGELOG check passed" in capsys.readouterr().out

    repo_changelog = ROOT_DIR / "CHANGELOG.md"
    assert generate_changelog.main(["--check", str(repo_changelog)]) == 0
    assert "CHANGELOG check passed" in capsys.readouterr().out


def test_check_cli_fails_on_structure_pii_forbidden_filenames_and_dashes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_path = tmp_path / "does_not_exist.md"
    assert generate_changelog.main(["--check", str(missing_path)]) == 1
    assert "not found" in capsys.readouterr().err

    valid_base = "# Changelog\n\n## [Unreleased]\n\n### Added\n- Initial entry.\n"
    fake_token = "ghp_" + "a" * 36
    forbidden_profile = "candidate_" + "profile.json"
    forbidden_db = "ats_" + "platform.db"
    forbidden_env = "." + "env"
    bad_email = "user@" + "personal-mail.invalid"

    cases: tuple[tuple[str, str, str], ...] = (
        ("missing_title", "## [Unreleased]\n\n### Added\n- Entry.\n", "# Changelog"),
        (
            "missing_unreleased",
            "# Changelog\n\n## [2.0.0] - 2026-12-31\n\n### Added\n- Entry.\n",
            "Unreleased",
        ),
        ("missing_date", valid_base + "\n## [2.0.0]\n\n### Fixed\n- Bugfix.\n", "YYYY-MM-DD"),
        (
            "dated_unreleased",
            "# Changelog\n\n## [Unreleased] - 2026-12-31\n\n### Added\n- Entry.\n",
            "must not include a date",
        ),
        (
            "bad_section",
            valid_base + "\n### Random\n- Entry.\n",
            "unsupported Keep a Changelog section",
        ),
        ("em_dash", valid_base + "\n- Alpha " + "\u2014" + " Beta\n", "Unicode em dash"),
        ("en_dash", valid_base + "\n- Alpha " + "\u2013" + " Beta\n", "Unicode en dash"),
        ("pii_email", valid_base + f"\n- Contact {bad_email}\n", "non-example email domain"),
        ("home_path", valid_base + "\n- Path /home/demo/project\n", "Linux user home path"),
        ("secret_token", valid_base + f"\n- Token {fake_token}\n", "GitHub token"),
        (
            "forbidden_profile",
            valid_base + f"\n- File {forbidden_profile}\n",
            "forbidden local candidate profile",
        ),
        ("forbidden_db", valid_base + f"\n- File {forbidden_db}\n", "forbidden local DB filename"),
        ("forbidden_env", valid_base + f"\n- File {forbidden_env}\n", "forbidden bare dotenv file"),
    )

    for case_name, content, expected_error in cases:
        target = tmp_path / f"{case_name}.md"
        target.write_text(content, encoding="utf-8")
        exit_code = generate_changelog.main(["--check", str(target)])
        err_output = capsys.readouterr().err
        assert exit_code == 1, f"Case '{case_name}' unexpectedly passed"
        assert expected_error in err_output, (
            f"Case '{case_name}' missing expected error '{expected_error}', got: {err_output}"
        )
