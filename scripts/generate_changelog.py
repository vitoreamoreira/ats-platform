"""Generate Keep a Changelog release notes from Conventional Commits and validate CHANGELOG.md."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

SECTION_ORDER: tuple[str, ...] = (
    "Added",
    "Changed",
    "Fixed",
    "Security",
    "Documentation",
    "Testing",
    "CI / Infrastructure",
)

ALLOWED_CHANGELOG_SECTIONS: frozenset[str] = frozenset((*SECTION_ORDER, "Deprecated", "Removed"))

_TYPE_TO_SECTION: dict[str, str] = {
    "feat": "Added",
    "fix": "Fixed",
    "refactor": "Changed",
    "perf": "Changed",
    "docs": "Documentation",
    "test": "Testing",
    "ci": "CI / Infrastructure",
    "chore": "CI / Infrastructure",
    "security": "Security",
}

_HEX_PREFIX_RE = re.compile(r"^([0-9a-fA-F]{7,40})\s+(.+)$")
_CONVENTIONAL_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^)]+)\))?(?P<breaking>!)?:\s+(?P<description>.+)$"
)
_CHANGELOG_TITLE_RE = re.compile(r"^# Changelog\s*$")
_VERSION_HEADING_RE = re.compile(
    r"^## \[(?P<version>Unreleased|\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)\]"
    r"(?: - (?P<date>\d{4}-\d{2}-\d{2}))?\s*$"
)
_ALLOWED_EMAIL_DOMAINS: frozenset[str] = frozenset({"example.com", "example.org", "example.net"})
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")

_FORBIDDEN_FILENAME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("forbidden personal rules doc", re.compile(r"\bregras_perfil\.md\b", re.IGNORECASE)),
    ("forbidden profile rules doc", re.compile(r"\bprofile_rules\.md\b", re.IGNORECASE)),
    ("forbidden links queue file", re.compile(r"\blinks_to_process\.txt\b", re.IGNORECASE)),
    (
        "forbidden local candidate profile",
        re.compile(r"(?<!\.example)\bcandidate_profile\.json\b", re.IGNORECASE),
    ),
    (
        "forbidden local evaluation criteria",
        re.compile(r"(?<!\.example)\bevaluation_criteria\.json\b", re.IGNORECASE),
    ),
    ("forbidden Windows binary filename", re.compile(r"\btectonic\.exe\b", re.IGNORECASE)),
    ("forbidden local DB filename", re.compile(r"\bats_platform\.db\b", re.IGNORECASE)),
    ("forbidden legacy DB filename", re.compile(r"\blegacy_ats\.db\b", re.IGNORECASE)),
    ("forbidden legacy PT DB filename", re.compile(r"\brecrutamento\.db\b", re.IGNORECASE)),
    (
        "forbidden bare dotenv file",
        re.compile(r"(?<![A-Za-z0-9_])\.env(?!\.example\b)(?![A-Za-z0-9_])", re.IGNORECASE),
    ),
)

_PII_AND_STYLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("author handle/first name", re.compile(r"\bvitor\b", re.IGNORECASE)),
    ("author github handle", re.compile(r"\bvitoreamoreira\b", re.IGNORECASE)),
    ("Windows user home path", re.compile(r"[A-Za-z]:\\Users\\")),
    ("macOS user home path", re.compile(r"/Users/")),
    ("Linux user home path", re.compile(r"/home/")),
    ("legacy PT token recrutamento", re.compile(r"\brecrutamento\b", re.IGNORECASE)),
    ("legacy PT token notas_pessoais", re.compile(r"\bnotas_pessoais\b", re.IGNORECASE)),
    ("legacy PT token pontos_fortes", re.compile(r"\bpontos_fortes\b", re.IGNORECASE)),
    ("legacy PT token pontos_atencao", re.compile(r"\bpontos_atencao\b", re.IGNORECASE)),
    ("Google API key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("Gemini API key", re.compile(r"AQ\.Ab8[0-9A-Za-z\-_]{20,}")),
    ("GitHub token", re.compile(r"ghp_[0-9A-Za-z]{36}|github_pat_[0-9A-Za-z_]{20,}")),
    ("PEM private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("Unicode em dash", re.compile("\u2014")),
    ("Unicode en dash", re.compile("\u2013")),
)


@dataclass(frozen=True)
class CommitEntry:
    """Parsed representation of a single Git commit subject."""

    commit_hash: str | None
    raw_subject: str
    commit_type: str | None
    scopes: tuple[str, ...]
    breaking: bool
    description: str
    section: str
    is_conventional: bool


def _normalize_dashes(text: str) -> str:
    return text.replace("\u2014", "-").replace("\u2013", "-")


def parse_commit_line(line: str) -> CommitEntry | None:
    """Parse a commit line from git log or an injected plain subject line.

    Supports ``"<hash>\\x1f<subject>"``, ``"<short_hash> <subject>"``, and ``"<subject>"``.
    Non-conventional subjects fall back cleanly to the ``Changed`` section.
    """
    stripped = line.strip()
    if not stripped:
        return None

    commit_hash: str | None = None
    subject = stripped

    if "\x1f" in stripped:
        raw_hash, raw_subject = stripped.split("\x1f", 1)
        raw_hash = raw_hash.strip()
        raw_subject = raw_subject.strip()
        if raw_hash and re.fullmatch(r"[0-9a-fA-F]{7,40}", raw_hash):
            commit_hash = raw_hash.lower()
        subject = raw_subject
    else:
        prefix_match = _HEX_PREFIX_RE.match(stripped)
        if prefix_match:
            commit_hash = prefix_match.group(1).lower()
            subject = prefix_match.group(2).strip()

    if not subject:
        return None

    conv_match = _CONVENTIONAL_RE.match(subject)
    if conv_match:
        commit_type = conv_match.group("type").lower()
        if commit_type in _TYPE_TO_SECTION:
            raw_scope = conv_match.group("scope") or ""
            scopes = tuple(part.strip().lower() for part in raw_scope.split(",") if part.strip())
            breaking = bool(conv_match.group("breaking"))
            description = conv_match.group("description").strip()
            if commit_type == "security" or (
                commit_type in {"feat", "fix"} and "security" in scopes
            ):
                section = "Security"
            else:
                section = _TYPE_TO_SECTION[commit_type]
            return CommitEntry(
                commit_hash=commit_hash,
                raw_subject=subject,
                commit_type=commit_type,
                scopes=scopes,
                breaking=breaking,
                description=description,
                section=section,
                is_conventional=True,
            )

    return CommitEntry(
        commit_hash=commit_hash,
        raw_subject=subject,
        commit_type=None,
        scopes=(),
        breaking=False,
        description=subject,
        section="Changed",
        is_conventional=False,
    )


def parse_commit_lines(lines: Iterable[str]) -> list[CommitEntry]:
    """Parse multiple commit lines preserving input order."""
    entries: list[CommitEntry] = []
    for line in lines:
        entry = parse_commit_line(line)
        if entry is not None:
            entries.append(entry)
    return entries


def group_commits(entries: Iterable[CommitEntry]) -> dict[str, list[CommitEntry]]:
    """Group parsed commits in canonical Keep a Changelog section order."""
    buckets: dict[str, list[CommitEntry]] = {section: [] for section in SECTION_ORDER}
    for entry in entries:
        target = entry.section if entry.section in buckets else "Changed"
        buckets[target].append(entry)
    return {section: items for section, items in buckets.items() if items}


def format_entry_bullet(entry: CommitEntry) -> str:
    """Format a single commit entry as a Markdown bullet with zero em/en dashes."""
    description = _normalize_dashes(entry.description)
    prefix = "[BREAKING] " if entry.breaking else ""
    body = f"**{', '.join(entry.scopes)}**: {description}" if entry.scopes else description
    hash_suffix = f" (`{entry.commit_hash[:7]}`)" if entry.commit_hash else ""
    return f"- {prefix}{body}{hash_suffix}"


def format_release_notes(
    entries: Sequence[CommitEntry],
    rev_range: str | None = None,
) -> str:
    """Render clean Markdown release notes grouped by Keep a Changelog sections."""
    lines: list[str] = ["## Release Notes"]
    if rev_range:
        lines.append("")
        lines.append(f"Range: `{_normalize_dashes(rev_range)}`")

    grouped = group_commits(entries)
    if not grouped:
        lines.append("")
        lines.append("No commits found for the selected revision range.")
        return "\n".join(lines) + "\n"

    for section, section_entries in grouped.items():
        lines.append("")
        lines.append(f"### {section}")
        for entry in section_entries:
            lines.append(format_entry_bullet(entry))

    return _normalize_dashes("\n".join(lines)) + "\n"


def read_git_log(rev_range: str | None = None, repo_root: Path | None = None) -> list[str]:
    """Read non-merge commits from git history using a safe, option-injection-proof call."""
    cmd = ["git", "log", "--no-merges", "--format=%H%x1f%s"]
    if rev_range is not None:
        cleaned_range = rev_range.strip()
        if cleaned_range.startswith("-"):
            raise ValueError("Revision range must not start with '-'.")
        if cleaned_range:
            cmd.append(cleaned_range)

    result = subprocess.run(
        cmd,
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise RuntimeError(f"git log failed: {detail}")
    return result.stdout.splitlines()


def validate_changelog_text(markdown: str) -> list[str]:
    """Validate Keep a Changelog headings, privacy boundaries, and dash hygiene."""
    violations: list[str] = []
    if not markdown.strip():
        return ["CHANGELOG content is empty."]

    has_title = False
    has_unreleased = False
    in_version_section = False
    valid_section_count = 0
    bullet_count = 0

    for lineno, line in enumerate(markdown.splitlines(), start=1):
        if _CHANGELOG_TITLE_RE.match(line):
            has_title = True

        if line.startswith("## "):
            heading_match = _VERSION_HEADING_RE.match(line)
            if not heading_match:
                violations.append(f"L{lineno}: invalid version heading '{line}'")
                in_version_section = False
            else:
                version = heading_match.group("version")
                release_date = heading_match.group("date")
                if version == "Unreleased":
                    has_unreleased = True
                    if release_date is not None:
                        violations.append(
                            f"L{lineno}: [Unreleased] heading must not include a date"
                        )
                elif release_date is None:
                    violations.append(
                        f"L{lineno}: release heading '[{version}]' must include ' - YYYY-MM-DD'"
                    )
                in_version_section = True
        elif line.startswith("### "):
            section_name = line[4:].strip()
            if not in_version_section:
                violations.append(
                    f"L{lineno}: section heading '### {section_name}' appears outside a version"
                )
            elif section_name not in ALLOWED_CHANGELOG_SECTIONS:
                violations.append(
                    f"L{lineno}: unsupported Keep a Changelog section '### {section_name}'"
                )
            else:
                valid_section_count += 1
        elif in_version_section and line.lstrip().startswith("- "):
            bullet_count += 1

        for label, pattern in (*_FORBIDDEN_FILENAME_PATTERNS, *_PII_AND_STYLE_PATTERNS):
            match = pattern.search(line)
            if match:
                violations.append(f"L{lineno}: {label} detected ('{match.group(0)}')")

        for email_match in _EMAIL_RE.finditer(line):
            domain = email_match.group(1).lower()
            if domain not in _ALLOWED_EMAIL_DOMAINS:
                violations.append(f"L{lineno}: non-example email domain detected ('{domain}')")

    if not has_title:
        violations.append("Missing required top-level '# Changelog' heading.")
    if not has_unreleased:
        violations.append("Missing required '## [Unreleased]' heading.")
    if valid_section_count == 0:
        violations.append("Missing valid Keep a Changelog '### <Section>' headings.")
    if bullet_count == 0:
        violations.append("CHANGELOG contains no bullet entries under any version section.")

    return violations


def validate_changelog_file(path: Path) -> list[str]:
    """Read and validate a CHANGELOG.md file from disk."""
    if not path.is_file():
        return [f"CHANGELOG file not found: {path}"]
    content = path.read_text(encoding="utf-8")
    return validate_changelog_text(content)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate Keep a Changelog release notes from Conventional Commits "
            "or validate an existing CHANGELOG.md file."
        )
    )
    parser.add_argument(
        "--range",
        dest="rev_range",
        type=str,
        default=None,
        help="Optional git revision range (for example, v1.0.0..HEAD).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--release-notes",
        action="store_true",
        help="Print clean Markdown release notes to stdout.",
    )
    mode_group.add_argument(
        "--check",
        type=Path,
        default=None,
        metavar="PATH",
        help="Validate a Keep a Changelog Markdown file and exit non-zero on violations.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check is not None:
        violations = validate_changelog_file(args.check)
        if violations:
            for item in violations:
                print(item, file=sys.stderr)
            return 1
        print(f"CHANGELOG check passed: {args.check}")
        return 0

    try:
        raw_lines = read_git_log(args.rev_range)
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    entries = parse_commit_lines(raw_lines)
    notes = format_release_notes(entries, rev_range=args.rev_range)
    print(notes, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
