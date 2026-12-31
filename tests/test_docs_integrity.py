from __future__ import annotations

import re
from pathlib import Path

from scripts.generate_changelog import validate_changelog_file

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
CHANGELOG_PATH: Path = ROOT_DIR / "CHANGELOG.md"
DOCS_DIR: Path = ROOT_DIR / "docs"
REQUIRED_DOCS: tuple[str, ...] = (
    "ARCHITECTURE.md",
    "SECURITY_MODEL.md",
    "TESTING_STRATEGY.md",
)

_TRACKED_PREFIXES: tuple[str, ...] = ("ats_platform/", "config/", "tests/", "web/")
_INLINE_CODE_RE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
_REPO_PATH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])((?:ats_platform|config|tests|web)/[A-Za-z0-9_./*-]+(?:#L\d+(?:-L?\d+)?)?)"
)
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,})(.*)$")
_MERMAID_HEADERS: tuple[str, ...] = (
    "sequenceDiagram",
    "flowchart ",
    "flowchart\t",
    "graph ",
    "graph\t",
    "stateDiagram-v2",
    "stateDiagram",
    "classDiagram",
    "erDiagram",
    "xychart-beta",
)

# Forbidden local filenames built dynamically or matched case-insensitively so this
# test file itself does not leak raw personal paths.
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

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_ALLOWED_EMAIL_DOMAINS: frozenset[str] = frozenset({"example.com", "example.org", "example.net"})


def _extract_backticked_repo_paths(markdown: str) -> list[tuple[int, str]]:
    """Return `(line_number, normalized_rel_path)` pairs from inline backticks outside fences."""
    found: list[tuple[int, str]] = []
    in_fence = False
    fence_len = 0

    for lineno, line in enumerate(markdown.splitlines(), start=1):
        fence_match = _FENCE_OPEN_RE.match(line)
        if not in_fence and fence_match:
            in_fence = True
            fence_len = len(fence_match.group(1))
            continue
        if in_fence:
            close_match = re.match(rf"^ {{0,3}}`{{{fence_len},}}\s*$", line)
            if close_match:
                in_fence = False
                fence_len = 0
            continue

        for span_match in _INLINE_CODE_RE.finditer(line):
            span = span_match.group(1)
            for path_match in _REPO_PATH_TOKEN_RE.finditer(span):
                raw_path = path_match.group(1).split("#", 1)[0].rstrip(".,;:)")
                if raw_path.startswith(_TRACKED_PREFIXES):
                    found.append((lineno, raw_path))
    return found


def _find_missing_repo_paths(markdown: str, root_dir: Path = ROOT_DIR) -> list[str]:
    errors: list[str] = []
    for lineno, rel_path in _extract_backticked_repo_paths(markdown):
        if "*" in rel_path:
            errors.append(f"L{lineno}: wildcard path forbidden in docs: '{rel_path}'")
            continue
        if not (root_dir / rel_path).exists():
            errors.append(f"L{lineno}: missing repository path: '{rel_path}'")
    return errors


def _find_pii_forbidden_or_dash_violations(markdown: str) -> list[str]:
    violations: list[str] = []
    for lineno, line in enumerate(markdown.splitlines(), start=1):
        for label, pattern in (*_FORBIDDEN_FILENAME_PATTERNS, *_PII_AND_STYLE_PATTERNS):
            match = pattern.search(line)
            if match:
                violations.append(f"L{lineno}: {label} detected ('{match.group(0)}')")
        for email_match in _EMAIL_RE.finditer(line):
            domain = email_match.group(1).lower()
            if domain not in _ALLOWED_EMAIL_DOMAINS:
                violations.append(f"L{lineno}: non-example email domain detected ('{domain}')")
    return violations


def _validate_mermaid_blocks(markdown: str) -> tuple[list[str], list[str]]:
    """Return `(headers_found, errors)` after validating every fenced mermaid block."""
    headers: list[str] = []
    errors: list[str] = []
    lines = markdown.splitlines()

    in_fence = False
    fence_len = 0
    in_mermaid = False
    mermaid_start = 0
    mermaid_body: list[str] = []

    for lineno, line in enumerate(lines, start=1):
        if not in_fence:
            open_match = _FENCE_OPEN_RE.match(line)
            if open_match:
                in_fence = True
                fence_len = len(open_match.group(1))
                info = open_match.group(2).strip()
                if info.startswith("mermaid"):
                    if info != "mermaid":
                        errors.append(f"L{lineno}: invalid mermaid fence info string '{info}'")
                    in_mermaid = True
                    mermaid_start = lineno
                    mermaid_body = []
            continue

        close_match = re.match(rf"^ {{0,3}}`{{{fence_len},}}\s*$", line)
        if close_match:
            if in_mermaid:
                first_stmt = ""
                for body_line in mermaid_body:
                    stripped = body_line.strip()
                    if stripped and not stripped.startswith("%%"):
                        first_stmt = stripped
                        break
                if not first_stmt:
                    errors.append(f"L{mermaid_start}: empty mermaid fenced block")
                elif not first_stmt.startswith(_MERMAID_HEADERS):
                    errors.append(
                        f"L{mermaid_start}: unsupported mermaid header '{first_stmt[:40]}'"
                    )
                else:
                    headers.append(first_stmt)
            in_fence = False
            fence_len = 0
            in_mermaid = False
            mermaid_body = []
            continue

        if in_mermaid:
            if _FENCE_OPEN_RE.match(line):
                errors.append(f"L{lineno}: nested fence opener inside unclosed mermaid block")
            mermaid_body.append(line)

    if in_mermaid:
        errors.append(f"L{mermaid_start}: unclosed mermaid fenced block at EOF")

    return headers, errors


def _iter_doc_files() -> list[Path]:
    assert DOCS_DIR.is_dir(), f"Missing docs directory: {DOCS_DIR}"
    doc_files = sorted(DOCS_DIR.glob("*.md"))
    assert doc_files, "No Markdown files found under docs/"
    return doc_files


def test_required_docs_exist_and_non_empty() -> None:
    for filename in REQUIRED_DOCS:
        path = DOCS_DIR / filename
        assert path.is_file(), f"Missing required doc: {path}"
        content = path.read_text(encoding="utf-8")
        assert len(content.strip()) >= 500, f"Document appears unexpectedly short: {path}"


def test_backticked_repo_paths_exist() -> None:
    all_errors: list[str] = []
    distinct_paths: set[str] = set()

    for doc_file in _iter_doc_files():
        content = doc_file.read_text(encoding="utf-8")
        for _, rel_path in _extract_backticked_repo_paths(content):
            distinct_paths.add(rel_path)
        for err in _find_missing_repo_paths(content):
            all_errors.append(f"{doc_file.name}: {err}")

    assert not all_errors, "Broken path references in docs/:\n" + "\n".join(all_errors)
    assert len(distinct_paths) >= 20, (
        f"Expected at least 20 distinct repo paths verified in docs/, got {len(distinct_paths)}"
    )


def test_docs_contain_zero_pii_secrets_forbidden_filenames_or_em_dashes() -> None:
    all_violations: list[str] = []
    for doc_file in _iter_doc_files():
        content = doc_file.read_text(encoding="utf-8")
        for violation in _find_pii_forbidden_or_dash_violations(content):
            all_violations.append(f"{doc_file.name}: {violation}")

    assert not all_violations, "Privacy/style violations in docs/:\n" + "\n".join(all_violations)


def test_mermaid_fenced_blocks_are_valid_and_closed() -> None:
    all_errors: list[str] = []
    arch_headers: list[str] = []

    for doc_file in _iter_doc_files():
        content = doc_file.read_text(encoding="utf-8")
        headers, errors = _validate_mermaid_blocks(content)
        if doc_file.name == "ARCHITECTURE.md":
            arch_headers = headers
        for err in errors:
            all_errors.append(f"{doc_file.name}: {err}")

    assert not all_errors, "Invalid Mermaid blocks in docs/:\n" + "\n".join(all_errors)
    assert any(h.startswith("sequenceDiagram") for h in arch_headers), (
        "docs/ARCHITECTURE.md must contain at least one valid Mermaid sequenceDiagram block"
    )


def test_docs_integrity_validators_catch_synthetic_defects() -> None:
    missing = _find_missing_repo_paths("See `ats_platform/does_not_exist.py` for details.")
    assert len(missing) == 1 and "does_not_exist.py" in missing[0]

    wildcard = _find_missing_repo_paths("Check `ats_platform/ai/*.py`.")
    assert len(wildcard) == 1 and "wildcard" in wildcard[0]

    forbidden_sample = "Load " + "candidate_" + "profile.json and " + "." + "env"
    forbidden_hits = _find_pii_forbidden_or_dash_violations(forbidden_sample)
    assert len(forbidden_hits) >= 2

    dash_sample = "Alpha " + "\u2014" + " Beta " + "\u2013" + " Gamma"
    dash_hits = _find_pii_forbidden_or_dash_violations(dash_sample)
    assert len(dash_hits) == 2

    _, unclosed_errs = _validate_mermaid_blocks("```mermaid\nsequenceDiagram\nA->>B: hi\n")
    assert any("unclosed" in e for e in unclosed_errs)

    _, bad_header_errs = _validate_mermaid_blocks("```mermaid\ninvalidDiagram\nA->>B: hi\n```\n")
    assert any("unsupported mermaid header" in e for e in bad_header_errs)

    _, empty_errs = _validate_mermaid_blocks("```mermaid\n%% comment only\n```\n")
    assert any("empty mermaid" in e for e in empty_errs)


def test_changelog_exists_and_meets_integrity_standards() -> None:
    assert CHANGELOG_PATH.is_file(), f"Missing required CHANGELOG.md: {CHANGELOG_PATH}"
    content = CHANGELOG_PATH.read_text(encoding="utf-8")
    assert len(content.strip()) >= 200, "CHANGELOG.md appears unexpectedly short"

    privacy_violations = _find_pii_forbidden_or_dash_violations(content)
    assert not privacy_violations, "Privacy/style violations in CHANGELOG.md:\n" + "\n".join(
        privacy_violations
    )

    structure_violations = validate_changelog_file(CHANGELOG_PATH)
    assert not structure_violations, (
        "Keep a Changelog validation violations in CHANGELOG.md:\n"
        + "\n".join(structure_violations)
    )
