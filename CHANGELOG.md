# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Documentation
- Add root `CHANGELOG.md` following Keep a Changelog format with release history summarized from Git commits.

### Testing
- Add offline unit tests in `tests/test_changelog.py` covering Conventional Commit parsing, section grouping, non-conventional fallback, release notes rendering, and validation failures.
- Extend `tests/test_docs_integrity.py` to verify `CHANGELOG.md` structure, privacy boundaries, forbidden filename rules, and dash hygiene.

### CI / Infrastructure
- Add standard-library CLI `scripts/generate_changelog.py` to parse Conventional Commits, emit Markdown release notes, and validate `CHANGELOG.md`.
- Add `.github/workflows/release-notes.yml` to append generated release notes to the job summary and idempotently update the `v2.0.0-next` GitHub draft release without pushing to protected `main`.

## [2.0.0] - 2026-12-31

### Added
- Initial ATS Platform v2.0 foundation with local-first job aggregation, hybrid AI scoring, LaTeX/Tectonic CV and cover letter generation, FastAPI web UI, CI checks, and agent governance (`2448046`).
- SQLite LLM evaluation cache and 3-layer hybrid Gemini evaluation funnel (`#4`, `79dfbf5`).
- Hybrid evaluation funnel layer visibility in the web dashboard (`#6`, `517c823`).
- Gemini per-run budget guard, `usageMetadata` telemetry, and `doctor`, `cache-stats`, and `cache-prune` CLI commands (`#9`, `a1c2bf5`).

### Changed
- Standardized English defaults across modules, aligned README verification commands with CI, and enforced Ruff code hygiene (`#1`, `753a85d`).
- Centralized Northern Portugal geography and hybrid funnel configuration (`#4`, `79dfbf5`).
- Decomposed `DatabaseManager` into typed SQLite repository modules under `ats_platform/core/repositories/`, added composite SQLite indexes, and eliminated N+1 deduplication queries (`#5`, `968ab44`).

### Fixed
- Blocked non-IT engineering titles in domain rules and fixed single-pass LaTeX backslash escaping (`#4`, `79dfbf5`).
- Honored explicit empty stages filters in `list_applications` (`#5`, `968ab44`).
- Deferred FastAPI database initialization from module import time to the application lifespan hook (`#8`, `f35b9ef`).
- Configured `pytest` `pythonpath` for root CLI module imports (`#9`, `a1c2bf5`).

### Security
- Hardened scraper SSRF validation, localhost API Origin/Host and PDF directory confinement guards, background workers, and LaTeX escaping, and eliminated `innerHTML` XSS sinks in the web UI (`#6`, `517c823`).

### Documentation
- Overhauled `README.md` with architecture overview, Mermaid diagrams, and quickstart instructions (`#6`, `517c823`).
- Added `docs/ARCHITECTURE.md`, `docs/SECURITY_MODEL.md`, and `docs/TESTING_STRATEGY.md` (`#7`, `fdb1274`).
- Synchronized Phase 3 architecture, security model, and testing strategy documentation (`#8`, `f35b9ef`).

### Testing
- Added deterministic tests for English defaults and legacy SQLite schema migration (`#1`, `753a85d`).
- Added deterministic offline unit and integration test suite across core, domain, scrapers, AI, LaTeX, and API modules (`#3`, `314bd11`).
- Removed strict xfails and added Phase 2A cache, config, and hybrid funnel tests (`#4`, `79dfbf5`).
- Added offline repository, query-plan, v1 migration, WAL stress, and module-wide live database immutability tests (`#5`, `968ab44`).
- Added adversarial SSRF, API, LaTeX, worker, and UI security hardening tests (`#6`, `517c823`).
- Added automated documentation integrity tests validating paths, Mermaid blocks, privacy rules, and dash hygiene (`#7`, `fdb1274`).
- Added offline E2E pipeline, CLI, cache repository, and Gemini budget guard tests (`#9`, `a1c2bf5`).
