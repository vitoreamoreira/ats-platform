# ATS Platform - Technical Specification

## 1. Objective
Local-first, modular job aggregation, hybrid AI evaluation, and tailored application generation platform (CV and Cover Letter via LaTeX/Tectonic). Built as a clean, production-grade public portfolio project written 100% in English, supporting safe autonomous agent development via Pull Requests and deterministic CI/CD auto-merge.

## 2. Architecture & Module Boundaries
- `ats_platform/core/`: configuration loader, SQLite persistence, Pydantic schemas, text normalization.
- `ats_platform/domain/`: deterministic business rules, hard filters (language, location, eligibility), and domain invariants.
- `ats_platform/scrapers/`: job board collectors (`ats_boards.py`, `collector.py`), resilient extraction, and expired-listing sweeper.
- `ats_platform/ai/`: hybrid evaluation pipeline combining semantic matching, local LLM scoring (Ollama), and cloud LLM evaluation/fallback (Gemini API).
- `ats_platform/latex/`: deterministic LaTeX template rendering and PDF compilation via external Tectonic binary.
- `ats_platform/api/`: FastAPI backend (`server.py`) and background job workers (`workers.py`).
- `web/`: lightweight static frontend (`index.html`, `app.js`, `styles.css`).
- `cli.py`: unified CLI entrypoint.
- `tests/`: deterministic unit and integration test suite with mocked external dependencies.

## 3. Privacy & Security Boundaries
- Zero PII, API keys, local databases, generated CVs/cover letters, or compiled binaries committed to Git.
- Tracked templates only: `.env.example`, `config/candidate_profile.example.json`, `config/evaluation_criteria.example.json`.
- Strictly ignored runtime/personal data: `.env`, `config/candidate_profile.json`, `config/evaluation_criteria.json`, `applications/*`, `data/*.db`, `logs/*.log`, `bin/*.exe`, `links_to_process.txt`.

## 4. Execution Phases
- **Phase 0 (English Standardization & Code Hygiene):**
  - Translate all Portuguese identifiers, comments, docstrings, log messages, UI labels, templates, and documentation to clean technical English without breaking runtime behavior.
  - Ensure `ruff check`, `ruff format --check`, and `pyright` pass cleanly across the codebase.
- **Phase 1 (Deterministic Testing & Autonomous CI/CD):**
  - Expand `tests/` to cover `core`, `domain`, `scrapers` (mocked HTTP), `ai` (mocked Ollama/Gemini), `latex` (template rendering), and `api` (FastAPI TestClient).
  - Verify GitHub Actions CI (`quality-and-tests`, `security-and-privacy`, `protected-paths-guard`) and auto-merge end-to-end.
- **Phase 2 (Reliability & Portfolio Polish):**
  - Harden scraper error handling, rate limiting, and retry backoff.
  - Review SQLite schema integrity, indexes, and idempotent upserts.
  - Polish `README.md` with architecture overview, setup commands, and Tectonic installation instructions.

## 5. Non-Goals (Out of Scope)
- No microservices, Kubernetes, or paid external databases.
- No live network, live Ollama, or paid Gemini API calls inside CI tests.
- No automatic job submission without explicit human trigger.

## 6. Acceptance Criteria
- 100% of tracked code, docs, templates, and UI text in English.
- `ruff check ats_platform cli.py tests`, `ruff format --check ats_platform cli.py tests`, `pyright ats_platform cli.py`, `pytest`, and `python -m ats_platform.audit` pass with 0 errors.
- Fresh clone runs cleanly using only `.example` configs and documented setup commands.
- Autonomous agent PRs auto-merge cleanly when CI passes and fail deterministically if tests, types, lint, or privacy rules break.
