# Autonomous ATS Platform v2.0

A local-first recruitment intelligence system, deterministic job scoring engine, and 1-page LaTeX application generator built with Python 3.12, FastAPI, Pydantic v2, SQLite WAL + FTS5, and Server-Sent Events (SSE).

## Problem & Overview

Managing high-volume job discovery across multiple job boards and company ATS endpoints produces noisy duplicates, inconsistent eligibility filtering, and error-prone manual CV tailoring. Autonomous ATS Platform v2.0 solves this by separating **LLM fact extraction** from **deterministic Python scoring and knockout gates**, persisting normalized records in SQLite with cross-board deduplication, and generating 1-page LaTeX CVs and slot-filled cover letters strictly grounded in a verified candidate profile.

## What Works Today

- **Clean Python Package Layout (`ats_platform/`)**: Modular separation across `core/`, `domain/`, `ai/`, `scrapers/`, `latex/`, and `api/`, plus a unified `cli.py` entry point.
- **SQLite WAL + FTS5 + Dual-Layer Deduplication**: Thread-safe SQLite data access layer with FTS5 full-text search, composite indexes, single-pass KPI aggregation, and semantic `fingerprint_hash` merging across LinkedIn, Indeed, Greenhouse, Lever, Ashby, and manual URL imports.
- **Precompiled Deterministic Domain Gates**: 3-tier geographic filtering (North Portugal commuting zone, Remote-only distant Portugal, EU/EEA/CH/UK relocation, Global Remote), mandatory language knockouts, seniority thresholds, and proprietary lock-in stack exclusions.
- **Structured AI Fact Extraction + Deterministic Scoring**: Both local Ollama (`qwen2.5:7b`) and Google Gemini (`gemini-2.5-flash`) extract strictly typed `LLMJobExtraction` JSON facts (`temperature=0.0`). Python deterministically computes `compatibility_score` (0–100) and `strategic_score` (0–100) using `skill_whitelist` and `skill_equivalences`.
- **Zero-Hallucination 1-Page LaTeX Engine**: Deterministic archetype selection and whitelist skill ordering into parameterized `templates/cv_template.tex` and `templates/cover_letter_template.tex`, compiled via Tectonic with automatic `pypdf` 1-page verification and compact-spacing fallback.
- **FastAPI + SSE Control Center**: Localhost-locked (`127.0.0.1:5050`) REST API with real-time Server-Sent Events (`/api/events/stream`) and a native HTML5/CSS3/ES6+ frontend (`web/`).

## Quickstart (Demo Mode)

1. **Install dependencies**:
   ```bash
   python -m pip install -e ".[dev]"
   ```
2. **Initialize demo configuration & environment**:
   ```powershell
   Copy-Item .env.example .env
   Copy-Item config/candidate_profile.example.json config/candidate_profile.json
   Copy-Item config/evaluation_criteria.example.json config/evaluation_criteria.json
   ```
3. **Run the 4-subsystem audit suite**:
   ```bash
   python -m ats_platform.audit
   ```
4. **Start the FastAPI Control Center**:
   ```bash
   python cli.py serve
   ```
   Open `http://127.0.0.1:5050` in your browser.

## Architecture

| Layer | Module(s) | Responsibility |
| :--- | :--- | :--- |
| **Schemas & Config** | `ats_platform/core/schemas.py`, `config.py` | Pydantic v2 contracts, lifecycle state machine, fail-closed profile loader |
| **Storage & Search** | `ats_platform/core/db.py`, `text_cleaner.py` | SQLite WAL, FTS5 triggers, dual-layer deduplication, legacy DB migration |
| **Domain Rules** | `ats_platform/domain/rules.py` | Precompiled regex knockout gates (geography, language, seniority, domain) |
| **AI & Scoring** | `ats_platform/ai/*.py` | Multilingual embeddings, structured Qwen/Gemini extractors, deterministic scoring |
| **Collectors & Sweeper** | `ats_platform/scrapers/*.py` | Greenhouse/Lever/Ashby/JobSpy/URL ingestion and concurrent 404/410 sweeper |
| **LaTeX Engine** | `ats_platform/latex/generator.py`, `templates/*.tex` | Block-based CV & slot-filled Cover Letter compilation with 1-page PDF guarantee |
| **Control Center** | `ats_platform/api/*.py`, `web/*` | FastAPI endpoints, localhost origin lockdown, SSE worker orchestration, native UI |

## Automated vs. Manual Validation

- **Automated (Verified in CI & `ats_platform/audit.py`)**:
  - Lint and format checks (`python -m ruff check ats_platform cli.py tests` and `python -m ruff format --check ats_platform cli.py tests`), static type checking (`python -m pyright ats_platform cli.py`), and unit tests (`python -m pytest`).
  - SQLite WAL mode, composite indexes, FTS5 search, cross-board fingerprint merging, and lifecycle state transitions.
  - Precompiled geography, language, seniority, and domain knockout gates plus deterministic scoring.
  - Parameterized LaTeX rendering and 1-page PDF compilation via Tectonic + `pypdf` (when `tectonic` is present).
  - FastAPI endpoints, `403 Forbidden` enforcement on external `Origin`/`Host` headers, and static web asset purity.
- **Manual (Local Operator Environment)**:
  - Live scraping against external boards (`python cli.py collect`), live Ollama/Gemini evaluation (`python cli.py evaluate`), and visual browser inspection of `http://127.0.0.1:5050`.

## License

Released under the [MIT License](LICENSE).
