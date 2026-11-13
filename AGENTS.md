# Repository Agent Contract - ATS Platform

## Stack & Environment
- Python 3.12+, FastAPI, SQLite, Ollama (local LLM), Google Gemini API, LaTeX (Tectonic), Vanilla HTML/CSS/JS.
- Quality tools: `ruff` (lint + format), `pyright` (type checking), `pytest` (testing).

## Repository Map
- `ats_platform/core/` - config, SQLite DB, schemas, text cleaning
- `ats_platform/domain/` - deterministic eligibility and filtering rules
- `ats_platform/scrapers/` - ATS board scrapers, collectors, expired sweeper
- `ats_platform/ai/` - semantic matcher, Ollama/Gemini evaluators, scoring engine
- `ats_platform/latex/` - CV and cover letter LaTeX generation
- `ats_platform/api/` - FastAPI server and background workers
- `web/` - frontend assets
- `templates/` - LaTeX templates
- `tests/` - automated test suite (mirroring `ats_platform/` structure)

## Strict Language & Portfolio Standards
- All code, identifiers, comments, docstrings, log messages, UI strings, docs, commit messages, and PR descriptions MUST be in English.
- Keep changes modular, minimal, and well-typed. Avoid unrelated refactors outside the current task scope.

## Forbidden / Never-Commit Paths
Never stage, commit, or embed contents from:
- `.env`
- `config/candidate_profile.json`, `config/evaluation_criteria.json`
- `applications/` (except `.gitkeep`), `data/` (except `.gitkeep`), `logs/` (except `.gitkeep`)
- `bin/*.exe` or any compiled binaries
- `links_to_process.txt` or personal notes (`REGRAS_PERFIL.md`)

## Mandatory Verification Before Every Commit
Every code change MUST include or update deterministic tests in `tests/` proving the new behavior or bug fix works (mock all external HTTP, Ollama, and Gemini calls). Run and verify 0 errors on:
1. `ruff check ats_platform cli.py tests`
2. `ruff format --check ats_platform cli.py tests`
3. `pyright ats_platform cli.py`
4. `pytest`
5. `python -m ats_platform.audit`

## Autonomous Git & Pull Request Workflow
1. Never commit or push directly to `main`.
2. Create a focused branch: `feat/<topic>`, `fix/<topic>`, `refactor/<topic>`, `test/<topic>`, or `chore/<topic>`.
3. Use atomic Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`).
4. Push the branch and open a PR (`gh pr create`) detailing: summary of changes, files touched, and exact test commands run with results.
5. Enable auto-merge (`gh pr merge --auto --squash --delete-branch`) ONLY for normal code, test, and doc PRs.
6. Never attempt to bypass CI or weaken security/privacy checks. Any PR modifying `.github/workflows/`, `.gitignore`, `AGENTS.md`, or `SPEC.md` requires manual human approval via the `human-approved` label.
