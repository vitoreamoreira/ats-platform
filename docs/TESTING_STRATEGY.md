# Testing Strategy

Autonomous ATS Platform v2.0 relies on a fast, free, **100% offline deterministic verification suite**. Tests never contact live job boards, local Ollama daemons, paid Google Gemini APIs, HuggingFace Hub, or the operator's live SQLite database.

## 1. Two-Tier Verification Architecture

| Tier | Entrypoint | Purpose | Typical Runtime |
| :--- | :--- | :--- | :--- |
| **Unit & Integration Suite** | `python -m pytest` (`tests/`) | Exhaustive deterministic verification (313+ offline tests) across config, schemas, SQLite repositories, query plans, concurrency, domain rules, scrapers, AI hybrid funnel, LaTeX rendering, FastAPI security, adversarial hardening, English standardization, and docs integrity. | ~4 seconds |
| **4-Subsystem Certification Audit** | `python -m ats_platform.audit` (`ats_platform/audit.py`) | End-to-end smoke certification executed inside an isolated `tempfile.TemporaryDirectory`: (1) SQLite WAL/FTS5/dedup/invariants, (2) domain rules + scoring, (3) LaTeX rendering (+ Tectonic 1-page PDF check when installed), (4) FastAPI endpoints, `403` lockdown, SSRF guard, PDF confinement, and `web/` asset purity. | ~2 seconds (longer if loading local SentenceTransformer weights) |

Static analysis complements both tiers:

- **Lint & Format**: `ruff check ats_platform cli.py tests` and `ruff format --check ats_platform cli.py tests` (configured in `pyproject.toml`: Python 3.12 target, 100-char line length, rules `E`, `F`, `I`, `B`, `UP`).
- **Static Type Checking**: `pyright ats_platform cli.py` (configured in `pyrightconfig.json`: `pythonVersion: "3.12"`, `typeCheckingMode: "standard"`).

## 2. Offline Isolation Architecture (`tests/conftest.py`)

`tests/conftest.py` enforces three hard isolation guards so neither developer machines nor CI runners can accidentally trigger network traffic, mutate real data, or leak state across tests.

### 2.1 Live Database Redirection (`_guarded_db_init`)

`ats_platform/api/server.py` uses lazy FastAPI `lifespan` / on-demand initialization so importing the module does not instantiate `DatabaseManager()` or touch `DATA_DIR` (verified directly by `tests/test_api.py`). As defense-in-depth against any uninjected `DatabaseManager()` call targeting the operator's real database:

1. `tests/conftest.py` computes `_REAL_DB_PATH` independently of config reloads.
2. At **conftest import time** (before any test module imports `server.py`), it wraps `DatabaseManager.__init__` with `_guarded_db_init`.
3. Any call targeting `None` or `_REAL_DB_PATH` is transparently redirected to `_GUARD_DB_PATH` inside a temporary directory cleaned up via `atexit.register(shutil.rmtree, ...)`.
4. As defense-in-depth, `tests/test_repositories.py` runs an autouse module-scoped fixture (`_verify_real_db_untouched_across_suite`) and an explicit test (`test_real_database_remains_untouched`) asserting the SHA-256 digest of the real DB path before and after test execution is unchanged.

### 2.2 Network Transport Blackhole

The autouse fixture `_block_live_http_and_remote_embeddings` monkeypatches `requests.adapters.HTTPAdapter.send` to raise immediately:

```python
RuntimeError("Live HTTP requests are forbidden in offline unit tests.")
```

Any accidental unmocked HTTP call (from scrapers, Ollama, Gemini, or URL re-extraction) fails the test loudly instead of flaking on external latency or consuming API quota.

### 2.3 Model & Health-Cache Isolation

The same autouse fixture also enforces:

- `SemanticMatcher._ensure_model` returns `None`, forcing the deterministic `_lexical_cosine` offline matcher unless a specific test injects a fake embedding model.
- `ollama_evaluator._HEALTH_CACHE` is reset to `{}` before every test, eliminating cross-test state leakage from the 10-second health TTL cache.

### 2.4 Shared Anonymized Fixtures

| Fixture | Scope | Description |
| :--- | :--- | :--- |
| `demo_profile` | function | Deep copy of `config/candidate_profile.example.json` loaded with `demo_mode=True`. |
| `demo_criteria` | function | Deep copy of `config/evaluation_criteria.example.json` loaded with `demo_mode=True`. |
| `tmp_db` | function | Fresh isolated SQLite WAL `DatabaseManager` under `pytest`'s `tmp_path`. |
| `job_factory` | function | Deterministic factory yielding valid `JobRecord` instances with Porto entry-level defaults and sequential IDs/URLs. |

## 3. Mocking Boundaries & Test Module Matrix

The suite prioritizes testing **real internal code paths** (real SQLite WAL files, real Pydantic validation, real regex gates, real FastAPI middleware, real LaTeX templates) while mocking only external process/network boundaries.

| Test Module | Real Components Exercised | Mocked Boundaries | Key Guarantees Verified |
| :--- | :--- | :--- | :--- |
| `tests/test_smoke.py` | Package import graph | None | `ats_platform` imports cleanly with zero runtime config. |
| `tests/test_core.py` | `config.py`, `text_cleaner.py`, `schemas.py`, `DatabaseManager` facade | `monkeypatch` on config paths and env vars | Fail-closed profile loading, `_load_dotenv_file` parsing, HTML/boilerplate cleaning, URL tracking stripping, 7 location tiers, SHA-256 fingerprint/description hashes, lifecycle state invariants, `llm_evaluation_cache` CRUD. |
| `tests/test_repositories.py` | Real on-disk SQLite WAL, FTS5 triggers, `MigrationsRepository`, `JobsRepository`, `ApplicationsRepository`, `EvaluationCacheRepository` | None (temp SQLite files) | Transaction rollback integrity, idempotent v1-to-v2 legacy migration, multi-cluster deduplication, protected stage expiry guards, `C#`/`C++`/`.NET` special-token search, `LIKE` wildcard escaping, SQLi neutralization, **22 `EXPLAIN QUERY PLAN` assertions** (verifying index use and no temp B-trees), and **8-thread `Barrier` WAL read/write stress test** (`PRAGMA integrity_check == ok`). |
| `tests/test_domain.py` | `ats_platform/domain/rules.py` | `EVALUATION_CRITERIA_PATH` override for geo test | Modality inference, 3-tier geography gate, multilingual language knockouts, seniority extraction, proprietary lock-in / non-IT blocks, archetype classification, regional salary benchmarks. |
| `tests/test_scrapers.py` | `ats_boards.py`, `resilient_extractor.py`, `expired_sweeper.py`, `collector.py` | `get_thread_http_session`, `safe_http_get`, `socket.getaddrinfo`, board fetcher spies, temp `LINKS_FILE_PATH` | Greenhouse/Lever/Ashby/Workable JSON parsing and error tolerance, SSRF scheme/hostname/IP/redirect blocking, byte truncation, JSON-LD and DOM extraction, `QUARANTINE` resolution, 404/410/closed-signal sweeping, cancellation, cross-board dedup in collection cycles. |
| `tests/test_ai.py` | `semantic_matcher.py`, `ollama_evaluator.py`, `gemini_evaluator.py`, `scoring_engine.py` | `_ensure_model` fake vector model, `get_ollama_session`, `get_gemini_session`, `extract_job_facts_ollama`, `extract_job_facts_gemini` | Lexical vs. dense vector matching, health TTL cache, Gemini OpenAPI schema `$ref` inlining, `responseSchema` vs. separate Search Grounding calls, score ceilings (`92`/`78`), missing-skill/competition penalties, active-stage protection, full 3-layer hybrid funnel + SHA-256 caching + `429`/timeout/missing-key degradation. |
| `tests/test_latex.py` | `ats_platform/latex/generator.py` + `templates/cv_template.tex` & `templates/cover_letter_template.tex` | `_find_tectonic_binary`, `_compile_tex_to_pdf` | Full 10-character LaTeX escaping, `preserve_commands=True` behavior, archetype/paragraph selectors, whitelist skill ordering, zero unreplaced `VAR_` tokens across all compact levels, missing Tectonic error, 1-page retry loop and overflow failure. |
| `tests/test_api.py` | `ats_platform/api/server.py` (`TestClient`), `ats_platform/api/workers.py` | `get_cached_ollama_status`, `GEMINI_API_KEY`, `evaluate_job_hybrid`, `generate_application_documents`, `reextract_job_from_url`, `run_expired_sweeper`, `DatabaseManager.__init__` spy | Zero import-time DB creation until FastAPI `lifespan` startup (and lazy first-request fallback), `403` lockdown on external `Origin`/`Host`, pagination & KPI contracts, `403` PDF path-traversal block, basename-only `output_dir`, `404` missing resources, worker action validation, threaded worker completion/stop flow. |
| `tests/test_security_hardening.py` | `resilient_extractor.py`, `ats_boards.py`, `server.py`, `workers.py`, `generator.py`, `web/`, `README.md` | `socket.getaddrinfo`, `get_thread_http_session`, `safe_http_get`, `run_expired_sweeper`, `_find_tectonic_binary`, `_compile_tex_to_pdf`, `generate_application_documents`, `reextract_job_from_url` | 96 adversarial security checks: IPv4/IPv6/mapped-IPv6/NAT64/6to4/Teredo/obfuscated-IP SSRF and per-hop redirect blocking, bad-charset fallback, ATS board slug/oversized/poisoned-URL rejection, strict `Origin`/`Host` structured `403`, PDF traversal/UNC/ADS/reserved-name/symlink confinement, redacted error handlers, single-flight worker lock + `CANCELLING` non-regression + monotonic `run_id` + closed-loop SSE safety, LaTeX primitive neutralization + single-pass token safety + URL sanitization + output confinement, zero `innerHTML` XSS sinks in `web/app.js`, hybrid funnel UI markers, and English/em-dash-free web & README invariants. |
| `tests/test_english_standardization.py` | `config.py`, `migrations.py`, `rules.py`, `web/`, `templates/`, `.env.example` | Temp v1 SQLite fixture | Default English DB naming, backward-compatible migration of legacy Portuguese v1 metadata keys, multilingual job-matching rules intact, zero legacy Portuguese identifiers leaked into UI/templates/`.env.example`. |
| `tests/test_docs_integrity.py` | `docs/*.md` static validation + parser unit self-checks | None (pure filesystem read) | Every backticked path under `ats_platform/`, `config/`, `tests/`, `web/` exists on disk; zero PII, secrets, forbidden local filenames, or em/en dashes; every Mermaid fenced block is closed and starts with a valid diagram header. |

## 4. CI/CD Regression Prevention (`.github/workflows/ci.yml`)

Every push to `main` and every Pull Request (`opened`, `synchronize`, `reopened`, `labeled`, `unlabeled`) executes three independent GitHub Actions jobs:

1. **`quality-and-tests`** (`ubuntu-latest`, Python 3.12):
   - Installs CPU-only PyTorch wheel followed by `pip install -e ".[dev]"`.
   - Bootstraps demo config copies from `config/candidate_profile.example.json` and `config/evaluation_criteria.example.json`.
   - Enforces zero errors on `ruff check ats_platform cli.py tests`, `ruff format --check ats_platform cli.py tests`, `pyright ats_platform cli.py`, `pytest`, and `python -m ats_platform.audit`.
2. **`security-and-privacy`** (`ubuntu-latest`):
   - Inspects `git ls-files` and fails on forbidden exact paths, any file under `applications/` other than `applications/.gitkeep`, and forbidden binary/runtime extensions (`.db`, `.sqlite`, `.sqlite3`, `.pdf`, `.exe`, `.log`).
   - Regex-scans all tracked non-image files for Google/Gemini keys, GitHub tokens, and PEM private keys.
3. **`protected-paths-guard`** (`ubuntu-latest`, PRs only):
   - Computes `git diff --name-only "origin/${BASE_REF}...HEAD"` and requires the `human-approved` PR label whenever `.github/workflows/`, `.gitignore`, `AGENTS.md`, or `SPEC.md` is modified.

When all three jobs succeed on a standard code, test, or docs PR, squash auto-merge completes deterministically (`AGENTS.md`).

## 5. Running the Full Certification Suite Locally

From a clean repository clone with Python 3.12+:

```bash
# 1. Install package and dev dependencies
python -m pip install -e ".[dev]"

# 2. Run linting and formatting checks
python -m ruff check ats_platform cli.py tests
python -m ruff format --check ats_platform cli.py tests

# 3. Run static type checking
python -m pyright ats_platform cli.py

# 4. Run full offline test suite (or target docs integrity only)
python -m pytest
python -m pytest tests/test_docs_integrity.py

# 5. Run the 4-subsystem certification audit
python -m ats_platform.audit
```

Notes:
- On environments where `ruff`, `pyright`, and `pytest` shims are not on `PATH` (common on Windows), prefer the `python -m <tool>` form shown above.
- No local configuration files or API keys are required to run `pytest` or `python -m ats_platform.audit`: both use `demo_mode=True` and the tracked `config/candidate_profile.example.json` and `config/evaluation_criteria.example.json` templates.
- If Tectonic is not installed locally, `ats_platform/audit.py` skips PDF binary compilation and verifies parameterized `.tex` rendering instead; `tests/test_latex.py` always exercises the 1-page retry state machine using a mocked compiler.
