# System Architecture

Autonomous ATS Platform v2.0 is a local-first recruitment intelligence, hybrid AI evaluation, and 1-page LaTeX application generation system. Its core design principle is strict separation between **untrusted LLM fact extraction** (`LLMJobExtraction` in `ats_platform/core/schemas.py`) and **deterministic Python eligibility, scoring, persistence, and document rendering**.

## 1. Module Boundaries

Every runtime responsibility maps to a cohesive package under `ats_platform/`, paired with a thin CLI entrypoint (`cli.py`) and a static vanilla web frontend (`web/`).

| Layer | Repository Path | Primary Symbols & Responsibility |
| :--- | :--- | :--- |
| **Configuration** | `ats_platform/core/config.py` | Zero-dependency `_load_dotenv_file`, path constants (`DB_PATH`, `LEGACY_DB_PATH`, `CANDIDATE_PROFILE_PATH`, `EVALUATION_CRITERIA_PATH`, `LINKS_FILE_PATH`, `TECTONIC_BIN_PATH`, `APPLICATIONS_DIR`, `DATA_DIR`, `LOGS_DIR`, `BIN_DIR`), fail-closed `load_candidate_profile`, `load_evaluation_criteria`, `get_north_portugal_locations`, `get_gemini_min_local_score`, `is_gemini_search_grounding_enabled`, rotating file/console logger (`get_logger`). |
| **Schemas & State Machine** | `ats_platform/core/schemas.py` | Pydantic v2 contracts (`LLMJobExtraction`, `JobRecord`, `JobUpdateRequest`, `JobArchiveRequest`, `DashboardKPIs`, `PaginatedJobsResponse`), status/stage enums (`JobStatus`, `PipelineStage`, `WorkModality`, `WorkerStatus`, `RoleArchetype`), and canonical `JobRecord.resolve_lifecycle_state()`. |
| **Normalization & Hashing** | `ats_platform/core/text_cleaner.py` | `normalize_text`, `clean_html_description`, `clean_description_boilerplate`, `normalize_url`, `compute_location_tier`, `compute_job_fingerprint` (24-hex SHA-256), `compute_description_hash` (64-hex SHA-256), `generate_job_id` (12-hex SHA-256), `normalize_publication_date`. |
| **Persistence Facade** | `ats_platform/core/db.py` | Thread-safe `DatabaseManager` delegating to typed repositories under `ats_platform/core/repositories/` plus `migrate_legacy_sqlite_db`. |
| **SQLite Connection & Locks** | `ats_platform/core/repositories/connection.py` | `SQLiteConnectionFactory` managing WAL mode, `busy_timeout`, lock-free `read_connection()`, RLock-serialized `transaction(immediate=True)`, `explain_query_plan`, `escape_like_pattern`, and safe row accessors. |
| **Schema & Migrations** | `ats_platform/core/repositories/migrations.py` | `MigrationsRepository` owning `SCHEMA_SQL`, `POST_MIGRATION_INDEXES_SQL`, FTS5 triggers (`jobs_ai`, `jobs_ad`, `jobs_au`), `rebuild_fts_index`, location/date backfills, and idempotent v1-to-v2 `migrate_legacy_db`. |
| **Jobs Repository** | `ats_platform/core/repositories/jobs_repo.py` | `JobsRepository` owning `UPSERT_JOB_SQL`, dual-layer deduplication, `deduplicate_fingerprints`, `mark_expired` / `mark_expired_batch`, `recalibrate_all_scores`, `split_search_tokens`, `resolve_sort_clause`, and `query_paginated`. |
| **Applications Repository** | `ats_platform/core/repositories/applications_repo.py` | `ApplicationsRepository` owning single-pass `get_dashboard_kpis`, `record_artifacts`, `clear_artifacts`, `transition_stage`, `list_applications`, and `get_funnel_analytics`. |
| **LLM Extraction Cache** | `ats_platform/core/repositories/cache_repo.py` | `EvaluationCacheRepository` owning content-addressed `llm_evaluation_cache` lookup, canonical upsert, selective invalidation, TTL/capacity `prune`, and `clear_all`. |
| **Domain Knockout Gates** | `ats_platform/domain/rules.py` | Precompiled regex rules implementing `check_domain_block`, `check_seniority_knockout`, `check_language_knockout`, `check_geographic_block`, `infer_work_modality`, `classify_role_archetype`, `compute_salary_benchmark`, and `evaluate_domain_gates`. |
| **Collectors & Sweeper** | `ats_platform/scrapers/collector.py`, `ats_platform/scrapers/ats_boards.py`, `ats_platform/scrapers/resilient_extractor.py`, `ats_platform/scrapers/expired_sweeper.py` | Multi-source ATS board collectors (Greenhouse, Lever, Ashby, Workable), JobSpy integration, manual URL queue ingestion, SSRF-hardened `safe_http_get`, JSON-LD/DOM extraction, and concurrent 404/410 expiration sweeping. |
| **AI & Scoring Pipeline** | `ats_platform/ai/semantic_matcher.py`, `ats_platform/ai/ollama_evaluator.py`, `ats_platform/ai/gemini_evaluator.py`, `ats_platform/ai/scoring_engine.py` | Multilingual dense embeddings with lexical cosine fallback, local Ollama structured JSON extraction, cloud Gemini structured extraction with optional Search Grounding, calibrated deductive scoring, and the 3-layer `evaluate_job_hybrid` funnel. |
| **LaTeX / PDF Engine** | `ats_platform/latex/generator.py` | Zero-hallucination rendering into `templates/cv_template.tex` and `templates/cover_letter_template.tex`, control-char stripping, character escaping & dangerous TeX primitive neutralization (`escape_latex`), `\href` URL sanitization (`_sanitize_latex_url`), single-pass substitution (`_replace_tokens_single_pass`), skill ordering (`_order_skills_by_relevance`), `APPLICATIONS_DIR` output confinement, and Tectonic compilation with `pypdf` 1-page guarantee. |
| **API & Workers** | `ats_platform/api/server.py`, `ats_platform/api/workers.py` | FastAPI app factory (`create_app`) with lazy `lifespan` / on-demand `DatabaseManager` and `WorkerManager` initialization (zero import-time DB creation), strict `localhost_origin_lockdown` (`_is_allowed_origin`, `_is_allowed_host`), structured redacted error handlers (`_error_json`, `sanitize_error_message`), REST endpoints, `_resolve_confined_pdf_path` PDF downloads, thread-safe single-flight `WorkerManager` with monotonic `run_id` guards, and closed-loop-safe `SSEBroadcaster`. |
| **Frontend & Tooling** | `web/index.html`, `web/app.js`, `web/styles.css`, `cli.py`, `ats_platform/audit.py` | Zero-build static Control Center consuming REST + SSE with zero-`innerHTML` DOM rendering (`createEl`, `safeExternalUrl`) and 3-layer hybrid funnel telemetry (`describeFunnelLayer`), unified CLI (`serve`, `collect`, `evaluate`, `sweep`, `migrate`, `recalibrate`, `dedup`, `audit`), and standalone 4-subsystem certification harness. |

## 2. End-to-End Data Flow

The sequence diagram below traces a job posting from external ingestion through SHA-256 caching, the 3-layer hybrid evaluation funnel, 1-page LaTeX compilation, and real-time FastAPI/SSE delivery.

```mermaid
sequenceDiagram
    autonumber
    actor Operator as Operator / CLI
    participant UI as Web UI (web/app.js)
    participant API as FastAPI (server.py)
    participant Worker as WorkerManager (workers.py)
    participant Collector as Collector (collector.py)
    participant Boards as ATS Boards / Extractor
    participant Cleaner as text_cleaner.py
    participant Rules as Domain Gates (rules.py)
    participant Funnel as Scoring Engine (scoring_engine.py)
    participant Semantic as SemanticMatcher
    participant DB as SQLite WAL + FTS5
    participant Ollama as Ollama (/api/chat)
    participant Gemini as Gemini API (v1beta)
    participant LaTeX as LaTeX Generator (Tectonic)

    Operator->>UI: Open Control Center (127.0.0.1:5050)
    UI->>API: GET /api/events/stream (SSE subscribe)
    UI->>API: POST /api/workers/collect/start
    API->>Worker: start_worker("collect")
    Worker->>Collector: run_collection_cycle(db)

    par Concurrent Board Ingestion (max_workers=6)
        Collector->>Boards: fetch_greenhouse_board / fetch_lever_board / fetch_ashby_board
        Collector->>Boards: collect_manual_links -> safe_http_get (SSRF-checked)
        Collector->>Boards: _collect_jobspy_batch (optional)
    end

    Boards-->>Collector: Raw HTML / JSON postings
    Collector->>Cleaner: clean_description_boilerplate, normalize_url, normalize_publication_date
    Collector->>Cleaner: compute_job_fingerprint (24-hex SHA-256), generate_job_id (12-hex SHA-256)
    Collector->>Semantic: compute_semantic_match_batch(titles, descriptions)
    Semantic-->>Collector: (semantic_similarity, RoleArchetype)
    Collector->>Funnel: apply_evaluation_to_job(extraction=None)
    Funnel->>Rules: evaluate_domain_gates(job)
    Rules-->>Funnel: DomainGateEvaluation
    Funnel-->>Collector: Pre-scored JobRecord (ceiling 78)
    Collector->>DB: JobsRepository.upsert(deduplicate=True)
    DB-->>DB: triggers jobs_ai/jobs_au sync jobs_fts
    Worker-->>UI: SSE worker_state + kpis_updated

    Operator->>API: POST /api/job/{job_id}/revaluate (or evaluate CLI)
    API->>Funnel: evaluate_job_hybrid(job, profile, criteria, db)
    Funnel->>Rules: Layer 1 evaluate_domain_gates(job)
    alt Layer 1 Knockout Failure
        Rules-->>Funnel: passed=False (Domain/Seniority/Language/Geo)
        Funnel-->>API: HybridEvaluationResult(layer_reached=1, status=REJECTED)
    else Layer 1 Passed
        Funnel->>Cleaner: compute_description_hash (64-hex SHA-256)
        Funnel->>DB: EvaluationCacheRepository.get(desc_hash, "ollama", model)
        alt Cache Miss (Layer 2)
            Funnel->>Ollama: extract_job_facts_ollama (temperature=0.0, JSON Schema)
            Ollama-->>Funnel: LLMJobExtraction JSON
            Funnel->>DB: EvaluationCacheRepository.upsert(desc_hash, "ollama", model, payload)
        else Cache Hit
            DB-->>Funnel: Cached LLMJobExtraction payload
        end
        Funnel->>Funnel: compute_deterministic_scores (ceiling 92 LLM / 78 heuristic)
        alt Layer 3 Eligible (status != REJECTED, score >= threshold, key configured)
            Funnel->>DB: EvaluationCacheRepository.get(desc_hash, "gemini", model)
            alt Cache Miss (Layer 3)
                opt Search Grounding Enabled
                    Funnel->>Gemini: fetch_company_context_with_grounding
                    Gemini-->>Funnel: Brief company summary
                end
                Funnel->>Gemini: extract_job_facts_gemini (responseSchema, temperature=0.0)
                Gemini-->>Funnel: LLMJobExtraction JSON
                Funnel->>DB: EvaluationCacheRepository.upsert(desc_hash, "gemini", model, payload)
            else Cache Hit
                DB-->>Funnel: Cached Gemini payload
            end
            Funnel->>Funnel: apply_evaluation_to_job (layer_reached=3)
        end
        Funnel-->>DB: JobsRepository.upsert(deduplicate=False)
        API-->>UI: SSE job_updated + kpis_updated
    end

    Operator->>API: POST /api/job/{job_id}/generate_application
    API->>LaTeX: generate_application_documents(job)
    LaTeX->>LaTeX: _order_skills_by_relevance + escape_latex
    loop compact_level 0..2 (CV) and 0..1 (CL)
        LaTeX->>LaTeX: subprocess.run([tectonic, tex_path], timeout=90)
        LaTeX->>LaTeX: PdfReader page count == 1?
    end
    LaTeX-->>DB: persist cv_path, cover_letter_path, stage=READY_TO_APPLY
    UI->>API: GET /api/job/{job_id}/download/cv
    API->>API: _resolve_confined_pdf_path (symlink/ADS/root check)
    API-->>UI: 200 application/pdf (or 403 outside root)
```

## 3. Algorithmic Complexity Analysis

All hot paths avoid unbounded scans, redundant regex compilation, and full-document memory bloat.

| Subsystem & Function | Time Complexity | Space Complexity | Key Engineering Bounds |
| :--- | :--- | :--- | :--- |
| `clean_html_description` (`ats_platform/core/text_cleaner.py`) | `O(L)` miss / `O(1)` hit | `O(2048 * L_avg)` | Bounded `@functools.lru_cache(maxsize=2048)`; strips `script`, `style`, `noscript`, `svg` nodes via BeautifulSoup. |
| `normalize_url` (`ats_platform/core/text_cleaner.py`) | `O(U + P log P)` | `O(U)` | Removes 17 tracking keys (`_TRACKING_QUERY_KEYS`) and sorts surviving query parameters `P` for canonical hashing. |
| `evaluate_domain_gates` (`ats_platform/domain/rules.py`) | `O(min(L, 2500))` | `O(1)` amortized | All regexes compiled at import time; `check_domain_block` scans `description[:1500]`; `check_geographic_block` scans `description[:2500]`; `_extract_language_requirement_sections` caches up to 2048 descriptions and keeps at most 80 requirement lines. |
| `SemanticMatcher.match` / `match_batch` (`ats_platform/ai/semantic_matcher.py`) | Dense: `O(B * D * |A|)` with `D=384, |A|=4`; Lexical: `O(|T_job| + |T_anchor|)` | `O(B * D)` / `O(|T|)` | Encodes against 4 pre-normalized archetype vectors in batches of `128`; offline lexical cosine fallback uses frequency dicts (`_TOKEN_RE`) with zero third-party model memory. |
| `compute_deterministic_scores` (`ats_platform/ai/scoring_engine.py`) | `O((M + N_nice) * W * A_avg)` | `O(W * A_avg + M)` | Boundary-aware regex check `_term_in_text` over extracted mandatory (`M`) and nice-to-have (`N_nice`) skills against candidate whitelist (`W`) and alias lists (`A_avg`). Deductive caps keep outputs bounded in `[0, 92]` (LLM) or `[0, 78]` (heuristic). |
| `JobsRepository.upsert` (`ats_platform/core/repositories/jobs_repo.py`) | `O(log N)` | `O(1)` | SQLite executes a `MULTI-INDEX OR` plan over `id`, `url`, and `fingerprint_hash` with `CASE` priority ordering (`id` > `url` > `fingerprint_hash`). |
| `JobsRepository.deduplicate_fingerprints` (`ats_platform/core/repositories/jobs_repo.py`) | `O(N log N + sum(k log k))` | `O(D)` | Fetches only rows belonging to duplicated `fingerprint_hash` groups; sorts each cluster of size `k` by `_survivor_rank`, then batch-updates survivors and deletes losers via `executemany`. |
| `JobsRepository.query_paginated` (`ats_platform/core/repositories/jobs_repo.py`) | `O(log N + offset + page_size)` | `O(page_size)` | Indexed `ORDER BY` clauses eliminate `USE TEMP B-TREE` sorts on primary tabs; list projection pops `description` and `interview_prep_guide`, sending only a 350-char `description_preview`. |
| `ApplicationsRepository.get_dashboard_kpis` (`ats_platform/core/repositories/applications_repo.py`) | `O(N)` single pass | `O(1)` | Computes all 14 KPI metrics in a single conditional `SUM(CASE WHEN ... THEN 1 ELSE 0 END)` scan instead of 14 separate round trips. |
| `_compile_with_one_page_guarantee` (`ats_platform/latex/generator.py`) | `O(1)` bounded passes | `O(T)` | At most 3 Tectonic passes for CV (`compact_level` `0, 1, 2`) and 2 passes for Cover Letter (`compact_level` `0, 1`); each subprocess enforces `timeout=90`. |

### Deterministic Scoring Formula

In `ats_platform/ai/scoring_engine.py` (`compute_deterministic_scores`), the raw compatibility score separates extraction quality from scoring math:

- Base offset: `51.5`
- Mandatory skill match ratio: `mandatory_ratio * 21.0`
- Skill depth bonus: `min(6.0, len(matched) * 1.4)`
- Semantic similarity: `clamp((sem - 0.25) / 0.52, 0.0, 1.0) * 13.0`
- Entry-level bonus: `6.0` (entry-level/trainee) or `3.0`
- Nice-to-have bonus: `min(2.0, nice_matches * 0.75)`
- Deductions:
  - Missing skills penalty: `9.5` (distant stack), `5.0` (transferable stack), or `5.5` (other), capped at `20.0`
  - Experience friction penalty: `0.0` (`<= 0.5 yrs`), `1.0`/`3.0` (`<= 1.5 yrs`), `2.0`/`7.0` (`<= 2.5 yrs`), or `12.0` (`> 2.5 yrs`)
  - Market competition penalty: `0.0` for `PT_NORTH`, `5.0` for all other location tiers
  - Substantive weakness penalty: `min(5.0, len(substantive_weaknesses) * 1.5)` when LLM-verified and `missing` is empty
- Unverified multiplier: `raw_compat *= 0.85` when `evaluated_by_llm` is `False`
- Hard caps: `<= 35` if any Layer 1 gate failed, `<= 78` if heuristic-only, `<= 92` if LLM-verified.

## 4. SQLite WAL, Concurrency, and FTS5 Design

### Connection & Locking Model

`SQLiteConnectionFactory` (`ats_platform/core/repositories/connection.py`) applies the following pragmas on every connection:

- `PRAGMA journal_mode=WAL;` (enabled persistently during `MigrationsRepository.init_schema` and `enable_wal`)
- `PRAGMA busy_timeout=30000;` (30s queue wait for cross-connection contention)
- `PRAGMA synchronous=NORMAL;` (durable under WAL without per-commit fsync overhead)
- `PRAGMA temp_store=MEMORY;`
- `PRAGMA foreign_keys=ON;`

Concurrency between FastAPI request threads and background worker threads (`WorkerManager`) follows a strict reader/writer split:

- **Concurrent Reads (`read_connection()`)**: Opens a lock-free connection (`autocommit_manual_tx=False`) and guarantees rollback of any accidental open transaction in `finally`, enabling unblocked dashboard pagination during long scraping or AI batches.
- **Serialized Writes (`transaction(immediate=True)`)**: Acquires an instance-level `threading.RLock`, sets `isolation_level=None`, and explicitly issues `BEGIN IMMEDIATE;`. Acquiring the reserved write lock upfront prevents mid-transaction `SQLITE_BUSY_SNAPSHOT` upgrade failures when multiple `DatabaseManager` instances share the same database file (verified by the 8-thread `Barrier` stress test in `tests/test_repositories.py`).

### FTS5 External Content Table & Special Token Handling

`MigrationsRepository` (`ats_platform/core/repositories/migrations.py`) defines `jobs_fts` as an external-content FTS5 virtual table:

```sql
CREATE VIRTUAL TABLE IF NOT EXISTS jobs_fts USING fts5(
    id UNINDEXED,
    title,
    company,
    location,
    country,
    primary_stack,
    description,
    notes,
    matched_skills,
    content='jobs',
    content_rowid='rowid'
);
```

Three triggers (`jobs_ai`, `jobs_ad`, `jobs_au`) keep `jobs_fts` synchronized automatically on every `INSERT`, `DELETE`, and `UPDATE`, with `rebuild_fts_index()` available for recovery. Because SQLite's default `unicode61` tokenizer strips punctuation characters such as `#`, `+`, and `.`, searching directly for `C#`, `C++`, or `.NET` via FTS5 alone would yield false positives (such as matching `Cloud`). `JobsRepository.split_search_tokens` solves this by partitioning tokens:

1. Standard alphanumeric tokens become double-quoted FTS5 prefix terms (`"python"*`), joined with `AND` inside `INNER JOIN jobs_fts f ON j.rowid = f.rowid`.
2. Special tokens containing `#`, `+`, or `.` become parameterized, wildcard-escaped `LIKE ? ESCAPE '\'` predicates across `title`, `primary_stack`, `matched_skills`, and `description`.

### Composite Index Inventory

`SCHEMA_SQL` and `POST_MIGRATION_INDEXES_SQL` (`ats_platform/core/repositories/migrations.py`) define targeted indexes covering every API tab, sort order, worker queue, and cache maintenance query:

| Table | Index | Covered Access Pattern |
| :--- | :--- | :--- |
| `jobs` | `idx_jobs_filter_sort` | Baseline status/archive/pipeline filter + score/discovery sort |
| `jobs` | `idx_jobs_status_arch_date` | `ALL_ACTIVE` / `PENDING` tabs sorted by `date_desc` |
| `jobs` | `idx_jobs_status_arch_score` | `ALL_ACTIVE` / `TODO` / `HIGH_MATCH` tabs sorted by `compatibility_desc` |
| `jobs` | `idx_jobs_pipeline_date` | `TODO` / `READY_TO_APPLY` / `QUARANTINE` tabs sorted by `date_desc` |
| `jobs` | `idx_jobs_archived_date` | `ARCHIVED` tab sorted by `date_desc` |
| `jobs` | `idx_jobs_pipeline_updated` | `ApplicationsRepository.list_applications` by stage |
| `jobs` | `idx_jobs_pending_ai_active` | `get_pending_ai_count` and active `get_pending_ai` worker queue |
| `jobs` | `idx_jobs_pending_ai_all` | `get_pending_ai(include_rejected=True)` |
| `jobs` | `idx_jobs_sweeper` | `get_active_for_sweeper` ordered by stalest `updated_at ASC` |
| `jobs` | `idx_jobs_fingerprint`, `idx_jobs_url` | `MULTI-INDEX OR` deduplication lookup in `upsert` |
| `jobs` | `idx_jobs_pub_date`, `idx_jobs_location_tier`, `idx_jobs_eval_llm`, `idx_jobs_pipeline` | Filter, backfill, and KPI support |
| `llm_evaluation_cache` | `PRIMARY KEY (description_hash, evaluator, model_name)` | Exact cache lookup and upsert |
| `llm_evaluation_cache` | `idx_llm_cache_created_at`, `idx_llm_cache_evaluator_model` | Age-based `prune` and model-scoped `invalidate` |

## 5. Caching Key Invariants & Dual-Layer Deduplication

### Deterministic Hashing Keys

| Artifact / Key | Formula (`ats_platform/core/text_cleaner.py`) | Invariant |
| :--- | :--- | :--- |
| Primary Job ID (`generate_job_id`) | `SHA-256(normalize_url(url) or fingerprint_hash)[:12]` | Stripping tracking params (`utm_*`, `fbclid`, `gclid`, `gh_src`, `lever-source`, `ashby_jid`) and trailing slashes keeps IDs invariant across reposts with tracking tags. |
| Cross-Board Fingerprint (`compute_job_fingerprint`) | `SHA-256(f"{norm_company}|{core_title}|{location_tier}")[:24]` | Strips legal suffixes (`lda`, `s.a.`, `inc`, `ltd`, `gmbh`, `ag`, etc.) and title noise (`m/f`, `remote`, `hybrid`, city names), then buckets geography into 7 coarse tiers (`PT_NORTH`, `PT_DISTANT`, `PT_REMOTE`, `EU_REMOTE`, `EUROPE`, `GLOBAL_REMOTE`, `EXTRA_EUROPE`). |
| LLM Cache Key (`compute_description_hash`) | `SHA-256(f"{norm_title}|{norm_company}|{norm_cleaned_desc}")` (64 hex chars) | Lowercases, strips diacritics (NFKD), decomposes HTML, and removes EEO/legal footer boilerplate so cosmetic formatting differences still hit cache while role/company/requirement changes invalidate automatically. |

### `llm_evaluation_cache` Invariants

Managed by `EvaluationCacheRepository` (`ats_platform/core/repositories/cache_repo.py`) and consumed by `get_or_compute_cached_extraction` (`ats_platform/ai/scoring_engine.py`):

1. **Composite Primary Key Isolation**: `(description_hash, evaluator, model_name)` guarantees that Ollama (`ollama`, e.g., `qwen2.5:7b`) and Gemini (`gemini`, e.g., `gemini-2.5-flash`) cache entries never collide, and upgrading `OLLAMA_MODEL` or `GEMINI_MODEL` yields clean cache misses without flushing older entries.
2. **Facts Only, Never Scores**: The table stores serialized `LLMJobExtraction` JSON (`sort_keys=True`). Changes to candidate skills, domain penalties, or scoring weights take effect immediately on re-scoring without re-calling any LLM.
3. **Self-Healing Deserialization**: Both `EvaluationCacheRepository.get` (JSON syntax/type check) and `get_or_compute_cached_extraction` (Pydantic `ValidationError` catch) treat corrupt entries as cache misses and overwrite them on recomputation.
4. **Explicit Lifecycle Controls**: Operators can bypass cache (`force=True`), delete selectively (`invalidate`), enforce retention (`prune(max_age_days=30, max_entries=...)`), or wipe (`clear_all`).
5. **Preserve Existing Rich State on Re-Scrape**: `JobsRepository.upsert` merges `sources` arrays, keeps the longest `description`, retains existing LLM evaluations when a re-scrape supplies heuristic-only scores, and refuses to downgrade protected stages (`SENT`, `INTERVIEW`, `OFFER`, and `READY_TO_APPLY` from `TODO`/`QUARANTINE`).

### In-Memory Process Caches

- `clean_html_description`: `@functools.lru_cache(maxsize=2048)`
- `_extract_language_requirement_sections`: `@functools.lru_cache(maxsize=2048)`
- `_load_north_portugal_locations_cached`: `@functools.lru_cache(maxsize=8)` keyed by `(path_str, mtime_ns)` so runtime edits to the criteria JSON invalidate automatically.
- `get_cached_ollama_status`: Thread-safe monotonic-clock TTL cache (`ttl_seconds=10.0`) keeping `GET /api/status` responsive even when Ollama is offline.

## 6. Failure-Mode Degradation Paths

| Failure Mode | Detection Point | Degradation Behavior | Operator / API Impact |
| :--- | :--- | :--- | :--- |
| **Ollama daemon down or model not pulled** | `check_ollama_model_ready` (`ats_platform/ai/ollama_evaluator.py`) | In `evaluate_job_hybrid`, exceptions are caught, logged, and appended to `fallback_reason` (`ollama_fallback: ...`). Evaluation proceeds with `local_extraction=None` using deterministic heuristics (`ceiling=78`, `evaluated_by_llm=False`). In `revaluate_job`, falls back to `compute_semantic_match` + `apply_evaluation_to_job`. | Single-job evaluation succeeds with degraded score cap (`<= 78`). Batch worker `evaluate_local` fails fast with `WorkerStatus.ERROR` without mutating pending rows; CLI `evaluate --engine ollama` exits with code `1`. |
| **Gemini HTTP 429 / 5xx / timeout / missing key** | `get_gemini_session` Retry adapter + `evaluate_job_hybrid` (`ats_platform/ai/gemini_evaluator.py`, `ats_platform/ai/scoring_engine.py`) | `urllib3.util.retry.Retry(total=3, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=frozenset({"POST"}), respect_retry_after_header=True)`. After retry exhaustion or timeout, `evaluate_job_hybrid` preserves the Layer 2 Ollama/deterministic result (`layer_reached=2`, `gemini_fallback: ...`). Missing/placeholder keys skip Layer 3 immediately (`gemini_api_key_missing`). Optional `fetch_company_context_with_grounding` degrades independently to `""`. `generate_interview_prep` falls back to a deterministic Markdown dossier. | Single-job hybrid evaluation never loses Layer 2 work. In batch worker `evaluate_cloud`, HTTP `401`/`403`/`404` aborts immediately as fatal (`WorkerStatus.ERROR`); transient errors increment `stats["errors"]` and continue remaining jobs. |
| **SentenceTransformer unavailable offline** | `SemanticMatcher._ensure_model` (`ats_platform/ai/semantic_matcher.py`) | Loads with `local_files_only=True` by default; on missing weights or `encode()` crash, transparently switches to `_lexical_cosine` bag-of-tokens scoring paired with heuristic `classify_role_archetype`. | Pipeline remains 100% functional offline and in CI with zero network downloads. |
| **Tectonic binary missing or PDF exceeds 1 page** | `_find_tectonic_binary`, `_compile_tex_to_pdf`, `_compile_with_one_page_guarantee` (`ats_platform/latex/generator.py`) | Checks `TECTONIC_BIN_PATH` then `shutil.which("tectonic")`. If absent, raises `FileNotFoundError`. If Tectonic exits non-zero, returns no PDF, or still produces `> 1` page after maximum compaction (`compact_level=2` CV / `1` CL), raises `RuntimeError`. | `POST /api/job/{job_id}/generate_application` maps `FileNotFoundError` to `HTTP 400` and compilation/overflow errors to `HTTP 500` without overwriting `cv_path`. `ats_platform/audit.py` skips compilation gracefully when Tectonic is absent and still certifies `.tex` rendering. |
| **Scraper HTTP errors, timeouts, or short HTML** | `ats_boards.py`, `collector.py`, `resilient_extractor.py`, `expired_sweeper.py` | Each board fetcher catches `(requests.RequestException, ValueError)` and returns `[]`. `run_collection_cycle` isolates per-future failures inside `ThreadPoolExecutor(max_workers=6)`. Descriptions `< 180` characters set `incomplete_description=True`, routing the record to `PipelineStage.QUARANTINE`. In `expired_sweeper._probe_job_url`, network errors/timeouts fail open (`is_expired=False`) to avoid false archival; only HTTP `404`/`410` or `_CLOSED_POSTING_RE` signals archive the row, and `SENT`/`INTERVIEW`/`OFFER` are always protected. | Partial upstream outages never abort a collection or sweep cycle; incomplete postings wait safely in `QUARANTINE` for manual or automated `reextract`. |

## 7. Architecture Decision Records (ADR-001 to ADR-005)

### ADR-001: Three-Layer Hybrid Cost Funnel and Deterministic Scoring Separation
- **Context**: Running cloud LLMs on every scraped posting wastes API quota on ineligible senior, non-IT, or foreign-language roles, and asking LLMs for numeric scores introduces hallucinated drift and prompt-injection exposure.
- **Decision**: Route every job through Layer 1 deterministic regex gates (`ats_platform/domain/rules.py`), Layer 2 cached local semantic + Ollama extraction (`ats_platform/ai/ollama_evaluator.py`), and Layer 3 cached Gemini extraction only when `compatibility_score >= get_gemini_min_local_score()` (default `70`) and an API key is configured (`ats_platform/ai/gemini_evaluator.py`). Enforce `LLMJobExtraction` with zero score fields; compute scores solely in Python (`ats_platform/ai/scoring_engine.py`).
- **Trade-offs**: Higher pipeline orchestration complexity than a single cloud prompt; in return, near-zero cloud cost, reproducible scores, offline operability, and strong prompt-injection blast-radius containment.

### ADR-002: Local-First Monolith (FastAPI + SQLite WAL/FTS5 + SSE) vs. Cloud Microservices
- **Context**: The platform serves a single operator managing personal job-search PII on a workstation, with no requirement for multi-tenant horizontal scaling or managed cloud infrastructure (`SPEC.md`).
- **Decision**: Ship a single Python 3.12 process running FastAPI, in-process background daemon threads (`WorkerManager`), `SSEBroadcaster`, and embedded SQLite in WAL mode with FTS5 (`ats_platform/core/repositories/connection.py`, `ats_platform/api/server.py`).
- **Trade-offs**: Single-host write throughput and no distributed worker queue; in return, zero hosting cost, zero external database operations, trivial fresh-clone startup, and complete local residency of personal data.

### ADR-003: Parameterized LaTeX Templates and 1-Page Tectonic Loop vs. Free-Text Generative CVs
- **Context**: Generative LLMs routinely fabricate candidate skills, break page budgets, and corrupt formatting across ATS parsers.
- **Decision**: Restrict LLMs to short cover-letter narrative slots (`cover_letter_company_hook`, `cover_letter_technical_bridge`). Render CVs exclusively from verified profile data in `templates/cv_template.tex` using deterministic archetype selection and whitelist skill ordering (`ats_platform/latex/generator.py`), compiling via Tectonic with `pypdf` 1-page verification and progressive spacing compaction.
- **Trade-offs**: Requires a local Tectonic binary for PDF compilation and constrains CV layout customization; in return, zero skill hallucination and guaranteed ATS-friendly 1-page output.

### ADR-004: Dual-Layer Cross-Board Deduplication and Protected Lifecycle State Machine
- **Context**: Identical openings appear simultaneously across LinkedIn, Indeed, Greenhouse, Lever, and Ashby with tracking parameters and minor company/title variations. Naive re-scrapes risk overwriting human notes, AI scores, or submitted applications.
- **Decision**: Combine canonical URL primary keys (`generate_job_id`) with semantic SHA-256 fingerprints (`compute_job_fingerprint` + `compute_location_tier`) inside `JobsRepository.upsert`, and enforce invariant transitions inside `JobRecord.resolve_lifecycle_state()` (`ats_platform/core/schemas.py`) so `SENT`, `INTERVIEW`, and `OFFER` records remain `APPROVED` and unarchived across re-scrapes, re-evaluations, and expired-listing sweeps.
- **Trade-offs**: Coarse `location_tier` bucketing could occasionally merge two distinct roles sharing the exact same normalized title and company in one tier; in return, drastically cleaner feeds and zero accidental loss of submitted application history.

### ADR-005: Offline Deterministic Test Guards and Protected-Path CI Auto-Merge
- **Context**: Autonomous coding agents iterate rapidly via Pull Requests, which increases risk of accidental live HTTP calls, local DB mutation, PII commits, or governance tampering.
- **Decision**: Block live HTTP, remote embeddings, and live DB access at import/fixture time in `tests/conftest.py`; enforce three parallel GitHub Actions gates (`quality-and-tests`, `security-and-privacy`, `protected-paths-guard`) in `.github/workflows/ci.yml`; allow squash auto-merge only when all gates pass, while requiring an explicit `human-approved` label for `.github/workflows/`, `.gitignore`, `AGENTS.md`, or `SPEC.md`.
- **Trade-offs**: Slightly slower CI setup (CPU-only PyTorch wheel) and strict mocking boilerplate for new external integrations; in return, fast, free, deterministic CI with hard privacy and governance boundaries.
