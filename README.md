# Autonomous ATS Platform v2.0

A local-first recruitment intelligence system, 3-layer hybrid AI evaluation funnel, deterministic Python scoring engine, and zero-hallucination 1-page LaTeX/Tectonic application generator built with Python 3.12+, FastAPI, Pydantic v2, SQLite (WAL + FTS5), and Server-Sent Events (SSE).

## Value Proposition

High-volume job search across disparate ATS endpoints creates cross-board duplicates, inconsistent eligibility filtering, costly LLM token waste, and fragile manual CV tailoring. Autonomous ATS Platform v2.0 separates **LLM structured fact extraction** from **deterministic Python knockout gates and scoring**, persists deduplicated records locally in SQLite, and compiles strictly grounded 1-page CVs and cover letters from a verified candidate profile JSON without leaking PII into Git or cloud services by default.

## System Architecture

```mermaid
flowchart LR
    subgraph Sources["Ingestion Sources"]
        ATS["ATS Boards (Greenhouse, Lever, Ashby, Workable)"]
        JS["JobSpy (LinkedIn / Indeed)"]
        MQ["Manual URL Queue (links_to_process.txt)"]
    end

    subgraph Guard["Collection & Hardening"]
        SSRF["SSRF Guard & Normalizer (IPv4/IPv6/Redirect/Size Caps)"]
    end

    subgraph Storage["Local Persistence"]
        DB["SQLite WAL + FTS5 (Dual-Layer Dedup & LLM Cache)"]
    end

    subgraph Funnel["3-Layer Hybrid AI Funnel"]
        L1["Layer 1: Deterministic Domain Gates (Geo, Lang, Seniority, Stack)"]
        L2["Layer 2: Semantic MiniLM + Local Ollama (qwen2.5:7b)"]
        L3["Layer 3: Cloud Gemini (Structured Outputs + Optional Search Grounding)"]
        SCORE["Deterministic Python Scoring (92-pt LLM / 78-pt Heuristic Cap)"]
    end

    subgraph Docs["Document Engine"]
        TEX["Parameterized LaTeX + Tectonic (1-Page PDF Guarantee)"]
    end

    subgraph UI["Control Center"]
        API["FastAPI + SSE Workers (Localhost Origin/Host Lockdown)"]
        WEB["Vanilla ES6 Web UI (textContent-only DOM, Zero Frameworks)"]
    end

    ATS --> SSRF
    JS --> SSRF
    MQ --> SSRF
    SSRF --> DB
    DB --> L1
    L1 -->|"Pass"| L2
    L2 -->|"Score >= Threshold + API Key"| L3
    L2 -->|"Below Threshold / Offline Fallback"| SCORE
    L3 --> SCORE
    SCORE --> DB
    DB --> TEX
    DB --> API
    TEX --> API
    API --> WEB
```

## 3-Layer Hybrid AI Funnel & Deterministic Scoring

Every ingested posting passes through a cost-aware, fail-safe funnel where LLMs extract structured facts (`LLMJobExtraction` at `temperature=0.0`) and Python computes all numeric scores and pass/fail decisions:

| Layer | Engine | Responsibility | Score Ceiling | Fallback / Cost Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1** | Precompiled Regex & Domain Rules | Hard knockout gates for 3-tier geography (North Portugal commuting zone, Portugal Remote, EU/EEA/CH/UK relocation, Global Remote), mandatory human languages, seniority thresholds, and excluded low-code/proprietary stacks. | Rejected (`<= 35`) / Heuristic (`<= 78`) | Zero LLM or network cost. Stops ineligible roles before inference. |
| **Layer 2** | Multilingual Embeddings + Local Ollama (`qwen2.5:7b`) | Computes cosine similarity via `sentence-transformers` and runs local structured JSON extraction cached in SQLite `llm_evaluation_cache` by `(description_hash, evaluator, model_name)`. | `92` (LLM-verified) / `78` (heuristic-only fallback) | Runs offline on local hardware. Degrades cleanly to deterministic heuristic scoring if Ollama is unreachable. |
| **Layer 3** | Google Gemini (`gemini-2.5-flash`) | Triggered only when a Layer 2-passing posting meets `gemini_min_local_score` (default `70`) and `GEMINI_API_KEY` is configured. Enforces OpenAPI 3.0 `responseSchema` structured output with optional isolated Google Search Grounding (`gemini_enable_search_grounding`). | `92` (LLM-verified) | Cached in SQLite to avoid repeat calls. Falls back gracefully to the Layer 2 result on API or quota errors. |

Scoring strictly applies `skill_whitelist` and `skill_equivalences` from the candidate profile, graduated missing-skill penalties, experience friction, and market competition adjustments so inflated scores cannot happen regardless of LLM wording.

## Privacy-by-Design & Security Hardening

- **Local-First Data Boundary**: Only `.example` templates are tracked in Git (`.env.example`, `config/candidate_profile.example.json`, `config/evaluation_criteria.example.json`). Personal profiles, `.env`, SQLite databases, generated PDFs, logs, and compiled binaries are strictly gitignored and enforced by CI.
- **Outbound SSRF Defenses (`resilient_extractor.py`, `ats_boards.py`)**:
  - Strict `http`/`https` scheme whitelist, credential/userinfo and backslash authority rejection, trailing-dot and obfuscated numeric IPv4 literal rejection (octal, hex, dword, shorthand).
  - Full IPv4/IPv6 global-address enforcement blocking private, loopback, link-local IMDS (`169.254.169.254`), CGNAT (`100.64.0.0/10`), multicast, unspecified, IPv4-mapped IPv6 (`::ffff:127.0.0.1`), NAT64, 6to4, Teredo, and IPv4-compatible ranges.
  - Multi-IP DNS validation (every resolved address must be public), per-hop redirect re-validation with `allow_redirects=False`, strict byte caps, and resilient JSON-LD/HTML parsing.
  - ATS board slug/shortcode validation and offline URL sanitization across Greenhouse, Lever, Ashby, and Workable collectors.
- **API & Worker Hardening (`server.py`, `workers.py`)**:
  - Exact localhost `Host` and `Origin` header validation rejecting subdomain spoofing, userinfo tricks, malformed ports, `Origin: null`, and duplicate headers with HTTP `403`.
  - Confined PDF downloads blocking `..` segments, symlinks, null bytes, UNC paths, Windows drive-relative paths, NTFS alternate data streams, reserved device names, and non-PDF extensions.
  - Structured JSON error handlers (`error`, `status_code`, `detail`) that strip tracebacks and redact absolute local filesystem paths.
  - Lock-guarded worker state machine with monotonic `run_id` fencing against stale thread updates, safe `CANCELLING` transitions, and exception-isolated SSE broadcasts.
- **LaTeX Injection & DOM XSS Defenses (`generator.py`, `web/app.js`)**:
  - Single-pass escaping of all LaTeX metacharacters, stripping of control/bidi Unicode characters, newline collapsing on untrusted fields, primitive neutralization (`\input`, `\include`, `\write18`, `\catcode`, `\openout`, etc.), `\href` URL sanitization, single-pass template token replacement, and confined output folder creation.
  - Zero `innerHTML` or HTML string interpolation in `web/app.js`; every table row, skill chip, analysis item, and modal field uses `createElement` + `textContent` with strict `http`/`https` external URL validation and live hybrid funnel layer badges (`L3 Cloud`, `L2 Local`, `L1 Rules`).

## Local Quickstart

1. **Create a virtual environment and install dependencies** (Python 3.12+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -e ".[dev]"
   ```
2. **Bootstrap local configuration from tracked templates**:
   ```powershell
   Copy-Item .env.example .env
   Copy-Item config/candidate_profile.example.json config/candidate_profile.json
   Copy-Item config/evaluation_criteria.example.json config/evaluation_criteria.json
   ```
   Edit `.env` to optionally configure `GEMINI_API_KEY`, `GEMINI_MIN_LOCAL_SCORE`, `GEMINI_ENABLE_SEARCH_GROUNDING`, `OLLAMA_HOST`, and `OLLAMA_MODEL`.
3. **Optional local tools**:
   - **Ollama (Layer 2 local inference)**: Install Ollama and run `ollama pull qwen2.5:7b`.
   - **Tectonic (1-page PDF compilation)**: Install `tectonic` on `PATH` or place `tectonic.exe` in `bin/`.
4. **Certify the installation offline**:
   ```bash
   python -m ats_platform.audit
   ```
5. **Launch the Control Center**:
   ```bash
   python cli.py serve
   ```
   Open `http://127.0.0.1:5050`.

## CLI Commands

```bash
python cli.py serve [--host 127.0.0.1] [--port 5050] [--reload]
python cli.py collect [--no-jobspy] [--demo]
python cli.py evaluate --engine {hybrid,ollama,gemini,deterministic} [--limit 25] [--demo]
python cli.py sweep [--limit 200]
python cli.py recalibrate [--demo]
python cli.py dedup
python cli.py migrate [--legacy-db path/to/legacy_ats.db]
python cli.py audit
```

## Repository Module Map

| Path | Responsibility |
| :--- | :--- |
| `ats_platform/core/` | Config & `.env` loader (`config.py`), SQLite WAL/FTS5/dedup/cache DAL (`db.py`), Pydantic v2 schemas & lifecycle state machine (`schemas.py`), text/date/fingerprint normalizers (`text_cleaner.py`). |
| `ats_platform/domain/` | Precompiled deterministic eligibility rules (`rules.py`) for geography, language, seniority, and excluded stacks. |
| `ats_platform/scrapers/` | ATS board collectors (`ats_boards.py`), orchestration (`collector.py`), expired-listing sweeper (`expired_sweeper.py`), SSRF-hardened extractor (`resilient_extractor.py`). |
| `ats_platform/ai/` | Multilingual embedding matcher (`semantic_matcher.py`), local Ollama extractor (`ollama_evaluator.py`), cloud Gemini extractor with optional Search Grounding (`gemini_evaluator.py`), hybrid funnel & deterministic scoring engine (`scoring_engine.py`). |
| `ats_platform/latex/` | Single-pass LaTeX escaping, primitive neutralization, archetype selection, whitelist skill ordering, and Tectonic 1-page PDF compiler (`generator.py`). |
| `ats_platform/api/` | FastAPI Control Center with localhost Origin/Host lockdown, confined PDF serving, structured error handlers (`server.py`), and thread-safe SSE worker orchestrator (`workers.py`). |
| `ats_platform/audit.py` | Isolated 4-subsystem self-certification suite (SQLite/FTS5/dedup, domain/scoring, LaTeX rendering, FastAPI/SSRF/web purity). |
| `web/` | Native HTML5/CSS3/ES6+ frontend (`index.html`, `app.js`, `styles.css`) using `textContent`-only DOM rendering and live funnel layer indicators. |
| `templates/` | Parameterized LaTeX templates (`cv_template.tex`, `cover_letter_template.tex`). |
| `config/` | Tracked anonymized templates (`candidate_profile.example.json`, `evaluation_criteria.example.json`). |
| `tests/` | Offline deterministic unit, integration, and adversarial security test suite (zero live HTTP, LLM, or Tectonic calls). |
| `cli.py` | Unified command-line entry point. |

## Verification & 3-Gate CI/CD Governance

Run all 5 verification gates locally before opening a Pull Request:

```bash
python -m ruff check ats_platform cli.py tests
python -m ruff format --check ats_platform cli.py tests
python -m pyright ats_platform cli.py
python -m pytest
python -m ats_platform.audit
```

Every Pull Request targeting `main` is validated by three independent GitHub Actions workflows in `.github/workflows/ci.yml`:

1. **`quality-and-tests`**: Installs dependencies on Python 3.12 (CPU-only PyTorch), bootstraps `.example` configs, and enforces `ruff check`, `ruff format --check`, `pyright`, `pytest`, and `python -m ats_platform.audit`.
2. **`security-and-privacy`**: Audits `git ls-files` to guarantee zero tracked `.env`, private profile JSONs, SQLite databases, generated PDFs, binaries, logs, or leaked API key/private key patterns.
3. **`protected-paths-guard`**: Blocks modifications to `.github/workflows/`, `.gitignore`, `AGENTS.md`, or `SPEC.md` unless the PR carries explicit human approval via the `human-approved` label.

## License

Released under the [MIT License](LICENSE).
