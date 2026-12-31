from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

import uvicorn
from pydantic import BaseModel, ValidationError

import ats_platform.core.config as ats_config
from ats_platform.ai.gemini_evaluator import (
    clear_last_gemini_usage,
    consume_last_gemini_usage,
    evaluate_job_with_gemini,
)
from ats_platform.ai.ollama_evaluator import check_ollama_model_ready, evaluate_job_with_ollama
from ats_platform.ai.scoring_engine import (
    GeminiRunBudget,
    apply_evaluation_to_job,
    evaluate_job_hybrid,
    get_valid_cached_extraction,
)
from ats_platform.ai.semantic_matcher import compute_semantic_match
from ats_platform.core.config import (
    ATS_HOST,
    ATS_PORT,
    GEMINI_MODEL,
    LEGACY_DB_PATH,
    ensure_runtime_directories,
    get_logger,
    load_candidate_profile,
    load_evaluation_criteria,
)
from ats_platform.core.db import DatabaseManager, migrate_legacy_sqlite_db
from ats_platform.core.schemas import CandidateProfileConfig, EvaluationCriteriaConfig
from ats_platform.scrapers.collector import run_collection_cycle
from ats_platform.scrapers.expired_sweeper import run_expired_sweeper

logger = get_logger("ats_platform.cli")


def cmd_serve(args: argparse.Namespace) -> int:
    ensure_runtime_directories()
    uvicorn.run(
        "ats_platform.api.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    db = DatabaseManager()
    stats = run_collection_cycle(db, include_jobspy=not args.no_jobspy, demo_mode=args.demo)
    logger.info("Collection summary: %s", stats)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    db = DatabaseManager()
    profile = load_candidate_profile(demo_mode=args.demo)
    criteria = load_evaluation_criteria(demo_mode=args.demo)
    pending = db.get_jobs_pending_ai(limit=args.limit)
    logger.info("Evaluating %d pending jobs using engine=%s...", len(pending), args.engine)

    if args.engine == "ollama":
        daemon_ok, model_ok = check_ollama_model_ready()
        if not daemon_ok:
            logger.error("Local Ollama daemon is unreachable at configured OLLAMA_HOST.")
            return 1
        if not model_ok:
            logger.error(
                "Configured Ollama model is not installed locally. Run 'ollama pull <model>'."
            )
            return 1

    budget = GeminiRunBudget.from_criteria(criteria)
    for job in pending:
        try:
            if args.engine == "hybrid":
                updated = evaluate_job_hybrid(
                    job,
                    profile,
                    criteria,
                    db=db,
                    force=False,
                    allow_ollama=True,
                    allow_gemini=True,
                    gemini_budget=budget,
                ).job
            elif args.engine == "gemini":
                cached_cloud = get_valid_cached_extraction(db, job, "gemini", GEMINI_MODEL)
                if cached_cloud is not None:
                    updated = evaluate_job_with_gemini(job, profile, criteria, db=db, force=False)
                    budget.record_cache_hit()
                elif budget.try_acquire():
                    clear_last_gemini_usage()
                    updated = evaluate_job_with_gemini(job, profile, criteria, db=db, force=False)
                    budget.record_usage(consume_last_gemini_usage())
                else:
                    logger.warning(
                        "Gemini per-run budget cap reached; falling back to Layer 2 local evaluation | "
                        "job_id=%s calls_made=%d max_calls=%d",
                        job.id,
                        budget.calls_made,
                        budget.max_calls,
                    )
                    updated = evaluate_job_hybrid(
                        job,
                        profile,
                        criteria,
                        db=db,
                        force=False,
                        allow_ollama=True,
                        allow_gemini=False,
                    ).job
            elif args.engine == "ollama":
                updated = evaluate_job_with_ollama(job, profile, criteria, db=db, force=False)
            else:
                sim, _ = compute_semantic_match(job.title, job.description)
                updated = apply_evaluation_to_job(job, profile, criteria, semantic_similarity=sim)
            db.upsert_job(updated, deduplicate=False)
        except Exception as exc:
            logger.warning("Evaluation error for %s: %s", job.id, exc)
    if args.engine in ("hybrid", "gemini"):
        logger.info(
            "Evaluation Gemini telemetry | calls=%d/%d cache_hits=%d fallbacks=%d "
            "prompt_tokens=%d candidates_tokens=%d total_tokens=%d",
            budget.calls_made,
            budget.max_calls,
            budget.cache_hits,
            budget.fallback_count,
            budget.prompt_tokens,
            budget.candidates_tokens,
            budget.total_tokens,
        )
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    db = DatabaseManager()
    stats = run_expired_sweeper(db, limit=args.limit)
    logger.info("Sweeper summary: %s", stats)
    return 0


def cmd_migrate(args: argparse.Namespace) -> int:
    stats = migrate_legacy_sqlite_db(legacy_db_path=args.legacy_db)
    logger.info("Migration completed: %s", stats)
    return 0


def cmd_recalibrate(args: argparse.Namespace) -> int:
    db = DatabaseManager()
    stats = db.recalibrate_all_job_scores(demo_mode=args.demo)
    logger.info("Recalibration completed: %s", stats)
    return 0


def cmd_dedup(args: argparse.Namespace) -> int:
    db = DatabaseManager()
    tiers_updated = db.backfill_location_tiers()
    removed = db.deduplicate_fingerprints()
    logger.info(
        "Maintenance completed: location_tiers_updated=%d, duplicates_merged=%d",
        tiers_updated,
        removed,
    )
    return 0


def _resolve_cli_db_path(raw_db_path: str | None) -> Path:
    return Path(raw_db_path) if raw_db_path else ats_config.DB_PATH


def _validate_config_file(
    label: str,
    primary_path: Path,
    fallback_path: Path,
    model_cls: type[BaseModel],
) -> tuple[str, str]:
    """Validate a JSON config file with Pydantic without mutating any file on disk."""
    if primary_path.is_file():
        target = primary_path
        is_fallback = False
    elif fallback_path.is_file():
        target = fallback_path
        is_fallback = True
    else:
        return (
            "FAIL",
            f"{label}: missing (checked '{primary_path.name}' and '{fallback_path.name}')",
        )

    try:
        parsed: Any = json.loads(target.read_text(encoding="utf-8"))
        model_cls.model_validate(parsed)
    except (OSError, ValueError, ValidationError) as exc:
        detail = str(exc).splitlines()[0][:160]
        return "FAIL", f"{label}: invalid '{target.name}' ({detail})"

    if is_fallback:
        return "WARN", f"{label}: '{primary_path.name}' absent; demo fallback '{target.name}' valid"
    return "PASS", f"{label}: '{target.name}' valid"


def _check_sqlite_read_only(db_path: Path) -> tuple[str, str]:
    """Inspect SQLite integrity strictly read-only without creating missing DB files."""
    if not db_path.is_file():
        return "WARN", f"SQLite DB: not found at '{db_path.name}' (skipped gracefully)"
    ro_uri = f"{db_path.resolve().as_uri()}?mode=ro"
    try:
        with contextlib.closing(sqlite3.connect(ro_uri, uri=True, timeout=5.0)) as conn:
            rows = conn.execute("PRAGMA quick_check;").fetchall()
    except (sqlite3.DatabaseError, OSError, ValueError) as exc:
        detail = str(exc).splitlines()[0][:160]
        return "FAIL", f"SQLite DB: quick_check error ({detail})"

    if len(rows) == 1 and str(rows[0][0]).strip().lower() == "ok":
        return "PASS", f"SQLite DB: '{db_path.name}' quick_check=ok"
    summary = ", ".join(str(r[0]) for r in rows[:3]) or "empty result"
    return "FAIL", f"SQLite DB: quick_check failed ({summary})"


def cmd_doctor(args: argparse.Namespace) -> int:
    results: list[tuple[str, str]] = []

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if (sys.version_info.major, sys.version_info.minor) >= (3, 12):
        results.append(("PASS", f"Python version: {py_ver}"))
    else:
        results.append(("FAIL", f"Python version: {py_ver} (requires >= 3.12)"))

    results.append(
        _validate_config_file(
            "Candidate profile",
            ats_config.CANDIDATE_PROFILE_PATH,
            ats_config.CANDIDATE_PROFILE_EXAMPLE_PATH,
            CandidateProfileConfig,
        )
    )
    results.append(
        _validate_config_file(
            "Evaluation criteria",
            ats_config.EVALUATION_CRITERIA_PATH,
            ats_config.EVALUATION_CRITERIA_EXAMPLE_PATH,
            EvaluationCriteriaConfig,
        )
    )

    results.append(_check_sqlite_read_only(_resolve_cli_db_path(args.db_path)))

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key and api_key != "your_gemini_api_key_here":
        results.append(("PASS", "GEMINI_API_KEY: configured (value redacted)"))
    else:
        results.append(("WARN", "GEMINI_API_KEY: not set (Layer 3 cloud evaluation disabled)"))

    tectonic_path = shutil.which("tectonic")
    if tectonic_path or ats_config.TECTONIC_BIN_PATH.is_file():
        results.append(("PASS", "tectonic binary: available"))
    else:
        results.append(("WARN", "tectonic binary: not found on PATH (PDF compilation disabled)"))

    if args.offline:
        results.append(("WARN", "Ollama reachability: skipped (--offline)"))
    else:
        daemon_ok, model_ok = check_ollama_model_ready(model=ats_config.OLLAMA_MODEL, timeout=1.5)
        if daemon_ok and model_ok:
            results.append(("PASS", f"Ollama reachability: ready ({ats_config.OLLAMA_MODEL})"))
        elif daemon_ok:
            results.append(
                (
                    "WARN",
                    f"Ollama reachability: daemon online, model '{ats_config.OLLAMA_MODEL}' missing",
                )
            )
        else:
            results.append(("WARN", "Ollama reachability: unreachable at configured OLLAMA_HOST"))

    passed = 0
    warnings = 0
    failed = 0
    for status, message in results:
        print(f"[{status}] {message}")
        if status == "PASS":
            passed += 1
        elif status == "WARN":
            warnings += 1
        else:
            failed += 1

    print(f"Doctor summary: {passed} passed, {warnings} warnings, {failed} failed")
    return 1 if failed > 0 else 0


def cmd_cache_stats(args: argparse.Namespace) -> int:
    db_path = _resolve_cli_db_path(args.db_path)
    if not db_path.is_file():
        print(f"LLM evaluation cache: DB not found at '{db_path.name}' (0 entries)")
        return 0

    db = DatabaseManager(db_path)
    stats = db.cache_repo.get_stats()
    print(f"LLM evaluation cache entries: {stats['total_entries']}")
    if not stats["breakdown"]:
        print("  (empty)")
        return 0
    for entry in stats["breakdown"]:
        print(f"  - {entry['evaluator']} / {entry['model_name']}: {entry['count']}")
    return 0


def cmd_cache_prune(args: argparse.Namespace) -> int:
    if args.days is not None and args.days < 0:
        print("Error: --days must be >= 0.", file=sys.stderr)
        return 2
    if args.max_entries is not None and args.max_entries < 0:
        print("Error: --max-entries must be >= 0.", file=sys.stderr)
        return 2

    max_age_days: int | None
    if args.days is None and args.max_entries is None:
        max_age_days = 30
    else:
        max_age_days = args.days

    db_path = _resolve_cli_db_path(args.db_path)
    if not db_path.is_file():
        prefix = "[DRY-RUN] " if args.dry_run else ""
        print(f"{prefix}LLM evaluation cache: DB not found at '{db_path.name}' (0 entries)")
        return 0

    db = DatabaseManager(db_path)
    if args.dry_run:
        would_delete = db.cache_repo.count_prunable(
            max_age_days=max_age_days,
            max_entries=args.max_entries,
        )
        total = db.cache_repo.count()
        print(
            f"[DRY-RUN] Would prune {would_delete} entries from llm_evaluation_cache "
            f"(current={total}, days={max_age_days}, max_entries={args.max_entries})"
        )
        return 0

    deleted = db.cache_repo.prune(
        max_age_days=max_age_days,
        max_entries=args.max_entries,
    )
    remaining = db.cache_repo.count()
    print(
        f"Pruned {deleted} entries from llm_evaluation_cache "
        f"(remaining={remaining}, days={max_age_days}, max_entries={args.max_entries})"
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    from ats_platform.audit import run_full_audit

    ok = run_full_audit()
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ats-platform",
        description="Autonomous ATS Platform v2.0 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the FastAPI + SSE Control Center")
    p_serve.add_argument("--host", default=ATS_HOST)
    p_serve.add_argument("--port", type=int, default=ATS_PORT)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    p_collect = sub.add_parser("collect", help="Run multi-source job collection")
    p_collect.add_argument("--no-jobspy", action="store_true")
    p_collect.add_argument("--demo", action="store_true")
    p_collect.set_defaults(func=cmd_collect)

    p_eval = sub.add_parser("evaluate", help="Run AI evaluation on pending jobs")
    p_eval.add_argument(
        "--engine",
        choices=["hybrid", "ollama", "gemini", "deterministic"],
        default="ollama",
    )
    p_eval.add_argument("--limit", type=int, default=25)
    p_eval.add_argument("--demo", action="store_true")
    p_eval.set_defaults(func=cmd_evaluate)

    p_sweep = sub.add_parser("sweep", help="Check active URLs for 404/410 expiration")
    p_sweep.add_argument("--limit", type=int, default=200)
    p_sweep.set_defaults(func=cmd_sweep)

    p_mig = sub.add_parser("migrate", help="Migrate legacy v1 SQLite database to v2")
    p_mig.add_argument("--legacy-db", default=str(LEGACY_DB_PATH))
    p_mig.set_defaults(func=cmd_migrate)

    p_recal = sub.add_parser(
        "recalibrate", help="Normalize publication dates and recalibrate all job scores"
    )
    p_recal.add_argument("--demo", action="store_true")
    p_recal.set_defaults(func=cmd_recalibrate)

    p_dedup = sub.add_parser(
        "dedup", help="Backfill location tiers and merge duplicate fingerprints"
    )
    p_dedup.set_defaults(func=cmd_dedup)

    p_audit = sub.add_parser("audit", help="Run the 4-subsystem certification audit suite")
    p_audit.set_defaults(func=cmd_audit)

    p_doctor = sub.add_parser("doctor", help="Run read-only environment readiness checks")
    p_doctor.add_argument(
        "--offline",
        action="store_true",
        help="Skip network reachability checks (Ollama)",
    )
    p_doctor.add_argument("--db-path", default=None, help="Override SQLite database path")
    p_doctor.set_defaults(func=cmd_doctor)

    p_cache_stats = sub.add_parser(
        "cache-stats", help="Show llm_evaluation_cache counts by (evaluator, model_name)"
    )
    p_cache_stats.add_argument("--db-path", default=None, help="Override SQLite database path")
    p_cache_stats.set_defaults(func=cmd_cache_stats)

    p_cache_prune = sub.add_parser(
        "cache-prune", help="Prune stale or overflow entries from llm_evaluation_cache"
    )
    p_cache_prune.add_argument(
        "--days",
        type=int,
        default=None,
        help="Delete entries older than N days (default: 30 when --max-entries is omitted)",
    )
    p_cache_prune.add_argument(
        "--max-entries",
        type=int,
        default=None,
        help="Keep at most M newest entries after age pruning",
    )
    p_cache_prune.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview how many entries would be deleted without modifying the database",
    )
    p_cache_prune.add_argument("--db-path", default=None, help="Override SQLite database path")
    p_cache_prune.set_defaults(func=cmd_cache_prune)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
