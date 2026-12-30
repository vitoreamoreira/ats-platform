from __future__ import annotations

import argparse
import sys

import uvicorn

from ats_platform.ai.gemini_evaluator import evaluate_job_with_gemini
from ats_platform.ai.ollama_evaluator import check_ollama_model_ready, evaluate_job_with_ollama
from ats_platform.ai.scoring_engine import apply_evaluation_to_job, evaluate_job_hybrid
from ats_platform.ai.semantic_matcher import compute_semantic_match
from ats_platform.core.config import (
    ATS_HOST,
    ATS_PORT,
    LEGACY_DB_PATH,
    ensure_runtime_directories,
    get_logger,
    load_candidate_profile,
    load_evaluation_criteria,
)
from ats_platform.core.db import DatabaseManager, migrate_legacy_sqlite_db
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
                ).job
            elif args.engine == "gemini":
                updated = evaluate_job_with_gemini(job, profile, criteria, db=db, force=False)
            elif args.engine == "ollama":
                updated = evaluate_job_with_ollama(job, profile, criteria, db=db, force=False)
            else:
                sim, _ = compute_semantic_match(job.title, job.description)
                updated = apply_evaluation_to_job(job, profile, criteria, semantic_similarity=sim)
            db.upsert_job(updated, deduplicate=False)
        except Exception as exc:
            logger.warning("Evaluation error for %s: %s", job.id, exc)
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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
