from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from ats_platform.ai.scoring_engine import apply_evaluation_to_job
from ats_platform.ai.semantic_matcher import compute_semantic_match, compute_semantic_match_batch
from ats_platform.core.config import (
    LINKS_FILE_PATH,
    get_logger,
    load_candidate_profile,
    load_evaluation_criteria,
)
from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import JobRecord, WorkModality
from ats_platform.core.text_cleaner import (
    clean_description_boilerplate,
    compute_job_fingerprint,
    generate_job_id,
    normalize_url,
)
from ats_platform.scrapers.ats_boards import (
    DEFAULT_ASHBY_BOARDS,
    DEFAULT_GREENHOUSE_BOARDS,
    DEFAULT_LEVER_BOARDS,
    fetch_ashby_board,
    fetch_greenhouse_board,
    fetch_lever_board,
)
from ats_platform.scrapers.resilient_extractor import extract_job_details_from_url

logger = get_logger("ats_platform.collector")

DEFAULT_JOBSPY_QUERIES: tuple[tuple[str, str, str, str], ...] = (
    ("Junior Software Engineer", "Porto, Portugal", "Portugal", "Portugal"),
    ("Graduate Software Developer", "Portugal", "Portugal", "Portugal"),
    (".NET Junior Developer", "Portugal", "Portugal", "Portugal"),
    ("Junior Python AI Engineer", "Europe", "Europe", "Germany"),
    ("Junior Software Engineer", "Switzerland", "Switzerland", "Switzerland"),
)


def _safe_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    text = str(val).strip()
    if text.lower() in ("nan", "none", "nat"):
        return default
    return text


def collect_manual_links(
    db: DatabaseManager,
    profile: dict[str, Any],
    criteria: dict[str, Any],
) -> tuple[int, int]:
    """Process any pending URLs queued in `links_to_process.txt`."""
    if not LINKS_FILE_PATH.is_file():
        return 0, 0

    lines = LINKS_FILE_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
    comment_lines: list[str] = []
    urls: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            comment_lines.append(line)
        elif stripped.startswith("http"):
            urls.append(stripped)

    if not urls:
        return 0, 0

    inserted = 0
    processed = 0
    for raw_url in urls:
        processed += 1
        norm_url = normalize_url(raw_url) or raw_url
        try:
            title, company, desc = extract_job_details_from_url(norm_url)
        except Exception as exc:
            logger.warning("Manual URL extraction failed for %s: %s", norm_url, exc)
            title, company, desc = "Manual Imported Role", "Unknown Company", ""

        fp = compute_job_fingerprint(
            company or "Unknown Company", title or "Manual Role", "Portugal", "Remote"
        )
        job = JobRecord(
            id=generate_job_id(norm_url, fp),
            fingerprint_hash=fp,
            title=title or "Manual Imported Role",
            company=company or "Unknown Company",
            location="Remote",
            country="Portugal",
            url=norm_url,
            source="Manual Queue",
            sources=["Manual Queue"],
            description=desc,
            incomplete_description=len(desc.strip()) < 180,
        )
        sim, _ = compute_semantic_match(job.title, job.description)
        evaluated = apply_evaluation_to_job(job, profile, criteria, semantic_similarity=sim)
        _, is_new = db.upsert_job(evaluated, deduplicate=True)
        if is_new:
            inserted += 1

    # Retain header comments and clear processed URLs
    LINKS_FILE_PATH.write_text("\n".join(comment_lines) + "\n", encoding="utf-8")
    return processed, inserted


def _collect_jobspy_batch(
    search_term: str,
    location: str,
    country_label: str,
    country_indeed: str = "Portugal",
    results_wanted: int = 15,
) -> list[JobRecord]:
    try:
        from jobspy import scrape_jobs
    except Exception:
        return []

    records: list[JobRecord] = []
    try:
        df = scrape_jobs(
            site_name=["linkedin", "indeed"],
            search_term=search_term,
            location=location,
            results_wanted=results_wanted,
            hours_old=72,
            country_indeed=country_indeed,
        )
        if df is None or df.empty:
            return []
        for _, row in df.iterrows():
            title = _safe_str(row.get("title"))
            url = normalize_url(_safe_str(row.get("job_url")))
            if not title or not url:
                continue
            company = _safe_str(row.get("company"), "Unknown Company")
            loc = _safe_str(row.get("location"), location)
            desc = clean_description_boilerplate(_safe_str(row.get("description")))
            source_site = _safe_str(row.get("site"), "JobSpy").title()
            is_remote = bool(row.get("is_remote")) if row.get("is_remote") is not None else False
            mod = WorkModality.REMOTE if is_remote else WorkModality.UNKNOWN
            fp = compute_job_fingerprint(company, title, country_label, loc)
            records.append(
                JobRecord(
                    id=generate_job_id(url, fp),
                    fingerprint_hash=fp,
                    title=title,
                    company=company,
                    location=loc,
                    country=country_label,
                    url=url,
                    source=source_site,
                    sources=[source_site],
                    work_modality=mod,
                    description=desc,
                    incomplete_description=len(desc.strip()) < 180,
                )
            )
    except Exception as exc:
        logger.debug("JobSpy query '%s' (%s) skipped: %s", search_term, location, exc)
    return records


def run_collection_cycle(
    db: DatabaseManager,
    include_jobspy: bool = True,
    demo_mode: bool = False,
    should_cancel: Callable[[], bool] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, int]:
    """Run full multi-source collection, deterministic triage, and deduplicated upsert."""
    profile = load_candidate_profile(demo_mode=demo_mode)
    criteria = load_evaluation_criteria(demo_mode=demo_mode)

    stats = {
        "manual_processed": 0,
        "collected_raw": 0,
        "inserted_new": 0,
        "merged_duplicates": 0,
        "approved": 0,
        "rejected": 0,
    }

    manual_proc, manual_ins = collect_manual_links(db, profile, criteria)
    stats["manual_processed"] = manual_proc
    stats["inserted_new"] += manual_ins

    board_tasks: list[tuple[str, Callable[[str], list[JobRecord]], str]] = [
        *[(f"Greenhouse:{s}", fetch_greenhouse_board, s) for s in DEFAULT_GREENHOUSE_BOARDS],
        *[(f"Lever:{s}", fetch_lever_board, s) for s in DEFAULT_LEVER_BOARDS],
        *[(f"Ashby:{s}", fetch_ashby_board, s) for s in DEFAULT_ASHBY_BOARDS],
    ]

    total_steps = len(board_tasks) + (len(DEFAULT_JOBSPY_QUERIES) if include_jobspy else 0)
    step = 0

    def _ingest_batch(batch: list[JobRecord]) -> None:
        if not batch:
            return
        if should_cancel and should_cancel():
            return
        sim_results = compute_semantic_match_batch(
            [(j.title, j.description) for j in batch],
            use_embeddings=True,
        )
        for raw_job, (sim, _) in zip(batch, sim_results, strict=True):
            if should_cancel and should_cancel():
                break
            stats["collected_raw"] += 1
            evaluated = apply_evaluation_to_job(raw_job, profile, criteria, semantic_similarity=sim)
            persisted, is_new = db.upsert_job(evaluated, deduplicate=True)
            if is_new:
                stats["inserted_new"] += 1
            else:
                stats["merged_duplicates"] += 1
            if persisted.status.value == "APPROVED":
                stats["approved"] += 1
            elif persisted.status.value == "REJECTED":
                stats["rejected"] += 1

    with ThreadPoolExecutor(max_workers=6) as pool:
        future_map = {pool.submit(fn, slug): label for label, fn, slug in board_tasks}
        for future in as_completed(future_map):
            if should_cancel and should_cancel():
                for pending_future in future_map:
                    pending_future.cancel()
                break
            label = future_map[future]
            step += 1
            try:
                batch = future.result()
            except Exception as exc:
                logger.debug("ATS board '%s' failed: %s", label, exc)
                batch = []
            _ingest_batch(batch)
            if on_progress:
                on_progress(
                    {
                        "step": step,
                        "total_steps": total_steps,
                        "source": label,
                        "inserted_new": stats["inserted_new"],
                        "merged_duplicates": stats["merged_duplicates"],
                    }
                )

    if include_jobspy:
        for term, loc, country_lbl, indeed_country in DEFAULT_JOBSPY_QUERIES:
            if should_cancel and should_cancel():
                break
            step += 1
            batch = _collect_jobspy_batch(term, loc, country_lbl, country_indeed=indeed_country)
            _ingest_batch(batch)
            if on_progress:
                on_progress(
                    {
                        "step": step,
                        "total_steps": total_steps,
                        "source": f"JobSpy:{term}",
                        "inserted_new": stats["inserted_new"],
                        "merged_duplicates": stats["merged_duplicates"],
                    }
                )

    return stats
