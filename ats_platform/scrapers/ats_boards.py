from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import requests

from ats_platform.core.config import get_logger
from ats_platform.core.schemas import JobRecord, WorkModality
from ats_platform.core.text_cleaner import (
    clean_description_boilerplate,
    compute_job_fingerprint,
    generate_job_id,
    normalize_publication_date,
)
from ats_platform.scrapers.resilient_extractor import get_thread_http_session

logger = get_logger("ats_platform.ats_boards")

# Curated European & Portugal-friendly tech companies with public ATS endpoints
DEFAULT_GREENHOUSE_BOARDS: tuple[str, ...] = (
    "farfetch",
    "feedzai",
    "talkdesk",
    "swordhealth",
    "remotecom",
    "cloudflare",
    "datadog",
    "gitlab",
    "stripe",
)

DEFAULT_LEVER_BOARDS: tuple[str, ...] = (
    "revolut",
    "factorial",
    "holidu",
    "personio",
    "n26",
)

DEFAULT_ASHBY_BOARDS: tuple[str, ...] = (
    "linear",
    "vercel",
    "supabase",
    "raycast",
    "posthog",
)

_TECH_TITLE_HINTS: tuple[str, ...] = (
    "software",
    "engineer",
    "developer",
    "backend",
    "full stack",
    "fullstack",
    "python",
    "c#",
    ".net",
    "data",
    "machine learning",
    "ai",
    "graduate",
    "junior",
    "intern",
    "trainee",
    "systems",
    "platform",
    "devops",
)


def _is_relevant_tech_title(title: str) -> bool:
    t = title.lower()
    return any(tok in t for tok in _TECH_TITLE_HINTS)


def _infer_country_from_location(location: str) -> str:
    loc = location.lower()
    if any(k in loc for k in ("portugal", "porto", "lisbon", "lisboa", "braga", "aveiro")):
        return "Portugal"
    if any(k in loc for k in ("switzerland", "zurich", "geneva", "basel", "zug")):
        return "Switzerland"
    if any(k in loc for k in ("germany", "berlin", "munich", "hamburg", "frankfurt")):
        return "Germany"
    if any(k in loc for k in ("netherlands", "amsterdam", "rotterdam")):
        return "Netherlands"
    if any(k in loc for k in ("ireland", "dublin")):
        return "Ireland"
    if any(k in loc for k in ("uk", "united kingdom", "london")):
        return "United Kingdom"
    if any(k in loc for k in ("spain", "madrid", "barcelona")):
        return "Spain"
    if any(k in loc for k in ("france", "paris")):
        return "France"
    if any(k in loc for k in ("europe", "emea")):
        return "Europe"
    return "Remote" if "remote" in loc else "Unknown"


def _epoch_ms_to_date_str(val: Any) -> str:
    try:
        ms = float(val)
        if ms > 1_000_000_000_000:
            ms /= 1000.0
        return datetime.fromtimestamp(ms, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


def fetch_greenhouse_board(slug: str, timeout: float = 10.0) -> list[JobRecord]:
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
    jobs: list[JobRecord] = []
    try:
        resp = get_thread_http_session().get(url, timeout=timeout)
        if resp.status_code != 200:
            return []
        data = resp.json()
        for item in data.get("jobs", []):
            title = str(item.get("title") or "").strip()
            if not title or not _is_relevant_tech_title(title):
                continue
            loc_obj = item.get("location") or {}
            location = str(loc_obj.get("name") or "Remote").strip()
            job_url = str(item.get("absolute_url") or "").strip()
            desc = clean_description_boilerplate(str(item.get("content") or ""))
            country = _infer_country_from_location(location)
            company = slug.replace("-", " ").title()
            fp = compute_job_fingerprint(company, title, country, location)
            mod = WorkModality.REMOTE if "remote" in location.lower() else WorkModality.UNKNOWN
            raw_pub = str(item.get("first_published") or item.get("updated_at") or "").strip()
            pub_date = normalize_publication_date(raw_pub)
            jobs.append(
                JobRecord(
                    id=generate_job_id(job_url, fp),
                    fingerprint_hash=fp,
                    title=title,
                    company=company,
                    location=location,
                    country=country,
                    url=job_url,
                    source="Greenhouse",
                    sources=["Greenhouse"],
                    work_modality=mod,
                    description=desc,
                    incomplete_description=len(desc) < 180,
                    publication_date=pub_date,
                )
            )
    except (requests.RequestException, ValueError) as exc:
        logger.debug("Greenhouse fetch skipped for %s: %s", slug, exc)
    return jobs


def fetch_lever_board(slug: str, timeout: float = 10.0) -> list[JobRecord]:
    url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
    jobs: list[JobRecord] = []
    try:
        resp = get_thread_http_session().get(url, timeout=timeout)
        if resp.status_code != 200:
            return []
        items = resp.json()
        if not isinstance(items, list):
            return []
        for item in items:
            title = str(item.get("text") or "").strip()
            if not title or not _is_relevant_tech_title(title):
                continue
            cats = item.get("categories") or {}
            location = str(cats.get("location") or "Remote").strip()
            job_url = str(item.get("hostedUrl") or "").strip()
            raw_desc = str(item.get("descriptionPlain") or item.get("description") or "")
            lists_text = "\n".join(
                f"{lst.get('text', '')}\n{lst.get('content', '')}"
                for lst in item.get("lists", [])
                if isinstance(lst, dict)
            )
            desc = clean_description_boilerplate(f"{raw_desc}\n{lists_text}")
            country = _infer_country_from_location(location)
            company = slug.replace("-", " ").title()
            fp = compute_job_fingerprint(company, title, country, location)
            workplace = str(item.get("workplaceType") or "").lower()
            mod = (
                WorkModality.REMOTE
                if "remote" in workplace or "remote" in location.lower()
                else WorkModality.HYBRID
                if "hybrid" in workplace
                else WorkModality.ONSITE
                if "onsite" in workplace
                else WorkModality.UNKNOWN
            )
            pub_date = normalize_publication_date(_epoch_ms_to_date_str(item.get("createdAt")))
            jobs.append(
                JobRecord(
                    id=generate_job_id(job_url, fp),
                    fingerprint_hash=fp,
                    title=title,
                    company=company,
                    location=location,
                    country=country,
                    url=job_url,
                    source="Lever",
                    sources=["Lever"],
                    work_modality=mod,
                    description=desc,
                    incomplete_description=len(desc) < 180,
                    publication_date=pub_date,
                )
            )
    except (requests.RequestException, ValueError) as exc:
        logger.debug("Lever fetch skipped for %s: %s", slug, exc)
    return jobs


def fetch_ashby_board(slug: str, timeout: float = 10.0) -> list[JobRecord]:
    url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    jobs: list[JobRecord] = []
    try:
        resp = get_thread_http_session().get(url, timeout=timeout)
        if resp.status_code != 200:
            return []
        data = resp.json()
        for item in data.get("jobs", []):
            title = str(item.get("title") or "").strip()
            if not title or not _is_relevant_tech_title(title):
                continue
            location = str(item.get("location") or "Remote").strip()
            job_url = str(item.get("jobUrl") or "").strip()
            desc = clean_description_boilerplate(
                str(item.get("descriptionHtml") or item.get("descriptionPlain") or "")
            )
            country = _infer_country_from_location(location)
            company = slug.replace("-", " ").title()
            fp = compute_job_fingerprint(company, title, country, location)
            is_remote = bool(item.get("isRemote")) or "remote" in location.lower()
            mod = WorkModality.REMOTE if is_remote else WorkModality.UNKNOWN
            raw_pub = str(item.get("publishedAt") or item.get("updatedAt") or "").strip()
            pub_date = normalize_publication_date(raw_pub)
            jobs.append(
                JobRecord(
                    id=generate_job_id(job_url, fp),
                    fingerprint_hash=fp,
                    title=title,
                    company=company,
                    location=location,
                    country=country,
                    url=job_url,
                    source="Ashby",
                    sources=["Ashby"],
                    work_modality=mod,
                    description=desc,
                    incomplete_description=len(desc) < 180,
                    publication_date=pub_date,
                )
            )
    except (requests.RequestException, ValueError) as exc:
        logger.debug("Ashby fetch skipped for %s: %s", slug, exc)
    return jobs


def fetch_workable_board(slug: str, timeout: float = 10.0) -> list[JobRecord]:
    url = f"https://apply.workable.com/api/v3/accounts/{slug}/jobs"
    jobs: list[JobRecord] = []
    try:
        resp = get_thread_http_session().post(
            url, json={"query": "", "location": []}, timeout=timeout
        )
        if resp.status_code != 200:
            return []
        data: dict[str, Any] = resp.json()
        for item in data.get("results", []):
            title = str(item.get("title") or "").strip()
            if not title or not _is_relevant_tech_title(title):
                continue
            shortcode = str(item.get("shortcode") or "").strip()
            job_url = f"https://apply.workable.com/{slug}/j/{shortcode}/" if shortcode else ""
            loc = item.get("location") or {}
            city = str(loc.get("city") or "").strip()
            country = str(loc.get("country") or "Remote").strip()
            location = f"{city}, {country}".strip(", ") or "Remote"
            company = slug.replace("-", " ").title()
            fp = compute_job_fingerprint(company, title, country, location)
            is_remote = bool(item.get("remote"))
            mod = WorkModality.REMOTE if is_remote else WorkModality.UNKNOWN
            raw_pub = str(item.get("published") or "").strip()
            pub_date = normalize_publication_date(raw_pub)
            jobs.append(
                JobRecord(
                    id=generate_job_id(job_url, fp),
                    fingerprint_hash=fp,
                    title=title,
                    company=company,
                    location=location,
                    country=country,
                    url=job_url,
                    source="Workable",
                    sources=["Workable"],
                    work_modality=mod,
                    description="",
                    incomplete_description=True,
                    publication_date=pub_date,
                )
            )
    except (requests.RequestException, ValueError) as exc:
        logger.debug("Workable fetch skipped for %s: %s", slug, exc)
    return jobs


def collect_from_ats_boards(
    greenhouse_slugs: tuple[str, ...] = DEFAULT_GREENHOUSE_BOARDS,
    lever_slugs: tuple[str, ...] = DEFAULT_LEVER_BOARDS,
    ashby_slugs: tuple[str, ...] = DEFAULT_ASHBY_BOARDS,
) -> list[JobRecord]:
    """Collect job postings across curated Greenhouse, Lever, and Ashby boards."""
    collected: list[JobRecord] = []
    for slug in greenhouse_slugs:
        collected.extend(fetch_greenhouse_board(slug))
    for slug in lever_slugs:
        collected.extend(fetch_lever_board(slug))
    for slug in ashby_slugs:
        collected.extend(fetch_ashby_board(slug))
    return collected
