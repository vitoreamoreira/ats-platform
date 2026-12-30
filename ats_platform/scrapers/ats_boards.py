from __future__ import annotations

import ipaddress
import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import requests

from ats_platform.core.config import get_logger
from ats_platform.core.schemas import JobRecord, WorkModality
from ats_platform.core.text_cleaner import (
    clean_description_boilerplate,
    compute_job_fingerprint,
    generate_job_id,
    normalize_publication_date,
)
from ats_platform.scrapers.resilient_extractor import (
    _is_disallowed_ip_obj,
    get_thread_http_session,
)

logger = get_logger("ats_platform.ats_boards")

_VALID_BOARD_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
_VALID_SHORTCODE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MAX_ATS_RESPONSE_BYTES = 5_000_000
_BLOCKED_JOB_HOSTNAMES: frozenset[str] = frozenset(
    {"localhost", "ip6-localhost", "ip6-loopback", "broadcasthost"}
)
_BLOCKED_JOB_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
    ".home.arpa",
)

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


def _is_valid_board_slug(slug: str) -> bool:
    return bool(_VALID_BOARD_SLUG_RE.fullmatch((slug or "").strip()))


def _sanitize_job_url(raw_url: str) -> str:
    """Validate an untrusted ATS posting URL offline (no DNS lookup)."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return ""
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned):
        return ""
    try:
        parsed = urlparse(cleaned)
        _ = parsed.port
    except ValueError:
        return ""
    if parsed.scheme.lower() not in ("http", "https"):
        return ""
    if (
        "\\" in parsed.netloc
        or "@" in parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
    ):
        return ""
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname or "%" in hostname:
        return ""
    if hostname in _BLOCKED_JOB_HOSTNAMES or hostname.endswith(_BLOCKED_JOB_SUFFIXES):
        return ""
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        return cleaned
    return "" if _is_disallowed_ip_obj(addr) else cleaned


def _validate_ats_response(resp: Any, expected_url: str) -> bool:
    """Check HTTP status, response byte caps, and offline safety of any redirected final URL."""
    if getattr(resp, "status_code", 0) != 200:
        return False

    headers = getattr(resp, "headers", None)
    if isinstance(headers, Mapping):
        raw_cl = headers.get("Content-Length") or headers.get("content-length")
        if raw_cl is not None:
            try:
                if int(str(raw_cl).strip()) > _MAX_ATS_RESPONSE_BYTES:
                    logger.warning("ATS response exceeded Content-Length cap for %s", expected_url)
                    return False
            except ValueError:
                return False

    raw_content = getattr(resp, "content", None)
    if isinstance(raw_content, (bytes, bytearray)) and len(raw_content) > _MAX_ATS_RESPONSE_BYTES:
        logger.warning("ATS response body exceeded byte cap for %s", expected_url)
        return False

    final_url = getattr(resp, "url", None)
    if isinstance(final_url, str) and final_url and final_url != expected_url:
        if not _sanitize_job_url(final_url):
            logger.warning("Blocked unsafe redirected ATS URL for %s", expected_url)
            return False

    return True


def _epoch_ms_to_date_str(val: Any) -> str:
    try:
        ms = float(val)
        if not math.isfinite(ms):
            return ""
        if ms > 1_000_000_000_000:
            ms /= 1000.0
        return datetime.fromtimestamp(ms, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError, OverflowError):
        return ""


def fetch_greenhouse_board(slug: str, timeout: float = 10.0) -> list[JobRecord]:
    clean_slug = (slug or "").strip()
    if not _is_valid_board_slug(clean_slug):
        logger.warning("Rejected invalid Greenhouse board slug: %r", slug)
        return []
    url = f"https://boards-api.greenhouse.io/v1/boards/{clean_slug}/jobs?content=true"
    jobs: list[JobRecord] = []
    try:
        resp = get_thread_http_session().get(url, timeout=timeout)
        if not _validate_ats_response(resp, url):
            return []
        data = resp.json()
        if not isinstance(data, dict):
            return []
        raw_jobs = data.get("jobs", [])
        if not isinstance(raw_jobs, list):
            return []
        for item in raw_jobs:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            if not title or not _is_relevant_tech_title(title):
                continue
            loc_obj = item.get("location")
            location = (
                str(loc_obj.get("name") or "Remote").strip()
                if isinstance(loc_obj, dict)
                else "Remote"
            )
            job_url = _sanitize_job_url(str(item.get("absolute_url") or ""))
            desc = clean_description_boilerplate(str(item.get("content") or ""))
            country = _infer_country_from_location(location)
            company = clean_slug.replace("-", " ").title()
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
    except (requests.RequestException, ValueError, TypeError, RecursionError) as exc:
        logger.debug("Greenhouse fetch skipped for %s: %s", clean_slug, exc)
    return jobs


def fetch_lever_board(slug: str, timeout: float = 10.0) -> list[JobRecord]:
    clean_slug = (slug or "").strip()
    if not _is_valid_board_slug(clean_slug):
        logger.warning("Rejected invalid Lever board slug: %r", slug)
        return []
    url = f"https://api.lever.co/v0/postings/{clean_slug}?mode=json"
    jobs: list[JobRecord] = []
    try:
        resp = get_thread_http_session().get(url, timeout=timeout)
        if not _validate_ats_response(resp, url):
            return []
        items = resp.json()
        if not isinstance(items, list):
            return []
        for item in items:
            if not isinstance(item, dict):
                continue
            title = str(item.get("text") or "").strip()
            if not title or not _is_relevant_tech_title(title):
                continue
            cats = item.get("categories")
            location = (
                str(cats.get("location") or "Remote").strip()
                if isinstance(cats, dict)
                else "Remote"
            )
            job_url = _sanitize_job_url(str(item.get("hostedUrl") or ""))
            raw_desc = str(item.get("descriptionPlain") or item.get("description") or "")
            raw_lists = item.get("lists")
            lists_text = (
                "\n".join(
                    f"{lst.get('text', '')}\n{lst.get('content', '')}"
                    for lst in raw_lists
                    if isinstance(lst, dict)
                )
                if isinstance(raw_lists, list)
                else ""
            )
            desc = clean_description_boilerplate(f"{raw_desc}\n{lists_text}")
            country = _infer_country_from_location(location)
            company = clean_slug.replace("-", " ").title()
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
    except (requests.RequestException, ValueError, TypeError, RecursionError) as exc:
        logger.debug("Lever fetch skipped for %s: %s", clean_slug, exc)
    return jobs


def fetch_ashby_board(slug: str, timeout: float = 10.0) -> list[JobRecord]:
    clean_slug = (slug or "").strip()
    if not _is_valid_board_slug(clean_slug):
        logger.warning("Rejected invalid Ashby board slug: %r", slug)
        return []
    url = f"https://api.ashbyhq.com/posting-api/job-board/{clean_slug}"
    jobs: list[JobRecord] = []
    try:
        resp = get_thread_http_session().get(url, timeout=timeout)
        if not _validate_ats_response(resp, url):
            return []
        data = resp.json()
        if not isinstance(data, dict):
            return []
        raw_jobs = data.get("jobs", [])
        if not isinstance(raw_jobs, list):
            return []
        for item in raw_jobs:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            if not title or not _is_relevant_tech_title(title):
                continue
            location = str(item.get("location") or "Remote").strip()
            job_url = _sanitize_job_url(str(item.get("jobUrl") or ""))
            desc = clean_description_boilerplate(
                str(item.get("descriptionHtml") or item.get("descriptionPlain") or "")
            )
            country = _infer_country_from_location(location)
            company = clean_slug.replace("-", " ").title()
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
    except (requests.RequestException, ValueError, TypeError, RecursionError) as exc:
        logger.debug("Ashby fetch skipped for %s: %s", clean_slug, exc)
    return jobs


def fetch_workable_board(slug: str, timeout: float = 10.0) -> list[JobRecord]:
    clean_slug = (slug or "").strip()
    if not _is_valid_board_slug(clean_slug):
        logger.warning("Rejected invalid Workable board slug: %r", slug)
        return []
    url = f"https://apply.workable.com/api/v3/accounts/{clean_slug}/jobs"
    jobs: list[JobRecord] = []
    try:
        resp = get_thread_http_session().post(
            url, json={"query": "", "location": []}, timeout=timeout
        )
        if not _validate_ats_response(resp, url):
            return []
        data = resp.json()
        if not isinstance(data, dict):
            return []
        results = data.get("results", [])
        if not isinstance(results, list):
            return []
        for item in results:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            if not title or not _is_relevant_tech_title(title):
                continue
            shortcode = str(item.get("shortcode") or "").strip()
            job_url = (
                f"https://apply.workable.com/{clean_slug}/j/{shortcode}/"
                if _VALID_SHORTCODE_RE.fullmatch(shortcode)
                else ""
            )
            loc = item.get("location")
            if isinstance(loc, dict):
                city = str(loc.get("city") or "").strip()
                country = str(loc.get("country") or "Remote").strip()
            else:
                city = ""
                country = "Remote"
            location = f"{city}, {country}".strip(", ") or "Remote"
            company = clean_slug.replace("-", " ").title()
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
    except (requests.RequestException, ValueError, TypeError, RecursionError) as exc:
        logger.debug("Workable fetch skipped for %s: %s", clean_slug, exc)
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
