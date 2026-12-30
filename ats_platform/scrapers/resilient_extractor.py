from __future__ import annotations

import ipaddress
import json
import re
import socket
import threading
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter

from ats_platform.core.config import get_logger
from ats_platform.core.schemas import JobRecord
from ats_platform.core.text_cleaner import clean_description_boilerplate

logger = get_logger("ats_platform.extractor")

_THREAD_LOCAL = threading.local()

_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (".localhost", ".local", ".internal")

_DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,pt;q=0.8",
}


@dataclass(slots=True)
class SafeHttpResponse:
    status_code: int
    text: str
    url: str


def _create_session() -> requests.Session:
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(_DEFAULT_HEADERS)
    return session


def get_thread_http_session() -> requests.Session:
    """Return a thread-local requests.Session safe for ThreadPoolExecutor workers."""
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = _create_session()
        _THREAD_LOCAL.session = session
    return session


def get_http_session() -> requests.Session:
    return get_thread_http_session()


def _is_disallowed_ip(ip_text: str) -> bool:
    addr = ipaddress.ip_address(ip_text)
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_public_http_url(url: str) -> str:
    """
    Validate that a URL uses http/https and resolves only to public IP addresses,
    mitigating SSRF against loopback, link-local, or private network services.
    """
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: '{parsed.scheme or 'none'}'.")
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ValueError("URL is missing a hostname.")
    if hostname == "localhost" or hostname.endswith(_BLOCKED_HOST_SUFFIXES):
        raise ValueError(f"Blocked internal/local hostname: '{hostname}'.")

    # Reject literal private/loopback IPs without DNS lookup
    try:
        if _is_disallowed_ip(hostname):
            raise ValueError(f"Blocked non-public IP address: '{hostname}'.")
        return raw
    except ValueError as exc:
        if str(exc).startswith("Blocked"):
            raise

    try:
        infos = socket.getaddrinfo(
            hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError(f"Unable to resolve hostname '{hostname}': {exc}") from exc

    if not infos:
        raise ValueError(f"No IP addresses resolved for hostname '{hostname}'.")

    for info in infos:
        ip_str = str(info[4][0])
        if _is_disallowed_ip(ip_str):
            raise ValueError(f"Blocked non-public resolved IP '{ip_str}' for host '{hostname}'.")
    return raw


def safe_http_get(
    url: str,
    timeout: float = 15.0,
    max_bytes: int = 2_000_000,
    max_redirects: int = 5,
) -> SafeHttpResponse:
    """Perform an SSRF-checked HTTP GET with redirect validation and bounded body size."""
    current_url = validate_public_http_url(url)
    session = get_thread_http_session()

    for _ in range(max_redirects + 1):
        resp = session.get(current_url, timeout=timeout, allow_redirects=False, stream=True)
        try:
            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location", "").strip()
                if not location:
                    return SafeHttpResponse(status_code=resp.status_code, text="", url=current_url)
                next_url = urljoin(current_url, location)
                current_url = validate_public_http_url(next_url)
                continue

            chunks: list[bytes] = []
            read_total = 0
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                remaining = max_bytes - read_total
                if remaining <= 0:
                    break
                chunks.append(chunk[:remaining])
                read_total += min(len(chunk), remaining)
            encoding = resp.encoding or "utf-8"
            body_text = b"".join(chunks).decode(encoding, errors="replace")
            return SafeHttpResponse(status_code=resp.status_code, text=body_text, url=current_url)
        finally:
            resp.close()

    raise ValueError(f"Exceeded maximum redirects ({max_redirects}) for URL.")


def _find_job_posting_jsonld(soup: BeautifulSoup) -> dict[str, Any] | None:
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            continue

        candidates: list[dict[str, Any]] = []
        if isinstance(data, dict):
            if "@graph" in data and isinstance(data["@graph"], list):
                candidates.extend(x for x in data["@graph"] if isinstance(x, dict))
            else:
                candidates.append(data)
        elif isinstance(data, list):
            candidates.extend(x for x in data if isinstance(x, dict))

        for item in candidates:
            item_type = str(item.get("@type") or "").lower()
            if "jobposting" in item_type:
                return item
    return None


def extract_job_details_from_url(url: str, timeout: float = 15.0) -> tuple[str, str, str]:
    """
    Fetch a job URL and extract `(title, company, cleaned_description)`.
    Prioritizes schema.org JobPosting JSON-LD and falls back to DOM main/article extraction.
    """
    if not url or not url.startswith("http"):
        return "", "", ""

    resp = safe_http_get(url, timeout=timeout, max_bytes=2_000_000)
    if resp.status_code >= 400:
        raise requests.HTTPError(f"HTTP {resp.status_code} for URL '{resp.url}'.")
    html_text = resp.text or ""
    if not html_text:
        return "", "", ""

    soup = BeautifulSoup(html_text, "html.parser")
    jsonld = _find_job_posting_jsonld(soup)

    title = ""
    company = ""
    description = ""

    if jsonld:
        title = str(jsonld.get("title") or "").strip()
        org = jsonld.get("hiringOrganization")
        if isinstance(org, dict):
            company = str(org.get("name") or "").strip()
        elif isinstance(org, str):
            company = org.strip()
        raw_desc = str(jsonld.get("description") or "").strip()
        if raw_desc:
            description = clean_description_boilerplate(raw_desc)

    if not title:
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(" ", strip=True)
        elif soup.title:
            title = re.split(r"\s*[|\-–]\s*", soup.title.get_text(" ", strip=True))[0].strip()

    if not description or len(description) < 180:
        for selector in (
            "article",
            "main",
            "[class*='description']",
            "[class*='job-detail']",
            "[id*='job-detail']",
            "[data-testid*='description']",
        ):
            el = soup.select_one(selector)
            if el:
                candidate = clean_description_boilerplate(str(el))
                if len(candidate) > len(description):
                    description = candidate
                if len(description) >= 300:
                    break

    if not description:
        body = soup.find("body")
        if body:
            description = clean_description_boilerplate(str(body))

    return title, company, description


def reextract_job_from_url(job: JobRecord, timeout: float = 15.0) -> JobRecord:
    """Re-fetch and enrich a JobRecord's description from its canonical URL."""
    title, company, desc = extract_job_details_from_url(job.url, timeout=timeout)
    if title and (not job.title or job.title == "Untitled Role"):
        job.title = title
    if company and (not job.company or job.company == "Unknown Company"):
        job.company = company
    if desc and len(desc) > len(job.description):
        job.description = desc
    job.incomplete_description = len(job.description.strip()) < 180
    return job.resolve_lifecycle_state()
