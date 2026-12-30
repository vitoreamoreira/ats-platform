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

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {"localhost", "ip6-localhost", "ip6-loopback", "broadcasthost"}
)
_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
    ".home.arpa",
)
_IPV6_IPV4_COMPAT_NET = ipaddress.IPv6Network("::/96")
_IPV6_NAT64_WELL_KNOWN_NET = ipaddress.IPv6Network("64:ff9b::/96")
_IPV6_NAT64_LOCAL_NET = ipaddress.IPv6Network("64:ff9b:1::/48")
_NUMERIC_IP_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|\d+)$")
_JSONLD_TYPE_RE = re.compile(r"^\s*application/ld\+json\b", re.IGNORECASE)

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


def _is_disallowed_ip_obj(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address is non-global, internal, mapped-internal, or transitional."""
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return _is_disallowed_ip_obj(addr.ipv4_mapped)
        if addr.sixtofour is not None:
            return True
        if addr.teredo is not None:
            return True
        if addr in _IPV6_NAT64_LOCAL_NET:
            return True
        if addr in _IPV6_NAT64_WELL_KNOWN_NET:
            embedded_v4 = ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
            return _is_disallowed_ip_obj(embedded_v4)
        if addr in _IPV6_IPV4_COMPAT_NET:
            return True

    return (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _is_disallowed_ip(ip_text: str) -> bool:
    cleaned = ip_text.split("%", 1)[0].strip()
    addr = ipaddress.ip_address(cleaned)
    return _is_disallowed_ip_obj(addr)


def validate_public_http_url(url: str) -> str:
    """
    Validate that a URL uses http/https and resolves only to public IP addresses,
    mitigating SSRF against loopback, link-local, CGNAT, NAT64, mapped-IPv6, or
    private network services.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("URL is empty.")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in raw):
        raise ValueError("URL contains disallowed control or whitespace characters.")

    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: '{parsed.scheme or 'none'}'.")

    if (
        "\\" in parsed.netloc
        or "@" in parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("URL credentials or ambiguous authority characters are not allowed.")

    # Accessing parsed.port validates numeric range (0..65535) and rejects malformed ports.
    port = parsed.port or (443 if scheme == "https" else 80)

    raw_host = (parsed.hostname or "").strip().lower()
    if "%" in raw_host:
        raise ValueError("IPv6 zone/scope identifiers are not allowed.")
    hostname = raw_host.rstrip(".")
    if not hostname:
        raise ValueError("URL is missing a hostname.")
    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(_BLOCKED_HOST_SUFFIXES):
        raise ValueError(f"Blocked internal/local hostname: '{hostname}'.")

    # Reject literal private/loopback/non-global IPs without DNS lookup.
    try:
        literal_addr = ipaddress.ip_address(hostname)
    except ValueError:
        literal_addr = None

    if literal_addr is not None:
        if _is_disallowed_ip_obj(literal_addr):
            raise ValueError(f"Blocked non-public IP address: '{hostname}'.")
        return raw

    # Reject obfuscated numeric IPv4 literals (octal, hex, dword integer, shorthand, empty labels).
    labels = hostname.split(".")
    if any(not lbl for lbl in labels) or all(_NUMERIC_IP_LABEL_RE.fullmatch(lbl) for lbl in labels):
        raise ValueError(f"Blocked non-public or non-canonical IP literal: '{hostname}'.")

    try:
        infos = socket.getaddrinfo(
            hostname,
            port,
            type=socket.SOCK_STREAM,
        )
    except (socket.gaierror, UnicodeError, OSError) as exc:
        raise ValueError(f"Unable to resolve hostname '{hostname}': {exc}") from exc

    if not infos:
        raise ValueError(f"No IP addresses resolved for hostname '{hostname}'.")

    for info in infos:
        ip_str = str(info[4][0]).split("%", 1)[0].strip()
        try:
            resolved_addr = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise ValueError(
                f"Blocked unparseable resolved IP '{ip_str}' for host '{hostname}'."
            ) from exc
        if _is_disallowed_ip_obj(resolved_addr):
            raise ValueError(f"Blocked non-public resolved IP '{ip_str}' for host '{hostname}'.")
    return raw


def safe_http_get(
    url: str,
    timeout: float = 15.0,
    max_bytes: int = 2_000_000,
    max_redirects: int = 5,
) -> SafeHttpResponse:
    """Perform an SSRF-checked HTTP GET with redirect validation and bounded body size."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    if max_redirects < 0:
        raise ValueError("max_redirects must be non-negative.")

    current_url = validate_public_http_url(url)
    session = get_thread_http_session()

    for _ in range(max_redirects + 1):
        resp = session.get(current_url, timeout=timeout, allow_redirects=False, stream=True)
        try:
            if resp.status_code in (301, 302, 303, 307, 308):
                location = str(resp.headers.get("Location") or "").strip()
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
                piece = chunk[:remaining]
                chunks.append(piece)
                read_total += len(piece)
                if read_total >= max_bytes:
                    break
            raw_bytes = b"".join(chunks)
            encoding = str(resp.encoding or "utf-8").strip() or "utf-8"
            try:
                body_text = raw_bytes.decode(encoding, errors="replace")
            except LookupError:
                body_text = raw_bytes.decode("utf-8", errors="replace")
            return SafeHttpResponse(status_code=resp.status_code, text=body_text, url=current_url)
        finally:
            resp.close()

    raise ValueError(f"Exceeded maximum redirects ({max_redirects}) for URL.")


def _coerce_jsonld_text(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict):
        for key in ("name", "@value", "text"):
            nested = val.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
        return ""
    if isinstance(val, list):
        parts = [_coerce_jsonld_text(item) for item in val]
        return " ".join(p for p in parts if p).strip()
    return ""


def _is_job_posting_type(item_type: Any) -> bool:
    if isinstance(item_type, str):
        return "jobposting" in item_type.lower()
    if isinstance(item_type, list):
        return any(isinstance(t, str) and "jobposting" in t.lower() for t in item_type)
    return False


def _find_job_posting_jsonld(soup: BeautifulSoup) -> dict[str, Any] | None:
    for script in soup.find_all("script", attrs={"type": _JSONLD_TYPE_RE}):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except (ValueError, TypeError, RecursionError):
            continue

        candidates: list[dict[str, Any]] = []
        if isinstance(data, dict):
            graph = data.get("@graph")
            if isinstance(graph, list):
                candidates.extend(x for x in graph if isinstance(x, dict))
            else:
                candidates.append(data)
        elif isinstance(data, list):
            candidates.extend(x for x in data if isinstance(x, dict))

        for item in candidates:
            if _is_job_posting_type(item.get("@type")):
                return item
    return None


def extract_job_details_from_url(url: str, timeout: float = 15.0) -> tuple[str, str, str]:
    """
    Fetch a job URL and extract `(title, company, cleaned_description)`.
    Prioritizes schema.org JobPosting JSON-LD and falls back to DOM main/article extraction.
    """
    if not url:
        return "", "", ""
    if urlparse(url.strip()).scheme.lower() not in ("http", "https"):
        return "", "", ""

    resp = safe_http_get(url, timeout=timeout, max_bytes=2_000_000)
    if resp.status_code >= 400:
        raise requests.HTTPError(f"HTTP {resp.status_code} for URL '{resp.url}'.")
    html_text = (resp.text or "").replace("\x00", "")
    if not html_text:
        return "", "", ""

    soup = BeautifulSoup(html_text, "html.parser")
    jsonld = _find_job_posting_jsonld(soup)

    title = ""
    company = ""
    description = ""

    if jsonld:
        title = _coerce_jsonld_text(jsonld.get("title"))
        company = _coerce_jsonld_text(jsonld.get("hiringOrganization"))
        raw_desc = _coerce_jsonld_text(jsonld.get("description"))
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
