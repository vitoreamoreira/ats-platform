from __future__ import annotations

import functools
import hashlib
import html
import re
import unicodedata
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup

from ats_platform.core.config import get_north_portugal_locations

_TRACKING_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "fbclid",
        "gclid",
        "trk",
        "trkid",
        "refid",
        "trackingid",
        "currentjobid",
        "eBP",
        "lipi",
        "gh_src",
        "lever-source",
        "ashby_jid",
    }
)

_TITLE_NOISE_RE = re.compile(
    r"\b(?:m/f|f/m|h/f|m/w/d|w/m/d|all genders|remote|hybrid|onsite|on-site|"
    r"full[- ]?time|part[- ]?time|permanent|contract|urgent|porto|lisbon|lisboa|braga|"
    r"portugal|zurich|munich|berlin|london)\b",
    re.IGNORECASE,
)
_PUNCT_SPACE_RE = re.compile(r"[^a-z0-9+#.\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_BOILERPLATE_RE = re.compile(
    r"(?:equal opportunity employer|we are an equal opportunity|all qualified applicants|"
    r"without regard to race|cookie policy|privacy policy|apply now|easy apply|"
    r"click here to apply|share this job|report this job).*?(?:\n|$)",
    re.IGNORECASE,
)

_EUROPEAN_TOKENS: tuple[str, ...] = (
    "europe",
    "eu",
    "emea",
    "switzerland",
    "suica",
    "zurich",
    "geneva",
    "basel",
    "bern",
    "lausanne",
    "zug",
    "germany",
    "deutschland",
    "munich",
    "munchen",
    "berlin",
    "frankfurt",
    "hamburg",
    "stuttgart",
    "netherlands",
    "amsterdam",
    "rotterdam",
    "eindhoven",
    "utrecht",
    "ireland",
    "dublin",
    "cork",
    "belgium",
    "brussels",
    "antwerp",
    "ghent",
    "france",
    "paris",
    "lyon",
    "toulouse",
    "luxembourg",
    "spain",
    "madrid",
    "barcelona",
    "malaga",
    "valencia",
    "uk",
    "united kingdom",
    "london",
    "manchester",
    "edinburgh",
    "austria",
    "vienna",
    "denmark",
    "copenhagen",
    "sweden",
    "stockholm",
    "norway",
    "oslo",
    "finland",
    "helsinki",
    "poland",
    "warsaw",
    "krakow",
    "czech",
    "prague",
    "italy",
    "milan",
    "rome",
    "estonia",
    "tallinn",
)


def normalize_text(text: str | None) -> str:
    """Lowercase text, strip Unicode accents/diacritics, and collapse whitespace."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _MULTI_SPACE_RE.sub(" ", ascii_only.lower()).strip()


@functools.lru_cache(maxsize=2048)
def clean_html_description(raw_html: str) -> str:
    """Strip HTML tags safely and normalize entities and line breaks."""
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html)
    if "<" in unescaped and ">" in unescaped:
        soup = BeautifulSoup(unescaped, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
    else:
        text = unescaped
    lines = [line.strip() for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def clean_description_boilerplate(text: str | None) -> str:
    """Clean HTML and strip repetitive legal/EEO footer boilerplate."""
    if not text:
        return ""
    cleaned = clean_html_description(str(text))
    cleaned = _BOILERPLATE_RE.sub("", cleaned)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    return "\n".join(lines)


def normalize_url(url: str | None) -> str:
    """Normalize a job URL by removing tracking parameters and trailing slashes."""
    if not url:
        return ""
    raw = str(url).strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        scheme = (parsed.scheme or "https").lower()
        netloc = parsed.netloc.lower()
        path = parsed.path.rstrip("/") or "/"
        kept_params = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in _TRACKING_QUERY_KEYS
        ]
        query = urlencode(sorted(kept_params))
        return urlunparse((scheme, netloc, path, "", query, ""))
    except Exception:
        return raw.rstrip("/")


def compute_location_tier(country: str | None, location: str | None) -> str:
    """Map country + location into a coarse deduplication tier."""
    loc_norm = normalize_text(location)
    country_norm = normalize_text(country)
    combined = f"{country_norm} {loc_norm}".strip()

    if "remote" in combined or "remoto" in combined or "teletrabalho" in combined:
        if "portugal" in combined:
            return "PT_REMOTE"
        if any(tok in combined for tok in _EUROPEAN_TOKENS):
            return "EU_REMOTE"
        return "GLOBAL_REMOTE"

    north_pt_tokens = get_north_portugal_locations()
    if "portugal" in combined or any(tok in combined for tok in north_pt_tokens):
        if any(tok in combined for tok in north_pt_tokens):
            return "PT_NORTH"
        return "PT_DISTANT"

    if any(tok in combined for tok in _EUROPEAN_TOKENS):
        return "EUROPE"

    return "EXTRA_EUROPE"


def _normalize_company_for_fingerprint(company: str | None) -> str:
    norm = normalize_text(company)
    norm = re.sub(
        r"\b(?:lda|s\.a\.|sa|unipessoal|inc|llc|ltd|gmbh|ag|corp|corporation|technologies|tech|solutions|group)\b",
        "",
        norm,
    )
    return _PUNCT_SPACE_RE.sub(" ", norm).strip()


def _normalize_title_for_fingerprint(title: str | None) -> str:
    norm = normalize_text(title)
    norm = _TITLE_NOISE_RE.sub(" ", norm)
    norm = _PUNCT_SPACE_RE.sub(" ", norm)
    return _MULTI_SPACE_RE.sub(" ", norm).strip()


def compute_job_fingerprint(
    company: str | None,
    title: str | None,
    country: str | None = "",
    location: str | None = "",
) -> str:
    """Compute a semantic SHA-256 fingerprint for dual-layer cross-board deduplication."""
    comp = _normalize_company_for_fingerprint(company)
    core_title = _normalize_title_for_fingerprint(title)
    tier = compute_location_tier(country, location)
    payload = f"{comp}|{core_title}|{tier}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def compute_description_hash(
    title: str | None,
    company: str | None,
    description: str | None,
) -> str:
    """Compute a deterministic SHA-256 hash from normalized title, company, and cleaned description."""
    norm_title = normalize_text(title)
    norm_company = normalize_text(company)
    norm_desc = normalize_text(clean_description_boilerplate(description))
    payload = f"{norm_title}|{norm_company}|{norm_desc}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def generate_job_id(url: str | None, fingerprint_hash: str = "") -> str:
    """Generate a deterministic 12-character hex primary key."""
    norm = normalize_url(url)
    seed = norm if norm else fingerprint_hash
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]


_REL_TIME_RE = re.compile(
    r"(?:ha\s+)?(\d+)\s*(minute|min|minuto|hour|hr|hora|day|dia|week|semana|month|mes|meses)s?(?:\s+ago|\s+atras)?",
    re.IGNORECASE,
)


def _parse_single_date(raw: str | None, ref_now: datetime) -> str | None:
    if not raw:
        return None
    s = normalize_text(raw)
    if not s or s in ("nan", "none", "nat", "null", "n/a", "undisclosed", "-"):
        return None

    if s in ("today", "hoje", "just now", "agora", "agora mesmo"):
        return ref_now.strftime("%Y-%m-%d %H:%M:%S")
    if s in ("yesterday", "ontem"):
        return (ref_now - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")

    rel = _REL_TIME_RE.search(s)
    if rel:
        qty = int(rel.group(1))
        unit = rel.group(2).lower()
        if unit.startswith(("min",)):
            delta = timedelta(minutes=qty)
        elif unit.startswith(("h",)):
            delta = timedelta(hours=qty)
        elif unit.startswith(("d",)):
            delta = timedelta(days=qty)
        elif unit.startswith(("w", "sem")):
            delta = timedelta(weeks=qty)
        else:
            delta = timedelta(days=qty * 30)
        return (ref_now - delta).strftime("%Y-%m-%d %H:%M:%S")

    raw_clean = str(raw).strip().replace("T", " ").rstrip("Z")
    if "+" in raw_clean and len(raw_clean) > 19:
        raw_clean = raw_clean.split("+", 1)[0].strip()

    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d-%m-%Y",
    ):
        try:
            dt = datetime.strptime(raw_clean[:19], fmt)
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue

    iso_match = re.search(r"(\d{4}-\d{2}-\d{2})", raw_clean)
    if iso_match:
        return f"{iso_match.group(1)} 00:00:00"

    eu_match = re.search(r"(\d{2})[/-](\d{2})[/-](\d{4})", raw_clean)
    if eu_match:
        d, m, y = eu_match.groups()
        return f"{y}-{m}-{d} 00:00:00"

    return None


def normalize_publication_date(
    raw_date: str | None,
    fallback_updated_at: str | None = None,
) -> str:
    """
    Convert relative strings ('today', 'yesterday', 'há 2 dias', '3 days ago'),
    European dates (DD/MM/YYYY, DD-MM-YYYY), and ISO timestamps into a canonical
    sortable 'YYYY-MM-DD HH:MM:SS' string.
    """
    now = datetime.now(UTC)
    parsed = _parse_single_date(raw_date, now)
    if parsed:
        return parsed
    fallback = _parse_single_date(fallback_updated_at, now)
    if fallback:
        return fallback
    return now.strftime("%Y-%m-%d %H:%M:%S")
