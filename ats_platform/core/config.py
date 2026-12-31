from __future__ import annotations

import functools
import json
import logging
import os
import re
import sys
import unicodedata
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

ROOT_DIR: Path = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR: Path = ROOT_DIR / "config"
DATA_DIR: Path = ROOT_DIR / "data"
APPLICATIONS_DIR: Path = ROOT_DIR / "applications"
TEMPLATES_DIR: Path = ROOT_DIR / "templates"
WEB_DIR: Path = ROOT_DIR / "web"
LOGS_DIR: Path = ROOT_DIR / "logs"
BIN_DIR: Path = ROOT_DIR / "bin"

DB_PATH: Path = DATA_DIR / "ats_platform.db"

CANDIDATE_PROFILE_PATH: Path = CONFIG_DIR / "candidate_profile.json"
CANDIDATE_PROFILE_EXAMPLE_PATH: Path = CONFIG_DIR / "candidate_profile.example.json"
EVALUATION_CRITERIA_PATH: Path = CONFIG_DIR / "evaluation_criteria.json"
EVALUATION_CRITERIA_EXAMPLE_PATH: Path = CONFIG_DIR / "evaluation_criteria.example.json"

LINKS_FILE_PATH: Path = ROOT_DIR / "links_to_process.txt"
TECTONIC_BIN_PATH: Path = BIN_DIR / "tectonic.exe"


def _load_dotenv_file(env_path: Path | None = None) -> None:
    """Lightweight, zero-dependency .env parser populating os.environ."""
    target = env_path or (ROOT_DIR / ".env")
    if not target.is_file():
        return
    try:
        for raw_line in target.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip("'").strip('"')
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


_load_dotenv_file()

_LEGACY_DB_ENV: str = os.environ.get("LEGACY_DB_PATH", "").strip()
LEGACY_DB_PATH: Path = Path(_LEGACY_DB_ENV) if _LEGACY_DB_ENV else (DATA_DIR / "legacy_ats.db")

GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
OLLAMA_HOST: str = (
    os.environ.get("OLLAMA_HOST", os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"))
    .strip()
    .rstrip("/")
)
OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b").strip()
ATS_HOST: str = os.environ.get("ATS_HOST", "127.0.0.1").strip()
ATS_PORT: int = int(os.environ.get("ATS_PORT", os.environ.get("DASHBOARD_PORT", "5050")))


def ensure_runtime_directories() -> None:
    """Ensure runtime directories exist on disk."""
    for folder in (
        CONFIG_DIR,
        DATA_DIR,
        APPLICATIONS_DIR,
        TEMPLATES_DIR,
        WEB_DIR,
        LOGS_DIR,
        BIN_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def get_logger(name: str = "ats_platform") -> logging.Logger:
    """Return a structured console + rotating file logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            LOGS_DIR / "ats_platform.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        pass

    logger.propagate = False
    return logger


def _enrich_profile_defaults(profile: dict[str, Any]) -> dict[str, Any]:
    """Ensure skill_whitelist and skill_equivalences are present on any loaded profile."""
    tech_skills = profile.get("technical_skills", {})
    if not isinstance(tech_skills, dict):
        tech_skills = {}

    if "skill_whitelist" not in profile or not isinstance(profile.get("skill_whitelist"), list):
        langs = tech_skills.get("whitelist_languages", [])
        systems = tech_skills.get("whitelist_systems", [])
        combined: list[str] = []
        for item in list(langs) + list(systems):
            s = str(item).strip()
            if s and s not in combined:
                combined.append(s)
        for extra in (
            "TensorFlow",
            "Keras",
            "Deep Learning",
            "Multiple Instance Learning",
            "CNNs",
            "Power BI",
        ):
            if extra not in combined:
                combined.append(extra)
        profile["skill_whitelist"] = combined

    if "skill_equivalences" not in profile or not isinstance(
        profile.get("skill_equivalences"), dict
    ):
        profile["skill_equivalences"] = {
            "c#": ["c#", "csharp", "c-sharp", ".net", "dotnet", "asp.net", "asp.net core"],
            ".net": [".net", "dotnet", ".net core", ".net 8", ".net 6", "c#", "asp.net core"],
            "asp.net core": ["asp.net core", "asp.net", "web api", "restful apis", ".net"],
            "python": ["python", "python3", "python 3", "py", "data pipelines"],
            "sql": [
                "sql",
                "t-sql",
                "tsql",
                "ms sql",
                "sql server",
                "microsoft sql server",
                "mysql",
                "relational databases",
                "rdbms",
            ],
            "microsoft sql server": ["sql server", "ms sql", "mssql", "t-sql", "sql"],
            "mysql": ["mysql", "sql", "relational databases"],
            "c++": ["c++", "cpp", "c/c++"],
            "c": ["c", "c/c++", "procedural programming", "systems programming"],
            "restful apis": [
                "rest",
                "restful",
                "rest api",
                "restful apis",
                "web api",
                "http api",
                "json api",
            ],
            "git": ["git", "github", "gitlab", "version control"],
            "linux": ["linux", "unix", "bash", "posix"],
            "tensorflow": [
                "tensorflow",
                "keras",
                "deep learning",
                "neural networks",
                "cnns",
                "machine learning",
                "computer vision",
                "ai",
            ],
            "deep learning": [
                "deep learning",
                "machine learning",
                "neural networks",
                "computer vision",
                "cnns",
                "multiple instance learning",
                "ai",
            ],
            "data pipelines": [
                "data pipelines",
                "etl",
                "data engineering",
                "data processing",
                "power bi",
            ],
        }

    return profile


def load_candidate_profile(demo_mode: bool = False) -> dict[str, Any]:
    """
    Load the candidate profile configuration.
    Fail-closed by default: raises FileNotFoundError if `config/candidate_profile.json`
    does not exist when `demo_mode=False`, preventing accidental fallback to demo identity
    during real CV/Cover Letter generation.
    """
    target_path = CANDIDATE_PROFILE_EXAMPLE_PATH if demo_mode else CANDIDATE_PROFILE_PATH
    if not target_path.is_file():
        raise FileNotFoundError(
            f"Candidate profile not found at '{target_path}'. "
            "Copy 'config/candidate_profile.example.json' to 'config/candidate_profile.json' "
            "or pass demo_mode=True for demonstration/CI runs."
        )
    data = json.loads(target_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid candidate profile JSON structure in '{target_path}'.")
    return _enrich_profile_defaults(data)


def load_evaluation_criteria(demo_mode: bool = False) -> dict[str, Any]:
    """Load deterministic & AI evaluation criteria (with fallback to example in CI/demo mode)."""
    if demo_mode or not EVALUATION_CRITERIA_PATH.is_file():
        target_path = EVALUATION_CRITERIA_EXAMPLE_PATH
    else:
        target_path = EVALUATION_CRITERIA_PATH

    if not target_path.is_file():
        raise FileNotFoundError(f"Evaluation criteria file not found at '{target_path}'.")
    data = json.loads(target_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid evaluation criteria JSON structure in '{target_path}'.")
    return data


_DEFAULT_NORTH_PT_LOCATIONS: tuple[str, ...] = (
    "porto",
    "braga",
    "aveiro",
    "vila real",
    "viana do castelo",
)
_CONFIG_SPACE_RE = re.compile(r"\s+")


def _normalize_config_token(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _CONFIG_SPACE_RE.sub(" ", ascii_only.lower()).strip()


@functools.lru_cache(maxsize=8)
def _load_north_portugal_locations_cached(path_str: str, mtime_ns: int) -> tuple[str, ...]:
    try:
        data = json.loads(Path(path_str).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _DEFAULT_NORTH_PT_LOCATIONS
    if not isinstance(data, dict):
        return _DEFAULT_NORTH_PT_LOCATIONS
    geo = data.get("geographic_rules")
    if not isinstance(geo, dict):
        return _DEFAULT_NORTH_PT_LOCATIONS
    raw_locations = geo.get("north_districts_portugal")
    if not isinstance(raw_locations, list):
        return _DEFAULT_NORTH_PT_LOCATIONS

    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_locations:
        token = _normalize_config_token(str(item))
        if token and token not in seen:
            seen.add(token)
            normalized.append(token)
    return tuple(normalized) if normalized else _DEFAULT_NORTH_PT_LOCATIONS


def get_north_portugal_locations(demo_mode: bool = False) -> tuple[str, ...]:
    """Return cached normalized Northern Portugal district/municipality tokens from criteria JSON."""
    target_path = (
        EVALUATION_CRITERIA_EXAMPLE_PATH
        if (demo_mode or not EVALUATION_CRITERIA_PATH.is_file())
        else EVALUATION_CRITERIA_PATH
    )
    if not target_path.is_file():
        return _DEFAULT_NORTH_PT_LOCATIONS
    try:
        mtime_ns = target_path.stat().st_mtime_ns
    except OSError:
        return _DEFAULT_NORTH_PT_LOCATIONS
    return _load_north_portugal_locations_cached(str(target_path), mtime_ns)


def get_gemini_min_local_score(criteria: dict[str, Any] | None = None) -> int:
    """Resolve the minimum local score required to escalate evaluation to Gemini Layer 3."""
    env_raw = os.environ.get("GEMINI_MIN_LOCAL_SCORE", "").strip()
    if env_raw:
        try:
            return max(0, min(100, int(env_raw)))
        except ValueError:
            pass
    if criteria is not None:
        raw_val = criteria.get("gemini_min_local_score")
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            return max(0, min(100, int(raw_val)))
        if isinstance(raw_val, str) and raw_val.strip():
            try:
                return max(0, min(100, int(raw_val.strip())))
            except ValueError:
                pass
    return 70


def is_gemini_search_grounding_enabled(criteria: dict[str, Any] | None = None) -> bool:
    """Resolve whether optional Gemini Google Search Grounding is enabled."""
    env_raw = os.environ.get("GEMINI_ENABLE_SEARCH_GROUNDING", "").strip().lower()
    if env_raw in ("1", "true", "yes", "on"):
        return True
    if env_raw in ("0", "false", "no", "off"):
        return False
    if criteria is not None:
        return bool(criteria.get("gemini_enable_search_grounding", False))
    return False


def get_gemini_max_calls_per_run(criteria: dict[str, Any] | None = None) -> int:
    """Resolve the maximum number of live Gemini API calls allowed per batch run."""
    env_raw = os.environ.get("GEMINI_MAX_CALLS_PER_RUN", "").strip()
    if env_raw:
        try:
            return max(0, int(env_raw))
        except ValueError:
            pass
    if criteria is not None:
        raw_val = criteria.get("gemini_max_calls_per_run")
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            return max(0, int(raw_val))
        if isinstance(raw_val, str) and raw_val.strip():
            try:
                return max(0, int(raw_val.strip()))
            except ValueError:
                pass
    return 25
