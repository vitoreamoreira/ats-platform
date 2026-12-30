from __future__ import annotations

import math
import re
import threading
from typing import Any

from ats_platform.core.config import get_logger
from ats_platform.core.schemas import RoleArchetype
from ats_platform.core.text_cleaner import normalize_text
from ats_platform.domain.rules import classify_role_archetype

logger = get_logger("ats_platform.semantic")

_ARCHETYPE_ANCHORS: dict[RoleArchetype, str] = {
    RoleArchetype.DOTNET_BACKEND: (
        "Junior C# .NET Backend Software Engineer developing ASP.NET Core RESTful APIs, "
        "SQL Server relational databases, clean object-oriented architecture, Git, and agile systems."
    ),
    RoleArchetype.AI_DATA_VISION: (
        "Junior AI Machine Learning Data Engineer working with Python, TensorFlow, Keras, "
        "Deep Learning, Computer Vision, CNNs, data pipelines, SQL, and Power BI analytics."
    ),
    RoleArchetype.PYTHON_BACKEND_SYSTEMS: (
        "Junior Python Backend or C/C++ Systems Engineer building Linux backend services, "
        "FastAPI RESTful APIs, SQL databases, distributed systems, and reliable data pipelines."
    ),
    RoleArchetype.GENERAL_SOFTWARE_ENG: (
        "Graduate Software Engineer Junior Developer building backend APIs, relational databases, "
        "clean maintainable code in C#, Python, C++, SQL, Linux, and Git."
    ),
}

_TOKEN_RE = re.compile(r"[a-z0-9+#.]{2,}")


class SemanticMatcher:
    """
    Dense multilingual embedding matcher (`paraphrase-multilingual-MiniLM-L12-v2`)
    with deterministic keyword cosine fallback for offline / CI environments.
    """

    MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Any = None
        self._model_checked = False
        self._anchor_vectors: dict[RoleArchetype, list[float]] = {}

    def _ensure_model(self, allow_remote: bool = False) -> Any:
        if self._model_checked:
            return self._model
        with self._lock:
            if self._model_checked:
                return self._model
            self._model_checked = True
            try:
                from sentence_transformers import SentenceTransformer

                try:
                    model = SentenceTransformer(self.MODEL_NAME, local_files_only=True)
                except Exception:
                    if not allow_remote:
                        raise
                    model = SentenceTransformer(self.MODEL_NAME)

                self._model = model
                for archetype, anchor in _ARCHETYPE_ANCHORS.items():
                    vec = model.encode(anchor, normalize_embeddings=True)
                    self._anchor_vectors[archetype] = [float(x) for x in vec.tolist()]
                logger.info("Loaded SentenceTransformer model '%s'.", self.MODEL_NAME)
            except Exception as exc:
                logger.info("Using deterministic lexical fallback for semantic matching (%s).", exc)
                self._model = None
        return self._model

    @staticmethod
    def _lexical_cosine(text_a: str, text_b: str) -> float:
        tokens_a = _TOKEN_RE.findall(normalize_text(text_a))
        tokens_b = _TOKEN_RE.findall(normalize_text(text_b))
        if not tokens_a or not tokens_b:
            return 0.0
        freq_a: dict[str, int] = {}
        freq_b: dict[str, int] = {}
        for tok in tokens_a:
            freq_a[tok] = freq_a.get(tok, 0) + 1
        for tok in tokens_b:
            freq_b[tok] = freq_b.get(tok, 0) + 1
        dot = sum(freq_a[k] * freq_b.get(k, 0) for k in freq_a)
        norm_a = math.sqrt(sum(v * v for v in freq_a.values()))
        norm_b = math.sqrt(sum(v * v for v in freq_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        raw = dot / (norm_a * norm_b)
        return round(max(0.0, min(1.0, raw * 1.45)), 4)

    def match(
        self,
        title: str,
        description: str,
        allow_remote_model: bool = False,
    ) -> tuple[float, RoleArchetype]:
        """Compute semantic similarity (0.0 - 1.0) and best RoleArchetype."""
        snippet = f"{title}\n{description[:1800]}".strip()
        model = self._ensure_model(allow_remote=allow_remote_model)
        heuristic_archetype = classify_role_archetype(title, "", description)

        if model is not None and self._anchor_vectors:
            try:
                job_vec = model.encode(snippet, normalize_embeddings=True).tolist()
                best_arch = heuristic_archetype
                best_sim = -1.0
                for arch, anchor_vec in self._anchor_vectors.items():
                    sim = sum(float(a) * float(b) for a, b in zip(job_vec, anchor_vec, strict=True))
                    if sim > best_sim:
                        best_sim = sim
                        best_arch = arch
                clamped = round(max(0.0, min(1.0, (best_sim + 0.15) / 1.15)), 4)
                return clamped, best_arch
            except Exception:
                pass

        best_arch = heuristic_archetype
        best_sim = 0.0
        for arch, anchor in _ARCHETYPE_ANCHORS.items():
            sim = self._lexical_cosine(snippet, anchor)
            if sim > best_sim:
                best_sim = sim
                best_arch = arch
        if heuristic_archetype != RoleArchetype.GENERAL_SOFTWARE_ENG:
            best_arch = heuristic_archetype
        return max(0.25 if snippet else 0.0, best_sim), best_arch

    def match_batch(
        self,
        items: list[tuple[str, str]],
        use_embeddings: bool = True,
    ) -> list[tuple[float, RoleArchetype]]:
        """Vectorized batch semantic similarity for fast database recalibration."""
        if not items:
            return []
        model = self._ensure_model(allow_remote=False) if use_embeddings else None
        snippets = [f"{t}\n{d[:1200]}".strip() for t, d in items]

        if model is not None and self._anchor_vectors:
            try:
                vecs = model.encode(snippets, batch_size=128, normalize_embeddings=True)
                results: list[tuple[float, RoleArchetype]] = []
                for (title, desc), vec in zip(items, vecs, strict=True):
                    vec_list = vec.tolist()
                    best_arch = classify_role_archetype(title, "", desc)
                    best_sim = -1.0
                    for arch, anchor_vec in self._anchor_vectors.items():
                        sim = sum(
                            float(a) * float(b) for a, b in zip(vec_list, anchor_vec, strict=True)
                        )
                        if sim > best_sim:
                            best_sim = sim
                            best_arch = arch
                    clamped = round(max(0.0, min(1.0, (best_sim + 0.15) / 1.15)), 4)
                    results.append((clamped, best_arch))
                return results
            except Exception:
                pass

        out: list[tuple[float, RoleArchetype]] = []
        for (title, desc), snippet in zip(items, snippets, strict=True):
            best_arch = classify_role_archetype(title, "", desc)
            best_sim = 0.0
            for arch, anchor in _ARCHETYPE_ANCHORS.items():
                sim = self._lexical_cosine(snippet, anchor)
                if sim > best_sim:
                    best_sim = sim
                    best_arch = arch
            out.append((max(0.25 if snippet else 0.0, best_sim), best_arch))
        return out


_MATCHER_SINGLETON = SemanticMatcher()


def compute_semantic_match(
    title: str,
    description: str,
    allow_remote_model: bool = False,
) -> tuple[float, RoleArchetype]:
    """Module-level convenience wrapper using the singleton SemanticMatcher."""
    return _MATCHER_SINGLETON.match(title, description, allow_remote_model=allow_remote_model)


def compute_semantic_match_batch(
    items: list[tuple[str, str]],
    use_embeddings: bool = True,
) -> list[tuple[float, RoleArchetype]]:
    """Batch semantic matching wrapper."""
    return _MATCHER_SINGLETON.match_batch(items, use_embeddings=use_embeddings)
