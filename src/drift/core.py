from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import io
from math import sqrt
from pathlib import Path
from typing import Protocol
import warnings


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]:
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._fallback = HashingEmbedder()
        self._disabled = False

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self._disabled:
            return self._fallback.encode(texts)
        try:
            if self._model is None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with io.StringIO() as sink:
                        from contextlib import redirect_stderr

                        with redirect_stderr(sink):
                            from sentence_transformers import SentenceTransformer

                            self._model = SentenceTransformer(self.model_name)
            vectors = self._model.encode(texts, normalize_embeddings=True)
            return [list(map(float, vector)) for vector in vectors]
        except Exception:
            self._disabled = True
            return self._fallback.encode(texts)


class HashingEmbedder:
    """Deterministic fallback for tests and dependency-light smoke runs."""

    def __init__(self, dimensions: int = 64) -> None:
        self.dimensions = dimensions

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(text) for text in texts]

    def _encode_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            slot = sum(ord(char) for char in token) % self.dimensions
            vector[slot] += 1.0
        length = sqrt(sum(value * value for value in vector)) or 1.0
        return [value / length for value in vector]


@dataclass
class SectionDrift:
    index: int
    before: str
    after: str
    text_similarity: float
    semantic_similarity: float
    classification: str
    summary: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class DocumentDrift:
    sections: list[SectionDrift]

    def to_dict(self) -> dict[str, object]:
        return {"sections": [section.to_dict() for section in self.sections]}


def split_sections(text: str) -> list[str]:
    blocks = [block.strip() for block in text.replace("\r\n", "\n").split("\n\n")]
    sections = [block for block in blocks if block]
    if sections:
        return sections
    return [line.strip() for line in text.splitlines() if line.strip()]


def text_similarity(before: str, after: str) -> float:
    return SequenceMatcher(None, before, after).ratio()


def cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = sqrt(sum(a * a for a in left)) or 1.0
    right_norm = sqrt(sum(b * b for b in right)) or 1.0
    return numerator / (left_norm * right_norm)


def classify_change(text_score: float, semantic_score: float, before: str, after: str) -> tuple[str, str]:
    if before == after:
        return "unchanged", "Text and meaning are unchanged."
    if has_polarity_flip(before, after):
        return "meaning_shift", "A small wording change flipped the polarity of the statement."
    if text_score >= 0.8 and semantic_score <= 0.65:
        return "meaning_shift", "Wording barely moved, but the semantics changed sharply."
    if text_score <= 0.55 and semantic_score >= 0.85:
        return "wording_only", "Wording changed a lot, but the underlying meaning stayed aligned."
    if not before or not after:
        return "structural_change", "A section was added or removed."
    return "mixed_change", "Both wording and meaning moved together."


def has_polarity_flip(before: str, after: str) -> bool:
    before_tokens = before.lower().replace(".", "").split()
    after_tokens = after.lower().replace(".", "").split()
    negations = {"not", "never", "no", "cannot", "can't", "won't", "disable", "disabled", "unsafe"}
    antonyms = {
        ("safe", "unsafe"),
        ("enabled", "disabled"),
        ("allow", "deny"),
        ("approve", "block"),
        ("increase", "decrease"),
    }
    before_only = set(before_tokens) - set(after_tokens)
    after_only = set(after_tokens) - set(before_tokens)
    if before_only and after_only:
        for left in before_only:
            for right in after_only:
                if (left, right) in antonyms or (right, left) in antonyms:
                    return True
                if right == f"un{left}" or left == f"un{right}":
                    return True
    return bool((before_only ^ after_only) & negations)


def pair_sections(before_sections: list[str], after_sections: list[str]) -> list[tuple[str, str]]:
    max_len = max(len(before_sections), len(after_sections))
    pairs = []
    for index in range(max_len):
        before = before_sections[index] if index < len(before_sections) else ""
        after = after_sections[index] if index < len(after_sections) else ""
        pairs.append((before, after))
    return pairs


def analyze_documents(before_text: str, after_text: str, embedder: Embedder | None = None) -> DocumentDrift:
    before_sections = split_sections(before_text)
    after_sections = split_sections(after_text)
    pairs = pair_sections(before_sections, after_sections)
    backend = embedder or SentenceTransformerEmbedder()
    vectors = backend.encode([text or "<empty>" for pair in pairs for text in pair])

    results: list[SectionDrift] = []
    for index, (before, after) in enumerate(pairs):
        left_vector = vectors[index * 2]
        right_vector = vectors[index * 2 + 1]
        text_score = text_similarity(before, after)
        semantic_score = cosine_similarity(left_vector, right_vector)
        classification, summary = classify_change(text_score, semantic_score, before, after)
        results.append(
            SectionDrift(
                index=index,
                before=before,
                after=after,
                text_similarity=round(text_score, 4),
                semantic_similarity=round(semantic_score, 4),
                classification=classification,
                summary=summary,
            )
        )
    return DocumentDrift(sections=results)


def analyze_paths(before_path: str, after_path: str, embedder: Embedder | None = None) -> DocumentDrift:
    before_text = Path(before_path).read_text(encoding="utf-8")
    after_text = Path(after_path).read_text(encoding="utf-8")
    return analyze_documents(before_text, after_text, embedder=embedder)
