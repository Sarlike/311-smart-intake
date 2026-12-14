"""Rank the option catalog against a resident's description and keep the top k."""
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from intake.catalog import Option, card_text
from intake.config import EMBED_MODEL, EMBEDDINGS_PATH, SHORTLIST_K, SHORTLISTER

Ranked = list[tuple[str, float]]


class Shortlister(Protocol):
    def rank(self, text: str, k: int = SHORTLIST_K) -> Ranked: ...


def _top_k(ids: list[str], scores: np.ndarray, k: int) -> Ranked:
    order = np.argsort(-scores, kind="stable")[:k]
    return [(ids[i], float(scores[i])) for i in order]


class TfidfShortlister:
    """Word and character n-gram TF-IDF over option cards (handles typos reasonably)."""

    def __init__(self, catalog: dict[str, Option]):
        self.ids = list(catalog)
        self.vectorizer = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ]
        )
        self.matrix = self.vectorizer.fit_transform([card_text(catalog[i]) for i in self.ids])

    def rank(self, text: str, k: int = SHORTLIST_K) -> Ranked:
        query = self.vectorizer.transform([text])
        scores = (self.matrix @ query.T).toarray().ravel()
        return _top_k(self.ids, scores, k)


def embed_texts(texts: list[str], model_name: str = EMBED_MODEL) -> np.ndarray:
    """Normalized sentence embeddings from a small ONNX model (no torch)."""

    model = _embedding_model(model_name)
    vectors = np.array(list(model.embed(texts)), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


_MODELS: dict = {}


def _embedding_model(model_name: str):
    from fastembed import TextEmbedding

    if model_name not in _MODELS:
        _MODELS[model_name] = TextEmbedding(model_name)
    return _MODELS[model_name]


class EmbeddingShortlister:
    def __init__(
        self,
        catalog: dict[str, Option],
        embeddings_path: Path = EMBEDDINGS_PATH,
        model_name: str = EMBED_MODEL,
    ):
        self.ids = list(catalog)
        self.model_name = model_name
        self.vectors = np.load(embeddings_path)
        if len(self.vectors) != len(self.ids):
            raise ValueError("option embeddings are out of date; run build/embed_catalog.py")

    def rank(self, text: str, k: int = SHORTLIST_K) -> Ranked:
        query = embed_texts([text], self.model_name)[0]
        return _top_k(self.ids, self.vectors @ query, k)


def with_forced(ranked: Ranked, forced: str | None, k: int) -> Ranked:
    """Put a forced option (from the photo check) first, keeping k items without duplicates."""
    if forced is None:
        return ranked[:k]
    rest = [(i, s) for i, s in ranked if i != forced]
    top = max((s for _, s in ranked), default=1.0)
    return [(forced, top)] + rest[: k - 1]


def make_shortlister(catalog: dict[str, Option]) -> Shortlister:
    if SHORTLISTER == "embedding":
        return EmbeddingShortlister(catalog)
    return TfidfShortlister(catalog)


def recall_at_k(shortlister: Shortlister, cases: pd.DataFrame, k: int = SHORTLIST_K) -> float:
    """Share of in-scope cases whose expected (or an acceptable) option is in the top k."""
    hits, total = 0, 0
    for row in cases.itertuples(index=False):
        if not row.expected_id:
            continue
        wanted = {row.expected_id, *[i for i in row.acceptable_ids.split(";") if i]}
        found = {i for i, _ in shortlister.rank(row.text, k)}
        hits += bool(wanted & found)
        total += 1
    return hits / total if total else 0.0
