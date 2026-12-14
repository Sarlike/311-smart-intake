"""Shortlisters rank the catalog against a resident's description."""
import pandas as pd
import pytest

from intake.catalog import load_catalog
from intake.shortlist import TfidfShortlister, recall_at_k, with_forced


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def tfidf(catalog):
    return TfidfShortlister(catalog)


def _id(catalog, ctype, desc):
    return next(o.id for o in catalog.values() if (o.complaint_type, o.descriptor) == (ctype, desc))


def test_tfidf_finds_pothole(catalog, tfidf):
    pothole = _id(catalog, "Street Condition", "Pothole")
    top5 = [i for i, _ in tfidf.rank("big pothole in the road on my block", k=5)]
    assert pothole in top5


def test_rank_returns_k_sorted(tfidf):
    ranked = tfidf.rank("loud music from the neighbors", k=15)
    assert len(ranked) == 15
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)
    assert len({i for i, _ in ranked}) == 15


def test_with_forced_keeps_k_and_dedupes():
    ranked = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    assert [i for i, _ in with_forced(ranked, "x", 3)] == ["x", "a", "b"]
    assert [i for i, _ in with_forced(ranked, "b", 3)] == ["b", "a", "c"]
    assert with_forced(ranked, None, 3) == ranked


class _Fixed:
    def __init__(self, ids):
        self.ids = ids

    def rank(self, text, k=15):
        return [(i, 1.0) for i in self.ids[:k]]


def test_recall_counts_acceptable_ids():
    cases = pd.DataFrame(
        {
            "text": ["a", "b", "c"],
            "expected_id": ["o001", "o002", ""],
            "acceptable_ids": ["", "o003", ""],
            "no_fit_reason": ["", "", "not_311"],
        }
    )
    # o001 found; o002 missing but acceptable o003 found; no-fit case is skipped.
    assert recall_at_k(_Fixed(["o001", "o003"]), cases, k=2) == 1.0
    assert recall_at_k(_Fixed(["o009"]), cases, k=2) == 0.0


def test_embedding_shortlister_finds_pothole(catalog):
    from intake.shortlist import EmbeddingShortlister

    pothole = _id(catalog, "Street Condition", "Pothole")
    top5 = [i for i, _ in EmbeddingShortlister(catalog).rank("big hole in the road", k=5)]
    assert pothole in top5
