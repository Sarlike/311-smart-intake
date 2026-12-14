"""Catalog enrichment: batches, resume, and ignoring unknown ids."""
import pandas as pd

from build.enrich_catalog import enrich
from intake.catalog import Option
from intake.llm import FakeClient, FallbackChain


def catalog(n):
    return {f"o{i:03d}": Option(f"o{i:03d}", "T", f"D{i}", "A", "Agency", 1, 1, 1, 2, 3)
            for i in range(1, n + 1)}


def answer(ids):
    return {"descriptions": {i: f"plain {i}" for i in ids}}


def test_batches_and_writes(tmp_path):
    cat = catalog(120)
    ids = list(cat)
    fake = FakeClient([answer(ids[:50]), answer(ids[50:100]), answer(ids[100:] + ["o999"])])
    out = tmp_path / "d.csv"
    done = enrich(cat, FallbackChain([fake]), out, batch=50)
    assert done == 120 and len(fake.calls) == 3
    df = pd.read_csv(out, dtype=str)
    assert len(df) == 120 and "o999" not in set(df.id)


def test_resume_skips_done(tmp_path):
    cat = catalog(60)
    out = tmp_path / "d.csv"
    pd.DataFrame({"id": list(cat)[:50], "description": "x"}).to_csv(out, index=False)
    fake = FakeClient([answer(list(cat)[50:])])
    assert enrich(cat, FallbackChain([fake]), out, batch=50) == 60
    assert len(fake.calls) == 1 and "o051" in fake.calls[0][1]
