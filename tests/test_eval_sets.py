"""The hand-written evaluation sets are valid, separate and frozen."""
import pandas as pd
import pytest

from eval import freeze
from intake.config import EVAL_DIR, OPTIONS_PATH, ZIPS_PATH

STYLES = {"short_angry", "rambling", "misspelled", "non_native", "multi_issue", "plain"}
REASONS = {"emergency", "not_311", "not_in_catalog"}


def _load(name):
    return pd.read_csv(EVAL_DIR / f"{name}_cases.csv", dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def sets():
    return {"test": _load("test"), "dev": _load("dev")}


def _ids(cell):
    return [x for x in cell.split(";") if x]


def test_ids_exist_in_catalog(sets):
    known = set(pd.read_parquet(OPTIONS_PATH).id)
    for df in sets.values():
        for _, row in df.iterrows():
            ids = _ids(row.expected_id) + _ids(row.acceptable_ids)
            assert all(i in known for i in ids), row.case_id
            assert bool(row.expected_id) != bool(row.no_fit_reason), row.case_id
            assert row.no_fit_reason in REASONS | {""}


def test_sizes(sets):
    assert 190 <= len(sets["test"]) <= 215
    assert 35 <= len(sets["dev"]) <= 45


def test_no_fit_share(sets):
    for df in sets.values():
        share = (df.no_fit_reason != "").mean()
        assert 0.08 <= share <= 0.12


def test_styles(sets):
    counts = sets["test"]["style"].value_counts()
    assert set(counts.index) == STYLES
    assert counts.min() >= 15


def test_zips_known(sets):
    known = set(pd.read_parquet(ZIPS_PATH).zip)
    for df in sets.values():
        assert set(df.zip) <= known


def test_sets_do_not_overlap(sets):
    assert not set(sets["test"].text) & set(sets["dev"].text)
    assert sets["test"].case_id.is_unique and sets["dev"].case_id.is_unique


def test_test_set_frozen():
    assert freeze.check()
