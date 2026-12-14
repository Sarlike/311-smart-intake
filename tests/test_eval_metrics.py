"""Scoring of evaluation runs."""
import pandas as pd
import pytest

from eval.run_classification import CachingChain, score_method
from intake.catalog import Option
from intake.llm import FakeClient, FallbackChain, LLMUnavailable


def opt(i, ctype, agency="DOT"):
    return Option(i, ctype, f"d{i}", agency, agency, 1.0, 1000, 1, 2, 3)


CATALOG = {o.id: o for o in [opt("o1", "Street"), opt("o2", "Street"), opt("o3", "Noise", "NYPD"),
                             opt("o4", "Water", "DEP")]}
CASES = pd.DataFrame({
    "case_id": ["a", "b", "c", "d"],
    "expected_id": ["o1", "o3", "o4", ""],
    "acceptable_ids": ["", "", "o2", ""],
    "no_fit_reason": ["", "", "", "not_311"],
})


def test_score_method_llm():
    rows = pd.DataFrame({
        "case_id": ["a", "b", "c", "d"],
        "pred_id": ["o1", "o1", "o2", ""],
        "top3_ids": ["o1", "o1;o3", "o2;o4", ""],
        "shortlist_ids": ["o1;o2", "o1;o3", "o2", ""],
        "no_fit_pred": ["", "", "", "not_311"],
        "asked_followup": [False, True, False, False],
        "invented": [0, 1, 0, -1],
    })
    s = score_method(rows, CASES, CATALOG, llm=True)
    assert s["n_in_scope"] == 3
    assert s["top1_strict"] == pytest.approx(1 / 3)
    assert s["top1"] == pytest.approx(2 / 3)          # c: o2 is acceptable
    assert s["top3"] == pytest.approx(1.0)
    assert s["type_top1"] == pytest.approx(1.0 / 3 + 1 / 3)  # a ok, c: Street vs Water(o4)/Street(o2 acc)
    assert s["agency_top1"] == pytest.approx(2 / 3)
    assert s["recall_at_15"] == pytest.approx(1.0)
    assert s["followup_rate"] == pytest.approx(1 / 4)
    assert s["no_fit_recall"] == 1.0 and s["no_fit_precision"] == 1.0
    assert s["false_rejection_rate"] == 0.0
    assert s["invented_rate"] == pytest.approx(1 / 3)  # 3 reports checked, 1 with an invented detail


def test_caching_chain_reuses_answers_and_counts_failures(tmp_path):
    fake = FakeClient([{"x": 1}, LLMUnavailable("quota")])
    chain = CachingChain(FallbackChain([fake]), tmp_path, pause=0)
    assert chain.complete_json("s", "u") == {"x": 1}
    assert chain.complete_json("s", "u") == {"x": 1}   # cached, no second call
    assert len(fake.calls) == 1
    with pytest.raises(LLMUnavailable):
        chain.complete_json("s", "other")
    assert chain.failures == 1


def test_fallback_is_scored_not_treated_as_quota(tmp_path):
    from eval.run_classification import run_llm

    cases = pd.DataFrame({"case_id": ["a"], "text": ["pothole here"], "zip": ["11229"],
                          "address": [""], "resident_knows": [""]})

    class Short:
        def rank(self, text, k=15):
            return [(i, 1.0) for i in list(CATALOG)[:k]]

    fake = FakeClient([{"bad": 1}, {"bad": 2}])
    llm = CachingChain(FallbackChain([fake]), tmp_path, pause=0)
    rows = run_llm("llm", cases, CATALOG, llm, None, Short())
    assert rows[0]["pred_id"] == "" and rows[0]["status"] == "fallback"
    assert rows[0]["top3_ids"] == "o1;o2;o3"


def test_resident_knows_true_situation_in_plain_words(tmp_path):
    from eval.run_classification import resident_facts

    cat = {"o1": Option("o1", "Missed Collection", "Recycling - Paper", "DSNY", "Sanitation",
                        1, 1, 1, 2, 3, description="Paper recycling was not picked up.")}
    row = pd.Series({"resident_knows": "It was Tuesday.", "expected_id": "o1"})
    facts = resident_facts(row, cat)
    assert facts == "It was Tuesday. Paper recycling was not picked up."
    assert "Missed Collection" not in facts and "o1" not in facts
    empty = pd.Series({"resident_knows": "", "expected_id": ""})
    assert resident_facts(empty, cat) == "nothing more"
