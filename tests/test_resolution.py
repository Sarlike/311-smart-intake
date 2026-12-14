"""Resolution-time estimates: range wording, area comparison and the trained models."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from intake.catalog import load_catalog
from intake.resolution import ResolutionModel, area_comparison, format_range


@pytest.mark.parametrize(
    "lo,hi,expected",
    [
        (0.2, 0.5, "under an hour"),
        (0.4, 3.2, "under an hour to 3 hours"),
        (6.2, 19.8, "6–20 hours"),
        (5.0, 5.0, "about 5 hours"),
        (30, 80, "1–3 days"),
        (10, 100, "under a day to 4 days"),
        (70 * 24, 200 * 24, "2–7 months"),
        (24 * 3, 24 * 3, "about 3 days"),
    ],
)
def test_format_range(lo, hi, expected):
    assert format_range(lo, hi) == expected


ZIPS = pd.DataFrame(
    {
        "neighborhood": ["Sheepshead Bay", "Chelsea", "Astoria", None, "Nowhere"],
        "wait_index": [1.56, 0.80, 1.03, 1.20, np.nan],
    },
    index=["11229", "10001", "11104", "11999", "10999"],
)


def test_area_comparison_wording():
    assert area_comparison("11229", ZIPS) == (
        "Your area (Sheepshead Bay, 11229) waits 56% longer than the city for the same problems."
    )
    assert area_comparison("10001", ZIPS) == (
        "Your area (Chelsea, 10001) waits 20% less than the city for the same problems."
    )
    assert area_comparison("11104", ZIPS) == (
        "Your area (Astoria, 11104) waits about the same as the city for the same problems."
    )
    assert area_comparison("11999", ZIPS).startswith("Your area (ZIP 11999) waits 20% longer")
    assert area_comparison("10999", ZIPS) is None
    assert area_comparison("12345", ZIPS) is None


@pytest.fixture(scope="module")
def model():
    return ResolutionModel.load()


@pytest.fixture(scope="module")
def option():
    return next(o for o in load_catalog().values() if o.label == "Street Condition / Pothole")


def test_predict_unseen_zip_still_returns(model, option):
    est = model.predict(option, "00000", "NOWHERE", datetime(2026, 12, 14, 9))
    assert est.p25_h > 0 and est.label


def test_predict_monotone(model, option):
    est = model.predict(option, "11229", "BROOKLYN", datetime(2026, 12, 14, 9))
    assert est.p25_h <= est.p50_h <= est.p75_h
    assert est.typical_h == pytest.approx(option.p50_hours)


def test_sparse_pairs_use_their_own_history(option):
    model = ResolutionModel.load()
    model.pair_counts = {}  # pretend the model never saw this category
    est = model.predict(option, "11229", "BROOKLYN", datetime(2026, 12, 14, 9))
    assert (est.p25_h, est.p50_h, est.p75_h) == pytest.approx(
        (option.p25_hours, option.p50_hours, option.p75_hours)
    )
    assert est.source == "history"


def test_renamed_water_category_gets_a_sane_estimate(model):
    water = next(o for o in load_catalog().values()
                 if o.label == "Water Maintenance / Water Main Break")
    est = model.predict(water, "11211", "BROOKLYN", datetime(2026, 12, 14, 9))
    assert est.p50_h < 24 * 30  # under a month; the history median is ~2 hours


def test_model_far_from_history_is_not_trusted(option, monkeypatch):
    model = ResolutionModel.load()
    model.pair_counts = {k: 10**6 for k in model.pair_counts} | {
        "Street Condition|pothole": 10**6}

    class Wild:
        def predict(self, frame):
            return np.array([np.log(option.p50_hours * 10)])

    monkeypatch.setattr(model, "boosters", {q: Wild() for q in (0.25, 0.5, 0.75)})
    est = model.predict(option, "11229", "BROOKLYN", datetime(2026, 12, 14, 9))
    assert est.source == "history"
    assert est.p50_h == pytest.approx(option.p50_hours)
