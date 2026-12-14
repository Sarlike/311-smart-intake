"""Predict how long a 311 request will take to resolve, and compare the resident's area."""
import json
import math
from dataclasses import dataclass
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd

from intake.catalog import Option
from intake.config import RESOLUTION_CATEGORIES_PATH, RESOLUTION_MODEL_PATHS

MIN_MODEL_ROWS = 500  # fewer training rows for a category -> use its own history instead
MAX_RATIO = 4.0  # model median more than 4x away from the category's history -> use history
FEATURES = ["complaint_type", "descriptor", "agency", "zip", "borough", "hour", "weekday", "month"]
CATEGORICAL = ["complaint_type", "descriptor", "agency", "zip", "borough"]


@dataclass
class ResolutionEstimate:
    p25_h: float
    p50_h: float
    p75_h: float
    typical_h: float | None
    label: str
    source: str = "model"  # "model" or "history"


def pair_key(complaint_type: str, descriptor: str) -> str:
    return f"{complaint_type}|{(descriptor or '(none)').lower()}"


def features(complaint_type, descriptor, agency, zip_code, borough, created: datetime) -> dict:
    """Feature row; descriptor is lower-cased so spelling variants share one category."""
    return {
        "complaint_type": complaint_type,
        "descriptor": (descriptor or "(none)").lower(),
        "agency": agency,
        "zip": zip_code,
        "borough": borough,
        "hour": created.hour,
        "weekday": created.weekday(),
        "month": created.month,
    }


def to_frame(rows: pd.DataFrame | list[dict], categories: dict[str, list[str]]) -> pd.DataFrame:
    """Apply the training categories; unseen values become NaN, which LightGBM handles."""
    df = pd.DataFrame(rows)[FEATURES].copy()
    for col in CATEGORICAL:
        known = df[col].where(df[col].isin(categories[col]))
        df[col] = pd.Categorical(known, categories=categories[col])
    return df


class ResolutionModel:
    def __init__(self, boosters: dict[float, lgb.Booster], categories: dict[str, list[str]],
                 pair_counts: dict[str, int] | None = None):
        self.boosters = boosters
        self.categories = categories
        self.pair_counts = pair_counts or {}

    @classmethod
    def load(cls) -> "ResolutionModel":
        boosters = {q: lgb.Booster(model_file=str(p)) for q, p in RESOLUTION_MODEL_PATHS.items()}
        categories = json.loads(RESOLUTION_CATEGORIES_PATH.read_text(encoding="utf-8"))
        pair_counts = categories.pop("pair_counts", {})
        return cls(boosters, categories, pair_counts)

    def predict(self, option: Option, zip_code: str, borough: str, created: datetime
                ) -> ResolutionEstimate:
        typical = None if math.isnan(option.p50_hours) else option.p50_hours
        history = ResolutionEstimate(
            option.p25_hours, option.p50_hours, option.p75_hours, typical_h=typical,
            label=format_range(option.p25_hours, option.p75_hours), source="history",
        )
        seen = self.pair_counts.get(pair_key(option.complaint_type, option.descriptor), 0)
        if seen < MIN_MODEL_ROWS and typical is not None:
            return history
        row = features(option.complaint_type, option.descriptor, option.agency, zip_code,
                       borough, created)
        frame = to_frame([row], self.categories)
        hours = sorted(float(np.exp(self.boosters[q].predict(frame)[0])) for q in (0.25, 0.5, 0.75))
        if typical and not 1 / MAX_RATIO <= hours[1] / max(typical, 0.01) <= MAX_RATIO:
            return history
        return ResolutionEstimate(*hours, typical_h=typical, label=format_range(hours[0], hours[2]))


def _unit(hi_h: float) -> tuple[float, str, str]:
    if hi_h < 48:
        return 1, "hour", "hours"
    if hi_h < 60 * 24:
        return 24, "day", "days"
    return 24 * 30, "month", "months"


def format_range(lo_h: float, hi_h: float) -> str:
    """Plain-language range such as '6–20 hours' or '1–3 days', in the unit of the top end."""
    if hi_h < 1:
        return "under an hour"
    size, one, many = _unit(hi_h)
    lo, hi = round(lo_h / size), max(1, round(hi_h / size))
    if lo < 1:
        return f"under {'an' if one == 'hour' else 'a'} {one} to {hi} {many if hi > 1 else one}"
    if lo >= hi:
        return f"about {hi} {many if hi > 1 else one}"
    return f"{lo}–{hi} {many}"


def area_comparison(zip_code: str, zips: pd.DataFrame) -> str | None:
    """How long the resident's area waits vs the city for the same problems (wait index)."""
    if zip_code not in zips.index:
        return None
    row = zips.loc[zip_code]
    if pd.isna(row["wait_index"]):
        return None
    name = row.get("neighborhood")
    place = f"{name}, {zip_code}" if isinstance(name, str) and name else f"ZIP {zip_code}"
    diff = row["wait_index"] - 1
    if abs(diff) < 0.05:
        compare = "about the same as"
    elif diff > 0:
        compare = f"{round(diff * 100)}% longer than"
    else:
        compare = f"{round(-diff * 100)}% less than"
    return f"Your area ({place}) waits {compare} the city for the same problems."
