"""Train the resolution-time quantile models on the 311 warehouse and evaluate them.

    python build/train_resolution.py

Train: kpi-eligible requests created before 2026-03-01 (up to 3M sampled).
Test: requests created 2026-03-01 to 2026-09-08, ending 90+ days before the data's end
(2026-12-07) so slow requests have had time to close.
The reported metrics come from that time split. The shipped models are then refit on all
requests created before 2026-09-08, because the city introduced new category names in mid-2026
that barely appear before March. Categories with under 500 training rows fall back to their
own historical quartiles in the app.
Writes models/resolution_p{25,50,75}.txt, models/resolution_categories.json and
eval/results/resolution_metrics.json.
"""
import json
import sys
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intake.config import (
    EVAL_DIR,
    RESOLUTION_CATEGORIES_PATH,
    RESOLUTION_MODEL_PATHS,
    WAREHOUSE_PATH,
)
from intake.resolution import CATEGORICAL, FEATURES, pair_key, to_frame

TRAIN_END = "2026-03-01"
TEST_START, TEST_END = "2026-03-01", "2026-09-08"
MAX_TRAIN = 3_000_000
SEED = 42
QUANTILES = (0.25, 0.5, 0.75)
PARAMS = {
    "learning_rate": 0.08,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "max_cat_to_onehot": 8,
    "cat_smooth": 20,
    "feature_fraction": 0.9,
    "verbose": -1,
    "seed": SEED,
}
ROUNDS = 400

QUERY = """
select complaint_type, lower(coalesce(descriptor, '(none)')) as descriptor, agency, zip, borough,
       hour(created_at) as hour, dayofweek(created_at) as dow, month(created_at) as month,
       greatest(resolution_hours, 0.1) as hours
from fct_service_requests
where is_kpi_eligible and created_at >= cast($start as timestamp)
  and created_at < cast($end as timestamp)
"""


def load(con, start: str, end: str) -> pd.DataFrame:
    df = con.execute(QUERY, {"start": start, "end": end}).df()
    df["weekday"] = (df.pop("dow") + 6) % 7  # duckdb: Sunday=0; Python: Monday=0
    return df


def pinball(y: np.ndarray, pred: np.ndarray, q: float) -> float:
    diff = y - pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def group_quantiles(train: pd.DataFrame, test: pd.DataFrame, keys: list[str]) -> dict:
    """Baseline: training-period quantiles of log hours for the same group (global if unseen)."""
    log = np.log(train["hours"])
    out = {}
    for q in QUANTILES:
        table = log.groupby([train[k] for k in keys]).quantile(q).rename("b").reset_index()
        merged = test[keys].merge(table, on=keys, how="left")["b"]
        out[q] = merged.fillna(log.quantile(q)).to_numpy()
    return out


def scores(y_log: np.ndarray, preds: dict) -> dict:
    lo, mid, hi = (np.sort(np.stack([preds[q] for q in QUANTILES]), axis=0))
    return {
        "pinball_log": {str(q): round(pinball(y_log, preds[q], q), 4) for q in QUANTILES},
        "coverage_p25_p75": round(float(np.mean((y_log >= lo) & (y_log <= hi))), 4),
        "median_abs_error_hours": round(float(np.median(np.abs(np.exp(y_log) - np.exp(mid)))), 2),
    }


def main() -> None:
    start_time = time.perf_counter()
    with duckdb.connect(str(WAREHOUSE_PATH), read_only=True) as con:
        train = load(con, "1900-01-01", TRAIN_END)
        test = load(con, TEST_START, TEST_END)
        still_open = con.execute(
            "select avg(case when closed_at is null then 1.0 else 0 end) from fct_service_requests"
            " where created_at >= cast($s as timestamp) and created_at < cast($e as timestamp)",
            {"s": TEST_START, "e": TEST_END},
        ).fetchone()[0]
    n_train_all = len(train)
    if len(train) > MAX_TRAIN:
        train = train.sample(MAX_TRAIN, random_state=SEED)
    categories = {c: sorted(train[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL}
    x_train, x_test = to_frame(train, categories), to_frame(test, categories)
    y_train, y_test = np.log(train["hours"].to_numpy()), np.log(test["hours"].to_numpy())

    preds = {}
    for q in QUANTILES:
        data = lgb.Dataset(x_train, y_train, categorical_feature=CATEGORICAL, free_raw_data=False)
        booster = lgb.train(PARAMS | {"objective": "quantile", "alpha": q}, data, ROUNDS)
        preds[q] = booster.predict(x_test)
        print(f"evaluated q={q} ({time.perf_counter() - start_time:.0f}s)")

    # Production refit on everything up to the end of the test window.
    full = pd.concat([train, test], ignore_index=True)
    if len(full) > MAX_TRAIN:
        full = full.sample(MAX_TRAIN, random_state=SEED)
    prod_categories = {c: sorted(full[c].dropna().astype(str).unique().tolist())
                       for c in CATEGORICAL}
    x_full, y_full = to_frame(full, prod_categories), np.log(full["hours"].to_numpy())
    for q in QUANTILES:
        data = lgb.Dataset(x_full, y_full, categorical_feature=CATEGORICAL)
        booster = lgb.train(PARAMS | {"objective": "quantile", "alpha": q}, data, ROUNDS)
        booster.save_model(str(RESOLUTION_MODEL_PATHS[q]))
        print(f"production q={q} ({time.perf_counter() - start_time:.0f}s)")
    counts = full.groupby(["complaint_type", "descriptor"]).size()
    prod_categories["pair_counts"] = {pair_key(t, d): int(n) for (t, d), n in counts.items()}
    RESOLUTION_CATEGORIES_PATH.write_text(json.dumps(prod_categories), encoding="utf-8")

    metrics = {
        "train_window": f"before {TRAIN_END}",
        "test_window": f"{TEST_START} to {TEST_END} (exclusive)",
        "train_rows_available": n_train_all,
        "train_rows_used": len(train),
        "test_rows": len(test),
        "test_window_still_open_share": round(float(still_open), 4),
        "model": scores(y_test, preds),
        "baseline_complaint_type": scores(y_test, group_quantiles(train, test, ["complaint_type"])),
        "baseline_type_and_descriptor": scores(
            y_test, group_quantiles(train, test, ["complaint_type", "descriptor"])
        ),
        "production_model": f"refit on {len(full):,} requests created before {TEST_END}",
        "features": FEATURES,
        "rounds": ROUNDS,
        "params": PARAMS,
        "runtime_seconds": round(time.perf_counter() - start_time),
    }
    out = EVAL_DIR / "results" / "resolution_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
