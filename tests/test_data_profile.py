import json

import polars as pl
import pytest

from retailoptima.data.io import output_paths
from retailoptima.data.pipeline import STEPS, main, run_step
from retailoptima.data.profile import (
    describe,
    intermittency_stats,
    price_change_stats,
    promo_episodes,
)
from retailoptima.utils.config import load_config


def test_describe_basic():
    out = describe(pl.Series([1.0, 2.0, 3.0, None]), qs=(0.5,))
    assert out == {"n": 3, "mean": 2.0, "min": 1.0, "p50": 2.0, "max": 3.0}
    assert describe(pl.Series([], dtype=pl.Float64)) == {"n": 0}


def _daily(units_by_item):
    rows = []
    for item, units in units_by_item.items():
        rows += [("CA_1", item, "FOODS_1", u) for u in units]
    return pl.DataFrame(rows, schema=["store_id", "item_id", "dept_id", "units"], orient="row")


def test_intermittency_classes():
    daily = _daily(
        {
            "smooth": [5, 5, 5, 5, 5, 5],  # ADI 1, CV2 0
            "intermittent": [1, 0, 0, 1, 0, 0],  # ADI 3, CV2 0
            "lumpy": [1, 0, 0, 9, 0, 0],  # ADI 3, CV2 0.64
            "erratic": [1, 9, 1, 9, 1, 9],  # ADI 1, CV2 0.64
            "insufficient": [0, 0, 0, 0, 0, 3],
        }
    )
    out = intermittency_stats(daily, adi_cut=1.32, cv2_cut=0.49, long_run_days=5)
    assert out["classes"] == {
        "erratic": 1,
        "insufficient": 1,
        "intermittent": 1,
        "lumpy": 1,
        "smooth": 1,
    }
    assert out["longest_zero_run_days"]["max"] == 5.0
    assert out["n_series_with_long_zero_run"] == 1


def test_promo_episode_endings():
    def s(item, prices, promo):
        n = len(prices)
        return pl.DataFrame(
            {
                "store_id": ["CA_1"] * n,
                "item_id": [item] * n,
                "dept_id": ["FOODS_1"] * n,
                "week_idx": list(range(n)),
                "sell_price": prices,
                "discount": [0.1 if p else 0.0 for p in promo],
                "promo": promo,
            }
        )

    prices = pl.concat(
        [
            s("tpr", [10.0, 9.0, 9.0, 10.0], [False, True, True, False]),
            s("cut", [10.0, 8.0, 8.0, 8.0], [False, True, True, False]),
            s("open", [10.0, 10.0, 9.0], [False, False, True]),
        ]
    )
    ep = promo_episodes(prices).sort("item_id")
    assert dict(zip(ep["item_id"], ep["end"], strict=True)) == {
        "cut": "expired",
        "open": "censored",
        "tpr": "price_up",
    }
    assert ep.filter(pl.col("item_id") == "tpr")["length"].item() == 2


def test_pipeline_end_to_end(tiny_overrides):
    for name in STEPS:
        run_step(name, tiny_overrides)
    out = output_paths(load_config(tiny_overrides))
    for path in (out.calendar, out.prices, out.sales_daily, out.weekly_panel):
        assert path.is_file()

    steps = json.loads(out.steps.read_text())
    assert set(steps) == set(STEPS)
    assert all(rec["peak_rss_mb"] > 0 for rec in steps.values())

    profile = json.loads(out.profile.read_text())
    assert profile["scope"]["n_series"] == 4
    assert profile["rows"]["rows_full_grid"] == 4 * 16
    assert profile["rows"]["rows_dropped_prelaunch"] == 7
    assert profile["rows"]["units_on_dropped_days"] == 0
    assert profile["launch"]["n_launched_later"] == 1
    assert profile["dates"]["n_partial_weeks_in_panel"] == 1
    assert profile["price_changes"]["n_series_with_price_gap_after_launch"] == 0
    assert profile["promo"]["episodes"]["by_end"]["price_up"]["n_episodes"] == 1


def test_price_gap_detected():
    df = pl.DataFrame(
        {
            "store_id": ["CA_1"] * 5,
            "item_id": ["gap", "gap", "gap", "ok", "ok"],
            "dept_id": ["FOODS_1"] * 5,
            "week_idx": [0, 1, 3, 0, 1],
            "sell_price": [1.0] * 5,
            "price_changed": [False] * 5,
        }
    )
    assert price_change_stats(df)["n_series_with_price_gap_after_launch"] == 1


def test_cli_rejects_unknown_step():
    with pytest.raises(SystemExit):
        main(["nope"])
