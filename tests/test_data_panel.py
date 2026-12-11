import math
from datetime import date

import polars as pl
import pytest

from retailoptima.data.calendar import load_calendar, week_table
from retailoptima.data.io import raw_paths
from retailoptima.data.panel import build_weekly_panel
from retailoptima.data.prices import load_prices
from retailoptima.data.sales import attach_prices, load_sales_wide, to_long


@pytest.fixture
def built(tiny_cfg):
    raw = raw_paths(tiny_cfg)
    cal = load_calendar(raw.calendar)
    prices = load_prices(raw.prices, tiny_cfg, week_table(cal))
    daily = attach_prices(to_long(load_sales_wide(raw.sales, tiny_cfg), tiny_cfg), cal, prices)
    return cal, build_weekly_panel(daily, cal)


def week(panel, item, store, wk):
    return panel.filter(
        (pl.col("item_id") == item) & (pl.col("store_id") == store) & (pl.col("wm_yr_wk") == wk)
    ).row(0, named=True)


def test_calendar_parsing(tiny_cfg):
    cal = load_calendar(raw_paths(tiny_cfg).calendar)
    assert cal.height == 23
    assert cal["d"].dtype == pl.Int16
    assert cal["week_idx"].to_list()[:8] == [0] * 7 + [1]
    assert cal.filter(pl.col("d") == 10)["week_start"].item() == date(2011, 2, 5)
    assert cal.filter(pl.col("is_event"))["d"].to_list() == [3]
    # CA SNAP days, not TX.
    assert cal.filter(pl.col("snap") == 1)["d"].to_list() == [1, 2, 10]


def test_panel_row_count(built):
    _, panel = built
    # 3 full-history series x 3 weeks + late launcher x 2 weeks.
    assert panel.height == 3 * 3 + 2
    assert panel.select("store_id", "item_id", "wm_yr_wk").is_duplicated().sum() == 0


def test_weekly_sum_and_logs(built):
    _, panel = built
    row = week(panel, "FOODS_1_001", "CA_1", 11101)
    assert row["units"] == sum(d % 3 for d in range(1, 8))  # 7
    assert row["log1p_units"] == pytest.approx(math.log1p(7), rel=1e-6)
    promo_wk = week(panel, "FOODS_1_001", "CA_1", 11102)
    assert promo_wk["promo"] is True
    assert promo_wk["log_rel_price"] == pytest.approx(math.log(0.9), rel=1e-5)
    assert row["log_rel_price"] == 0.0


def test_partial_week_flagged(built):
    _, panel = built
    assert week(panel, "FOODS_2_003", "CA_1", 11103)["n_days"] == 2  # sales end on d_16
    assert week(panel, "FOODS_2_003", "CA_1", 11101)["n_days"] == 7


def test_snap_and_event_counts(built):
    _, panel = built
    w1 = week(panel, "FOODS_2_003", "CA_1", 11101)
    w2 = week(panel, "FOODS_2_003", "CA_1", 11102)
    w3 = week(panel, "FOODS_2_003", "CA_1", 11103)
    assert (w1["n_snap_days"], w2["n_snap_days"], w3["n_snap_days"]) == (2, 1, 0)
    assert (w1["n_event_days"], w2["n_event_days"]) == (1, 0)


def test_calendar_features(built):
    _, panel = built
    w2 = week(panel, "FOODS_2_003", "CA_1", 11102)
    assert w2["week_start"] == date(2011, 2, 5)
    assert w2["year"] == 2011
    assert w2["week_idx"] == 1
