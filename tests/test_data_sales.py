from datetime import date

import polars as pl
import pytest

from retailoptima.data.calendar import load_calendar, week_table
from retailoptima.data.io import raw_paths
from retailoptima.data.prices import load_prices
from retailoptima.data.sales import attach_prices, day_columns, load_sales_wide, to_long

from fixtures.m5_tiny import N_SALES_DAYS

N_SERIES = 4


def build(cfg, drop_prelaunch=True):
    raw = raw_paths(cfg)
    cal = load_calendar(raw.calendar)
    prices = load_prices(raw.prices, cfg, week_table(cal))
    long = to_long(load_sales_wide(raw.sales, cfg), cfg)
    return long, attach_prices(long, cal, prices, drop_prelaunch=drop_prelaunch)


def one(df, item, store, d):
    return df.filter(
        (pl.col("item_id") == item) & (pl.col("store_id") == store) & (pl.col("d") == d)
    )


def test_day_columns(tiny_cfg):
    cols = day_columns(raw_paths(tiny_cfg).sales)
    assert cols[0] == "d_1" and cols[-1] == f"d_{N_SALES_DAYS}"


def test_wide_days_are_int16(tiny_cfg):
    wide = load_sales_wide(raw_paths(tiny_cfg).sales, tiny_cfg)
    assert all(wide[c].dtype == pl.Int16 for c in wide.columns if c.startswith("d_"))


def test_unpivot_shape_values_and_dtypes(tiny_cfg):
    long, _ = build(tiny_cfg)
    assert long.height == N_SERIES * N_SALES_DAYS
    assert long["d"].dtype == pl.Int16
    assert long["units"].dtype == pl.Int16
    assert isinstance(long["store_id"].dtype, pl.Enum)
    # FOODS_1_001 at CA_1 sells d % 3 units on day d.
    assert one(long, "FOODS_1_001", "CA_1", 5)["units"].item() == 2
    assert one(long, "FOODS_1_001", "CA_1", 6)["units"].item() == 0


def test_prelaunch_days_dropped_postlaunch_zeros_kept(tiny_cfg):
    long, daily = build(tiny_cfg)
    late = daily.filter(pl.col("item_id") == "FOODS_3_002")
    assert late["d"].min() == 8  # launches in week 2 (d_8)
    assert daily.height == long.height - 7
    # d_8 is a post-launch zero-sales day and must stay.
    assert one(daily, "FOODS_3_002", "CA_1", 8)["units"].item() == 0
    assert daily["sell_price"].null_count() == 0


def test_keep_prelaunch_when_disabled(tiny_cfg):
    long, daily = build(tiny_cfg, drop_prelaunch=False)
    assert daily.height == long.height
    assert daily["sell_price"].null_count() == 7


def test_prices_and_calendar_attached(tiny_cfg):
    _, daily = build(tiny_cfg)
    row = one(daily, "FOODS_1_001", "CA_1", 10)
    assert row["date"].item() == date(2011, 2, 7)
    assert row["wm_yr_wk"].item() == 11102
    assert row["sell_price"].item() == pytest.approx(1.80, rel=1e-6)
    assert row["promo"].item() is True
    assert one(daily, "FOODS_1_001", "CA_2", 10)["promo"].item() is False
