import polars as pl
import pytest

from retailoptima.data.calendar import load_calendar, week_table
from retailoptima.data.filtering import dept_from_item, filter_scope, selected_stores
from retailoptima.data.io import output_paths, raw_paths
from retailoptima.data.prices import load_prices
from retailoptima.data.sales import load_sales_wide
from retailoptima.utils.config import load_config
from retailoptima.utils.paths import resolve_path

IN_SCOPE_FULL = {
    ("FOODS_1_001", "CA_1"),
    ("FOODS_1_001", "CA_2"),
    ("FOODS_3_002", "CA_1"),
    ("FOODS_2_003", "CA_1"),
}


def pairs(df):
    return set(df.select("item_id", "store_id").unique().iter_rows())


def test_selected_stores(cfg, dev_cfg):
    assert selected_stores(cfg) == ["CA_1", "CA_2", "CA_3", "CA_4"]
    assert selected_stores(dev_cfg) == ["CA_1"]


def test_selected_stores_rejects_unknown_subset():
    with pytest.raises(ValueError):
        selected_stores(load_config(["data.subset=all"]))


def test_dept_from_item():
    s = pl.Series(["FOODS_3_090", "FOODS_1_001", "HOBBIES_2_149"])
    assert pl.select(dept_from_item(pl.lit(s))).to_series().to_list() == [
        "FOODS_3",
        "FOODS_1",
        "HOBBIES_2",
    ]


def test_sales_filter_keeps_only_ca_foods(tiny_cfg):
    wide = load_sales_wide(raw_paths(tiny_cfg).sales, tiny_cfg)
    assert pairs(wide) == IN_SCOPE_FULL


def test_sales_filter_dev_subset(tiny_overrides):
    cfg = load_config([*tiny_overrides, "data.subset=dev"])
    wide = load_sales_wide(raw_paths(cfg).sales, cfg)
    assert pairs(wide) == {p for p in IN_SCOPE_FULL if p[1] == "CA_1"}


def test_sales_filter_by_dept(tiny_overrides):
    cfg = load_config([*tiny_overrides, "data.depts=[FOODS_1]"])
    wide = load_sales_wide(raw_paths(cfg).sales, cfg)
    assert pairs(wide) == {("FOODS_1_001", "CA_1"), ("FOODS_1_001", "CA_2")}


def test_price_filter_uses_item_prefix(tiny_cfg):
    weeks = week_table(load_calendar(raw_paths(tiny_cfg).calendar))
    prices = load_prices(raw_paths(tiny_cfg).prices, tiny_cfg, weeks)
    assert pairs(prices) == IN_SCOPE_FULL
    assert set(prices["dept_id"].cast(pl.String).unique()) == {"FOODS_1", "FOODS_2", "FOODS_3"}


def test_filter_is_lazy(tiny_cfg):
    lf = pl.scan_csv(raw_paths(tiny_cfg).sales)
    assert isinstance(filter_scope(lf, tiny_cfg), pl.LazyFrame)


def test_dev_outputs_are_separate(cfg, dev_cfg):
    full, dev = output_paths(cfg), output_paths(dev_cfg)
    assert full.sales_daily != dev.sales_daily
    assert "dev" in dev.sales_daily.parts
    assert not dev.profile.is_relative_to(resolve_path(cfg.paths.reports))
