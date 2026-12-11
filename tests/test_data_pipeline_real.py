"""Checks on the real ingest outputs. Needs the Kaggle files and a full run; skipped in CI."""

import polars as pl
import pytest

from retailoptima.data.io import output_paths

pytestmark = pytest.mark.needs_data

N_SERIES_FULL = 5748  # 1,437 FOODS items x 4 CA stores


@pytest.fixture(scope="module")
def out():
    from retailoptima.utils.config import load_config

    paths = output_paths(load_config())
    if not paths.sales_daily.is_file():
        pytest.skip("run `dvc repro ingest` first")
    return paths


def test_daily_table(out):
    lf = pl.scan_parquet(out.sales_daily)
    stats = lf.select(
        pl.struct("store_id", "item_id").n_unique().alias("n_series"),
        pl.col("units").min().alias("min_units"),
        pl.col("store_id").unique().sort().implode().alias("stores"),
        pl.col("sell_price").null_count().alias("null_price"),
        pl.col("d").max().alias("last_d"),
    ).collect()
    assert stats["n_series"].item() == N_SERIES_FULL
    assert stats["min_units"].item() >= 0
    assert stats["null_price"].item() == 0
    assert stats["last_d"].item() == 1941
    assert stats["stores"].item().cast(pl.String).to_list() == ["CA_1", "CA_2", "CA_3", "CA_4"]


def test_no_duplicate_keys(out):
    dup = (
        pl.scan_parquet(out.sales_daily)
        .group_by("store_id", "item_id", "d")
        .len()
        .filter(pl.col("len") > 1)
        .select(pl.len())
        .collect()
        .item()
    )
    assert dup == 0


def test_panel_matches_daily_units(out):
    daily_units = pl.scan_parquet(out.sales_daily).select(pl.col("units").cast(pl.Int64).sum())
    panel_units = pl.scan_parquet(out.weekly_panel).select(pl.col("units").cast(pl.Int64).sum())
    assert daily_units.collect().item() == panel_units.collect().item()


def test_prices_have_no_nulls(out):
    nulls = pl.scan_parquet(out.prices).null_count().collect()
    assert sum(nulls.row(0)) == 0
