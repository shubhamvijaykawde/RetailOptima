"""Daily unit sales: wide M5 CSV -> long item-store-day table with prices attached."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from omegaconf import DictConfig

from retailoptima.data.filtering import filter_scope, id_dtypes

ID_COLS = ["item_id", "dept_id", "store_id"]
DAY_PREFIX = "d_"


def day_columns(path: Path) -> list[str]:
    """Return the ``d_*`` column names from the header of the wide sales CSV.

    Parameters
    ----------
    path
        Path to ``sales_train_*.csv``.

    Returns
    -------
    list[str]
        Day columns in file order.
    """
    with path.open(encoding="utf-8") as fh:
        header = fh.readline().rstrip("\r\n").split(",")
    return [c for c in header if c.startswith(DAY_PREFIX)]


def load_sales_wide(path: Path, cfg: DictConfig) -> pl.DataFrame:
    """Read only the in-scope rows of the wide sales file, day columns as Int16.

    The scope filter runs inside the lazy CSV scan, so out-of-scope rows are never
    materialised.

    Parameters
    ----------
    path
        Path to ``sales_train_*.csv``.
    cfg
        Composed project config.

    Returns
    -------
    pl.DataFrame
        ``item_id``, ``dept_id``, ``store_id`` (strings) and one Int16 column per day.
    """
    days = day_columns(path)
    lf = pl.scan_csv(path, schema_overrides=dict.fromkeys(days, pl.Int16))
    return filter_scope(lf, cfg).select(*ID_COLS, *days).collect()


def to_long(wide: pl.DataFrame, cfg: DictConfig) -> pl.DataFrame:
    """Unpivot the wide frame to one row per item-store-day.

    Parameters
    ----------
    wide
        Output of :func:`load_sales_wide`.
    cfg
        Composed project config (for id dtypes).

    Returns
    -------
    pl.DataFrame
        ``item_id``, ``dept_id``, ``store_id`` (Categorical/Enum), ``d`` (Int16 day index),
        ``units`` (Int16).
    """
    dtypes = id_dtypes(cfg)
    days = [c for c in wide.columns if c.startswith(DAY_PREFIX)]
    return (
        wide.lazy()
        .unpivot(index=ID_COLS, on=days, variable_name="d", value_name="units")
        .select(
            *[pl.col(c).cast(dtypes[c]) for c in ID_COLS],
            pl.col("d").str.strip_prefix(DAY_PREFIX).cast(pl.Int16),
            pl.col("units").cast(pl.Int16),
        )
        .collect()
    )


def attach_prices(
    long: pl.DataFrame,
    calendar: pl.DataFrame,
    prices: pl.DataFrame,
    drop_prelaunch: bool = True,
) -> pl.DataFrame:
    """Add date/week from the calendar and the weekly price columns.

    An item-store has no price before it launches. With ``drop_prelaunch`` those days
    are removed (inner join) instead of being treated as zero demand.

    Parameters
    ----------
    long
        Output of :func:`to_long`.
    calendar
        Output of :func:`retailoptima.data.calendar.load_calendar`.
    prices
        Output of :func:`retailoptima.data.prices.load_prices`.
    drop_prelaunch
        Drop days without a listed price (default) or keep them with null prices.

    Returns
    -------
    pl.DataFrame
        Long daily table sorted by store, item, day.
    """
    price_cols = ["sell_price", "regular_price", "rel_price", "promo"]
    out = long.join(calendar.select("d", "date", "wm_yr_wk", "week_idx"), on="d", how="inner").join(
        prices.select("store_id", "item_id", "wm_yr_wk", *price_cols),
        on=["store_id", "item_id", "wm_yr_wk"],
        how="inner" if drop_prelaunch else "left",
    )
    return out.select(*ID_COLS, "d", "date", "wm_yr_wk", "week_idx", "units", *price_cols).sort(
        "store_id", "item_id", "d"
    )
