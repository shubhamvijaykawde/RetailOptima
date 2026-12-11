"""Weekly sell prices, inferred regular price, promo flag and price-change markers.

M5 has no promotion column. A promotion (temporary price reduction) is inferred as
``sell_price < threshold * regular_price`` where ``regular_price`` is the maximum price
over the trailing ``window_weeks`` weeks, current week included (no look-ahead).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
from omegaconf import DictConfig

from retailoptima.data.filtering import dept_from_item, filter_scope, id_dtypes

SERIES_KEYS: tuple[str, str] = ("store_id", "item_id")
_EPS = 1e-9  # float tolerance on the relative-price threshold


def add_promo_flag(
    df: pl.DataFrame,
    threshold: float,
    window_weeks: int,
    strict: bool = True,
    keys: Sequence[str] = SERIES_KEYS,
    time_col: str = "week_idx",
) -> pl.DataFrame:
    """Add ``regular_price``, ``rel_price``, ``discount`` and ``promo`` columns.

    Parameters
    ----------
    df
        One row per series and week with ``sell_price`` and an integer ``time_col``
        (contiguous week index, so a missing week shortens the window, never stretches it).
    threshold
        Promo when ``rel_price`` is below this value (e.g. 0.95).
    window_weeks
        Length of the trailing window for the regular price, current week included.
    strict
        Use ``<`` (default) instead of ``<=`` against the threshold.
    keys
        Columns identifying a series.
    time_col
        Integer week column the window is measured on.

    Returns
    -------
    pl.DataFrame
        Input sorted by ``keys`` and ``time_col`` with the four new columns.
    """
    if window_weeks < 1:
        raise ValueError("window_weeks must be >= 1")
    keys = list(keys)
    out = df.sort([*keys, time_col]).with_columns(
        regular_price=pl.col("sell_price")
        .cast(pl.Float64)
        # rolling_*_by needs an Int32/Int64 index; the window is (t - window, t].
        .rolling_max_by(
            pl.col(time_col).cast(pl.Int32), window_size=f"{window_weeks}i", min_samples=1
        )
        .over(keys)
    )
    rel = pl.col("sell_price").cast(pl.Float64) / pl.col("regular_price")
    promo = rel < threshold - _EPS if strict else rel <= threshold + _EPS
    return out.with_columns(rel_price=rel, discount=1.0 - rel, promo=promo)


def add_price_changes(
    df: pl.DataFrame,
    keys: Sequence[str] = SERIES_KEYS,
    time_col: str = "week_idx",
) -> pl.DataFrame:
    """Flag weeks whose price differs from the series' previous listed week.

    Prices are compared in whole cents, so float noise never counts as a change. The
    first listed week of a series is never a change.

    Parameters
    ----------
    df
        One row per series and week with ``sell_price``.
    keys
        Columns identifying a series.
    time_col
        Week column used for ordering.

    Returns
    -------
    pl.DataFrame
        Input sorted by ``keys`` and ``time_col`` with a boolean ``price_changed``.
    """
    keys = list(keys)
    cents = (pl.col("sell_price").cast(pl.Float64) * 100).round(0).cast(pl.Int64)
    prev = cents.shift(1).over(keys)
    return df.sort([*keys, time_col]).with_columns(price_changed=(cents != prev).fill_null(False))


def load_prices(path: Path, cfg: DictConfig, weeks: pl.DataFrame) -> pl.DataFrame:
    """Load in-scope weekly prices and derive the promo flag and price changes.

    Parameters
    ----------
    path
        Path to ``sell_prices.csv``.
    cfg
        Composed project config (scope in ``cfg.data``, promo settings in ``cfg.data.promo``).
    weeks
        Week table from :func:`retailoptima.data.calendar.week_table`.

    Returns
    -------
    pl.DataFrame
        ``store_id``, ``item_id``, ``dept_id``, ``wm_yr_wk``, ``week_idx``, ``sell_price``,
        ``regular_price``, ``rel_price``, ``discount`` (Float32), ``promo``,
        ``price_changed``; sorted by store, item, week.
    """
    lf = pl.scan_csv(
        path,
        schema={
            "store_id": pl.String,
            "item_id": pl.String,
            "wm_yr_wk": pl.Int16,
            "sell_price": pl.Float64,
        },
    )
    prices = (
        filter_scope(lf, cfg)
        .with_columns(dept_id=dept_from_item(pl.col("item_id")))
        .collect()
        .join(weeks.select("wm_yr_wk", "week_idx"), on="wm_yr_wk", how="inner")
    )
    promo = cfg.data.promo
    prices = add_promo_flag(
        prices,
        threshold=float(promo.threshold),
        window_weeks=int(promo.window_weeks),
        strict=bool(promo.strict_less_than),
    )
    prices = add_price_changes(prices)
    dtypes = id_dtypes(cfg)
    return prices.select(
        pl.col("store_id").cast(dtypes["store_id"]),
        pl.col("item_id").cast(dtypes["item_id"]),
        pl.col("dept_id").cast(dtypes["dept_id"]),
        "wm_yr_wk",
        "week_idx",
        *[
            pl.col(c).cast(pl.Float32)
            for c in ("sell_price", "regular_price", "rel_price", "discount")
        ],
        "promo",
        "price_changed",
    )
