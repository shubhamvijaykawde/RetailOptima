"""Weekly item-store panel for the price-elasticity module."""

from __future__ import annotations

import polars as pl

KEYS = ["store_id", "item_id", "dept_id", "wm_yr_wk", "week_idx"]


def calendar_week_features(calendar: pl.DataFrame, last_day: int) -> pl.DataFrame:
    """Count SNAP and event days per Walmart week, up to ``last_day``.

    Parameters
    ----------
    calendar
        Output of :func:`retailoptima.data.calendar.load_calendar`.
    last_day
        Last day index with sales data; later calendar days are ignored.

    Returns
    -------
    pl.DataFrame
        ``wm_yr_wk``, ``week_start``, ``year``, ``week_of_year``, ``n_cal_days``,
        ``n_snap_days``, ``n_event_days``.
    """
    return (
        calendar.filter(pl.col("d") <= last_day)
        .group_by("wm_yr_wk")
        .agg(
            pl.col("week_start").first(),
            pl.col("week_start").first().dt.year().cast(pl.Int16).alias("year"),
            pl.col("week_of_year").first(),
            pl.len().cast(pl.Int8).alias("n_cal_days"),
            pl.col("snap").sum().cast(pl.Int8).alias("n_snap_days"),
            pl.col("is_event").sum().cast(pl.Int8).alias("n_event_days"),
        )
    )


def build_weekly_panel(daily: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    """Aggregate the daily table to item-store-weeks.

    Prices are weekly in M5, so every price column is constant within a week and is
    taken from the first day. Partial weeks (``n_days < 7``) are kept and flagged by
    ``n_days`` so downstream code can filter them.

    Parameters
    ----------
    daily
        Long daily table from :func:`retailoptima.data.sales.attach_prices`.
    calendar
        Output of :func:`retailoptima.data.calendar.load_calendar`.

    Returns
    -------
    pl.DataFrame
        One row per store, item and week with ``units`` (Int32), ``n_days``,
        ``log1p_units``, ``sell_price``, ``regular_price``, ``rel_price``,
        ``log_rel_price``, ``promo`` and the calendar week features.
    """
    last_day = int(daily["d"].max())
    weekly = daily.group_by(KEYS).agg(
        pl.col("units").cast(pl.Int32).sum().alias("units"),
        pl.len().cast(pl.Int8).alias("n_days"),
        pl.col("sell_price").first(),
        pl.col("regular_price").first(),
        pl.col("rel_price").first(),
        pl.col("promo").first(),
    )
    feats = calendar_week_features(calendar, last_day).drop("n_cal_days")
    return (
        weekly.join(feats, on="wm_yr_wk", how="left")
        .with_columns(
            log1p_units=pl.col("units").cast(pl.Float32).log1p(),
            log_rel_price=pl.col("rel_price").log(),
        )
        .select(
            *KEYS,
            "week_start",
            "year",
            "week_of_year",
            "n_days",
            "units",
            "log1p_units",
            "sell_price",
            "regular_price",
            "rel_price",
            "log_rel_price",
            "promo",
            "n_snap_days",
            "n_event_days",
        )
        .sort("store_id", "item_id", "week_idx")
    )
