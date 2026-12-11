"""Calendar parsing: day index, Walmart week, events and SNAP days."""

from __future__ import annotations

from pathlib import Path

import polars as pl

EVENT_COLS = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]


def load_calendar(path: Path, state: str = "CA") -> pl.DataFrame:
    """Read ``calendar.csv`` into a compact, typed frame.

    Parameters
    ----------
    path
        Path to ``calendar.csv``.
    state
        State whose SNAP column is kept (``snap_<state>``), renamed to ``snap``.

    Returns
    -------
    pl.DataFrame
        One row per day (all days in the file, including the future M5 test days) with
        ``d`` (Int16 day index, ``d_1`` -> 1), ``date``, ``wm_yr_wk`` (Int16), ``week_idx``
        (Int16, 0-based contiguous week number), ``week_start`` (first date of the week),
        ``year``, ``month``, ``wday``, ``week_of_year`` (ISO week of ``week_start``),
        event columns as Categorical, ``is_event`` and ``snap`` (Int8).
    """
    snap_col = f"snap_{state}"
    cal = pl.read_csv(
        path,
        schema_overrides={c: pl.String for c in EVENT_COLS},
        try_parse_dates=False,
    )
    cal = cal.select(
        pl.col("d").str.strip_prefix("d_").cast(pl.Int16),
        pl.col("date").str.to_date("%Y-%m-%d"),
        pl.col("wm_yr_wk").cast(pl.Int16),
        pl.col("year").cast(pl.Int16),
        pl.col("month").cast(pl.Int8),
        pl.col("wday").cast(pl.Int8),
        *[pl.col(c).cast(pl.Categorical) for c in EVENT_COLS],
        pl.col(snap_col).cast(pl.Int8).alias("snap"),
    ).sort("d")
    week_start = pl.col("date").min().over("wm_yr_wk")
    return cal.with_columns(
        week_idx=(pl.col("wm_yr_wk").rank("dense") - 1).cast(pl.Int16),
        week_start=week_start,
        week_of_year=week_start.dt.week().cast(pl.Int8),
        is_event=(pl.col("event_name_1").is_not_null() | pl.col("event_name_2").is_not_null()),
    )


def week_table(calendar: pl.DataFrame) -> pl.DataFrame:
    """Return one row per Walmart week with its contiguous index and calendar features.

    Parameters
    ----------
    calendar
        Output of :func:`load_calendar`.

    Returns
    -------
    pl.DataFrame
        Columns ``wm_yr_wk``, ``week_idx``, ``week_start``, ``year`` (of week start),
        ``week_of_year``.
    """
    return (
        calendar.group_by("wm_yr_wk")
        .agg(
            pl.col("week_idx").first(),
            pl.col("week_start").first(),
            pl.col("week_start").first().dt.year().cast(pl.Int16).alias("year"),
            pl.col("week_of_year").first(),
        )
        .sort("week_idx")
    )
