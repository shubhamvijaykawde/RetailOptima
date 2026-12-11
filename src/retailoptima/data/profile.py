"""Data profile: every number quoted in ``docs/data_notes.md`` is computed here."""

from __future__ import annotations

from typing import Any

import polars as pl
from omegaconf import DictConfig

SERIES = ["store_id", "item_id"]
_QS = (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)


def describe(s: pl.Series, qs: tuple[float, ...] = _QS, nd: int = 4) -> dict[str, Any]:
    """Return count, mean, min, quantiles and max of a numeric series.

    Parameters
    ----------
    s
        Numeric series; nulls are ignored.
    qs
        Quantiles to report (nearest-rank, ``interpolation="nearest"``).
    nd
        Decimal places to round to.

    Returns
    -------
    dict[str, Any]
        Keys ``n``, ``mean``, ``min``, ``p<q>``, ``max``.
    """
    s = s.drop_nulls()
    if s.len() == 0:
        return {"n": 0}
    out: dict[str, Any] = {"n": s.len(), "mean": _r(s.mean(), nd), "min": _r(s.min(), nd)}
    for q in qs:
        out[f"p{round(q * 100):02d}"] = _r(s.quantile(q, interpolation="nearest"), nd)
    out["max"] = _r(s.max(), nd)
    return out


def _share_by(df: pl.DataFrame, by: str, expr: pl.Expr) -> dict[str, float]:
    rows = df.group_by(by).agg(expr.mean().alias("v")).sort(by).iter_rows()
    return {str(k): _r(v) for k, v in rows}


# --------------------------------------------------------------------------- rows / launch
def prelaunch_stats(long_all: pl.DataFrame, daily: pl.DataFrame) -> dict[str, Any]:
    """Compare the full unpivoted grid with the table after dropping pre-launch days.

    Parameters
    ----------
    long_all
        Every in-scope item-store-day before any drop (``d``, ``units``).
    daily
        Daily table after the price join.

    Returns
    -------
    dict[str, Any]
        Row counts, dropped rows, units sold on dropped days and zero shares.
    """
    kept = daily.select(*SERIES, "d").with_columns(kept=pl.lit(True))
    marked = long_all.join(kept, on=[*SERIES, "d"], how="left").with_columns(
        pl.col("kept").fill_null(False)
    )
    dropped = marked.filter(~pl.col("kept"))
    return {
        "rows_full_grid": long_all.height,
        "rows_after_drop": daily.height,
        "rows_dropped_prelaunch": dropped.height,
        "share_rows_dropped": _r(dropped.height / long_all.height),
        "units_on_dropped_days": int(dropped["units"].sum()),
        "zero_share_full_grid": _r((long_all["units"] == 0).mean()),
        "zero_share_after_drop": _r((daily["units"] == 0).mean()),
    }


def launch_stats(daily: pl.DataFrame) -> dict[str, Any]:
    """Describe when series start (first priced day) and when they first sell.

    Parameters
    ----------
    daily
        Daily table after the price join.

    Returns
    -------
    dict[str, Any]
        Counts of series present from day 1 vs. launched later, the launch-date
        distribution of late launchers, and the first-price-to-first-sale lag.
    """
    first_day = int(daily["d"].min())
    per = daily.group_by(SERIES).agg(
        pl.col("dept_id").first(),
        pl.col("d").min().alias("first_d"),
        pl.col("date").min().alias("first_date"),
        pl.col("d").filter(pl.col("units") > 0).min().alias("first_sale_d"),
    )
    late = per.filter(pl.col("first_d") > first_day)
    lag = (per["first_sale_d"] - per["first_d"]).cast(pl.Float64)
    by_year = (
        late.group_by(pl.col("first_date").dt.year().alias("year")).len().sort("year").iter_rows()
    )
    return {
        "n_series": per.height,
        "n_from_first_day": per.height - late.height,
        "n_launched_later": late.height,
        "launched_later_by_dept": {
            str(k): v for k, v in late.group_by("dept_id").len().sort("dept_id").iter_rows()
        },
        "launched_later_by_year": {str(k): v for k, v in by_year},
        "late_launch_date_min": str(late["first_date"].min()) if late.height else None,
        "late_launch_date_median": (
            str(late.sort("first_date")["first_date"][late.height // 2]) if late.height else None
        ),
        "late_launch_date_max": str(late["first_date"].max()) if late.height else None,
        "n_series_never_sold": int(per["first_sale_d"].is_null().sum()),
        "days_first_price_to_first_sale": describe(lag, nd=1),
    }


# --------------------------------------------------------------------------- demand
def zero_share_stats(daily: pl.DataFrame, panel: pl.DataFrame) -> dict[str, Any]:
    """Zero-sales shares overall and by department, store and year (daily and weekly).

    Parameters
    ----------
    daily
        Daily table after the price join.
    panel
        Weekly item-store panel.

    Returns
    -------
    dict[str, Any]
        Zero shares.
    """
    is_zero = pl.col("units") == 0
    daily_y = daily.with_columns(pl.col("date").dt.year().alias("year"))
    return {
        "daily_overall": _r(daily.select(is_zero.mean()).item()),
        "daily_by_dept": _share_by(daily, "dept_id", is_zero),
        "daily_by_store": _share_by(daily, "store_id", is_zero),
        "daily_by_year": _share_by(daily_y, "year", is_zero),
        "weekly_overall": _r(panel.select(is_zero.mean()).item()),
        "weekly_by_dept": _share_by(panel, "dept_id", is_zero),
        "weekly_full_weeks_only": _r(
            panel.filter(pl.col("n_days") == 7).select(is_zero.mean()).item()
        ),
    }


def intermittency_stats(
    daily: pl.DataFrame, adi_cut: float, cv2_cut: float, long_run_days: int = 90
) -> dict[str, Any]:
    """Syntetos-Boylan classes and zero-run lengths per series.

    ADI is the number of days over the number of non-zero days; CV² is the squared
    coefficient of variation of the non-zero quantities.

    Parameters
    ----------
    daily
        Daily table after the price join.
    adi_cut, cv2_cut
        Classification cut-offs (1.32 and 0.49 in the literature).
    long_run_days
        Threshold for counting series with a long run of consecutive zero days.

    Returns
    -------
    dict[str, Any]
        Class counts overall and per department, ADI / CV² distributions, longest
        zero-run distribution and number of series with a run of at least
        ``long_run_days`` zeros.
    """
    nz = pl.col("units").filter(pl.col("units") > 0).cast(pl.Float64)
    per = daily.group_by(SERIES).agg(
        pl.col("dept_id").first(),
        pl.len().alias("n"),
        (pl.col("units") > 0).sum().alias("n_nz"),
        (nz.std(ddof=0) / nz.mean()).pow(2).alias("cv2"),
    )
    per = per.with_columns(
        adi=pl.when(pl.col("n_nz") > 0).then(pl.col("n") / pl.col("n_nz")),
    ).with_columns(
        cls=pl.when(pl.col("n_nz") < 2)
        .then(pl.lit("insufficient"))
        .when((pl.col("adi") < adi_cut) & (pl.col("cv2") < cv2_cut))
        .then(pl.lit("smooth"))
        .when(pl.col("adi") < adi_cut)
        .then(pl.lit("erratic"))
        .when(pl.col("cv2") < cv2_cut)
        .then(pl.lit("intermittent"))
        .otherwise(pl.lit("lumpy"))
    )
    by_dept = per.group_by("dept_id", "cls").len().sort("dept_id", "cls").iter_rows()
    dept_classes: dict[str, dict[str, int]] = {}
    for dept, cls, n in by_dept:
        dept_classes.setdefault(str(dept), {})[cls] = n

    runs = (
        daily.select(*SERIES, "units")
        .with_columns(z=pl.col("units") == 0)
        .with_columns(
            run=(pl.col("z") != pl.col("z").shift(1)).fill_null(True).cum_sum().over(SERIES)
        )
        .filter(pl.col("z"))
        .group_by(*SERIES, "run")
        .len()
        .group_by(SERIES)
        .agg(pl.col("len").max().alias("longest_zero_run"))
    )
    longest = (
        per.select(SERIES)
        .join(runs, on=SERIES, how="left")
        .with_columns(pl.col("longest_zero_run").fill_null(0))
    )
    return {
        "adi_cut": adi_cut,
        "cv2_cut": cv2_cut,
        "classes": {k: v for k, v in per.group_by("cls").len().sort("cls").iter_rows()},
        "classes_by_dept": dept_classes,
        "adi": describe(per["adi"], nd=3),
        "cv2": describe(per["cv2"], nd=3),
        "longest_zero_run_days": describe(longest["longest_zero_run"].cast(pl.Float64), nd=1),
        "long_run_threshold_days": long_run_days,
        "n_series_with_long_zero_run": int((longest["longest_zero_run"] >= long_run_days).sum()),
        "daily_units": describe(daily["units"].cast(pl.Float64), nd=1),
    }


# --------------------------------------------------------------------------- prices / promo
def price_change_stats(prices: pl.DataFrame) -> dict[str, Any]:
    """Count week-to-week price changes and distinct price levels per series.

    Parameters
    ----------
    prices
        Price table restricted to the weeks covered by the sales data.

    Returns
    -------
    dict[str, Any]
        Distributions overall and median by department, plus shares of series with at
        least 1, 3, 5 and 10 changes, and the number of series with a missing price week
        between their first and last listed week (a gap after launch).
    """
    cents = (pl.col("sell_price").cast(pl.Float64) * 100).round(0)
    per = prices.group_by(SERIES).agg(
        pl.col("dept_id").first(),
        pl.col("price_changed").sum().alias("n_changes"),
        cents.n_unique().alias("n_levels"),
        pl.len().alias("n_weeks"),
        (pl.col("week_idx").max() - pl.col("week_idx").min() + 1).alias("span_weeks"),
    )
    n = per["n_changes"]
    return {
        "n_series": per.height,
        "n_series_with_price_gap_after_launch": int((per["span_weeks"] != per["n_weeks"]).sum()),
        "changes_per_series": describe(n.cast(pl.Float64), nd=1),
        "distinct_prices_per_series": describe(per["n_levels"].cast(pl.Float64), nd=1),
        "share_series_with_at_least": {str(k): _r((n >= k).mean()) for k in (1, 3, 5, 10)},
        "n_series_with_at_least": {str(k): int((n >= k).sum()) for k in (1, 3, 5, 10)},
        "median_changes_by_dept": {
            str(k): _r(v)
            for k, v in per.group_by("dept_id")
            .agg(pl.col("n_changes").median())
            .sort("dept_id")
            .iter_rows()
        },
        "share_weeks_with_change": _r(prices["price_changed"].mean()),
    }


def promo_episodes(prices: pl.DataFrame) -> pl.DataFrame:
    """Return one row per run of consecutive promo weeks with how the run ended.

    ``end`` is ``price_up`` when the next week's price is higher than the last promo
    price (a temporary reduction ending), ``expired`` when the price stayed at or below
    it and only the trailing regular price caught up (a permanent cut), and
    ``censored`` when the run reaches the last week of the series.

    Parameters
    ----------
    prices
        Price table with ``promo`` and ``sell_price``, sorted by series and week.

    Returns
    -------
    pl.DataFrame
        ``store_id``, ``item_id``, ``dept_id``, ``length``, ``max_discount``, ``end``.
    """
    cents = (pl.col("sell_price").cast(pl.Float64) * 100).round(0)
    p = prices.sort(*SERIES, "week_idx").with_columns(
        cents=cents,
        next_cents=cents.shift(-1).over(SERIES),
        run=(pl.col("promo") != pl.col("promo").shift(1)).fill_null(True).cum_sum().over(SERIES),
    )
    ep = (
        p.filter(pl.col("promo"))
        .group_by(*SERIES, "run")
        .agg(
            pl.col("dept_id").first(),
            pl.len().alias("length"),
            pl.col("discount").max().alias("max_discount"),
            pl.col("cents").last().alias("last_cents"),
            pl.col("next_cents").last().alias("next_cents"),
        )
    )
    end = (
        pl.when(pl.col("next_cents").is_null())
        .then(pl.lit("censored"))
        .when(pl.col("next_cents") > pl.col("last_cents"))
        .then(pl.lit("price_up"))
        .otherwise(pl.lit("expired"))
    )
    return ep.with_columns(end=end).select(*SERIES, "dept_id", "length", "max_discount", "end")


def promo_stats(prices: pl.DataFrame, window_weeks: int) -> dict[str, Any]:
    """Promo-week shares, discount depth by department and promo-episode endings.

    Parameters
    ----------
    prices
        Price table restricted to the weeks covered by the sales data.
    window_weeks
        Trailing window of the regular price (for interpreting expired episodes).

    Returns
    -------
    dict[str, Any]
        Promo statistics.
    """
    promo = prices.filter(pl.col("promo"))
    depth_by_dept = {}
    for dept in sorted(promo["dept_id"].unique().cast(pl.String).to_list()):
        d = promo.filter(pl.col("dept_id") == dept)["discount"].cast(pl.Float64)
        depth_by_dept[dept] = describe(d, qs=(0.5, 0.9, 0.95, 0.99), nd=4)
    ep = promo_episodes(prices)
    expired = ep.filter(pl.col("end") == "expired")
    by_end: dict[str, dict[str, Any]] = {}
    for end in sorted(ep["end"].unique().to_list()):
        e = ep.filter(pl.col("end") == end)
        by_end[end] = {
            "n_episodes": e.height,
            "promo_weeks": int(e["length"].sum()),
            "length_weeks": describe(e["length"].cast(pl.Float64), qs=(0.5, 0.9), nd=1),
            "max_discount": describe(e["max_discount"].cast(pl.Float64), qs=(0.5, 0.9), nd=4),
        }
    return {
        "share_weeks_promo": _r(prices["promo"].mean()),
        "share_weeks_promo_by_dept": _share_by(prices, "dept_id", pl.col("promo")),
        "share_weeks_promo_by_store": _share_by(prices, "store_id", pl.col("promo")),
        "n_series_ever_promo": int(promo.select(SERIES).unique().height),
        "discount_depth_overall": describe(promo["discount"].cast(pl.Float64), nd=4),
        "discount_depth_by_dept": depth_by_dept,
        "n_promo_weeks_discount_over_50pct": int((promo["discount"] > 0.5).sum()),
        "episodes": {
            "n": ep.height,
            "by_end": by_end,
            "length_weeks": describe(ep["length"].cast(pl.Float64), nd=1),
            "expired_length_equals_window_minus_1": int(
                (expired["length"] == window_weeks - 1).sum()
            ),
        },
    }


def price_level_stats(prices: pl.DataFrame) -> dict[str, Any]:
    """Distribution of the sell price and of the relative price.

    Parameters
    ----------
    prices
        Price table restricted to the weeks covered by the sales data.

    Returns
    -------
    dict[str, Any]
        Sell-price and relative-price distributions.
    """
    return {
        "sell_price": describe(prices["sell_price"].cast(pl.Float64), nd=2),
        "sell_price_by_dept_median": {
            str(k): _r(v, 2)
            for k, v in prices.group_by("dept_id")
            .agg(pl.col("sell_price").median())
            .sort("dept_id")
            .iter_rows()
        },
        "rel_price": describe(prices["rel_price"].cast(pl.Float64), nd=4),
    }


# --------------------------------------------------------------------------- assemble
def profile_data(
    cfg: DictConfig,
    long_all: pl.DataFrame,
    calendar: pl.DataFrame,
    prices: pl.DataFrame,
    daily: pl.DataFrame,
    panel: pl.DataFrame,
) -> dict[str, Any]:
    """Compute the full data profile.

    Parameters
    ----------
    cfg
        Composed project config.
    long_all
        Every in-scope item-store-day before dropping pre-launch days.
    calendar, prices, daily, panel
        Outputs of the earlier ingest steps.

    Returns
    -------
    dict[str, Any]
        JSON-serialisable profile.
    """
    last_week = int(daily["week_idx"].max())
    prices_in = prices.filter(pl.col("week_idx") <= last_week)
    series_counts = {
        f"{s}/{d}": n
        for s, d, n in daily.select(SERIES + ["dept_id"])
        .unique()
        .group_by("store_id", "dept_id")
        .len()
        .sort("store_id", "dept_id")
        .iter_rows()
    }
    return {
        "scope": {
            "subset": cfg.data.subset,
            "state": cfg.data.state,
            "category": cfg.data.category,
            "stores": sorted(daily["store_id"].unique().cast(pl.String).to_list()),
            "depts": sorted(daily["dept_id"].unique().cast(pl.String).to_list()),
            "n_items": daily["item_id"].n_unique(),
            "n_series": daily.select(SERIES).unique().height,
            "series_by_store_dept": series_counts,
        },
        "dates": {
            "calendar_days": calendar.height,
            "calendar_first": str(calendar["date"].min()),
            "calendar_last": str(calendar["date"].max()),
            "sales_first_day": int(daily["d"].min()),
            "sales_last_day": int(daily["d"].max()),
            "sales_first_date": str(daily["date"].min()),
            "sales_last_date": str(daily["date"].max()),
            "n_weeks_with_sales": last_week + 1,
            "n_partial_weeks_in_panel": int(
                panel.filter(pl.col("n_days") < 7)["week_idx"].n_unique()
            ),
            "price_weeks_in_file": prices["week_idx"].n_unique(),
        },
        "rows": prelaunch_stats(long_all, daily),
        "rows_weekly_panel": panel.height,
        "rows_prices_in_sales_range": prices_in.height,
        "launch": launch_stats(daily),
        "zero_share": zero_share_stats(daily, panel),
        "intermittency": intermittency_stats(
            daily, float(cfg.data.intermittency.adi_cut), float(cfg.data.intermittency.cv2_cut)
        ),
        "price_levels": price_level_stats(prices_in),
        "price_changes": price_change_stats(prices_in),
        "promo": {
            "threshold": float(cfg.data.promo.threshold),
            "window_weeks": int(cfg.data.promo.window_weeks),
            **promo_stats(prices_in, int(cfg.data.promo.window_weeks)),
        },
    }
