"""Data-ingest pipeline CLI.

Usage::

    python -m retailoptima.data.pipeline <step> [hydra overrides ...]

Steps: ``calendar``, ``prices``, ``sales``, ``panel``, ``profile`` or ``all``. Each step
reads its inputs from disk and writes Parquet/JSON, so every step can run in its own
process; ``all`` does exactly that, which makes each recorded peak RSS belong to one step.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable, Sequence

import polars as pl
import psutil
from omegaconf import DictConfig

from retailoptima.data.calendar import load_calendar, week_table
from retailoptima.data.io import OutputPaths, RawPaths, output_paths, raw_paths, write_parquet
from retailoptima.data.panel import build_weekly_panel
from retailoptima.data.prices import load_prices
from retailoptima.data.profile import profile_data
from retailoptima.data.sales import attach_prices, load_sales_wide, to_long
from retailoptima.utils.config import load_config
from retailoptima.utils.memory import peak_rss_mb, record_step

StepFn = Callable[[DictConfig, RawPaths, OutputPaths], int]


def step_calendar(cfg: DictConfig, raw: RawPaths, out: OutputPaths) -> int:
    """Parse the calendar and write it to Parquet; return the row count."""
    cal = load_calendar(raw.calendar, state=cfg.data.state)
    write_parquet(cal, out.calendar)
    return cal.height


def step_prices(cfg: DictConfig, raw: RawPaths, out: OutputPaths) -> int:
    """Load in-scope prices with the promo flag and write them; return the row count."""
    weeks = week_table(pl.read_parquet(out.calendar))
    prices = load_prices(raw.prices, cfg, weeks)
    write_parquet(prices, out.prices)
    return prices.height


def step_sales(cfg: DictConfig, raw: RawPaths, out: OutputPaths) -> int:
    """Build the long daily sales table with prices; return the row count."""
    long = to_long(load_sales_wide(raw.sales, cfg), cfg)
    daily = attach_prices(
        long,
        pl.read_parquet(out.calendar),
        pl.read_parquet(out.prices),
        drop_prelaunch=bool(cfg.data.drop_prelaunch),
    )
    del long
    write_parquet(daily, out.sales_daily)
    return daily.height


def step_panel(cfg: DictConfig, raw: RawPaths, out: OutputPaths) -> int:
    """Aggregate the daily table to the weekly panel; return the row count."""
    panel = build_weekly_panel(pl.read_parquet(out.sales_daily), pl.read_parquet(out.calendar))
    write_parquet(panel, out.weekly_panel)
    return panel.height


def step_profile(cfg: DictConfig, raw: RawPaths, out: OutputPaths) -> int:
    """Compute the data profile JSON; return the number of top-level sections."""
    profile = profile_data(
        cfg,
        long_all=to_long(load_sales_wide(raw.sales, cfg), cfg),
        calendar=pl.read_parquet(out.calendar),
        prices=pl.read_parquet(out.prices),
        daily=pl.read_parquet(out.sales_daily),
        panel=pl.read_parquet(out.weekly_panel),
    )
    out.profile.parent.mkdir(parents=True, exist_ok=True)
    out.profile.write_text(json.dumps(profile, indent=2) + "\n")
    return len(profile)


STEPS: dict[str, StepFn] = {
    "calendar": step_calendar,
    "prices": step_prices,
    "sales": step_sales,
    "panel": step_panel,
    "profile": step_profile,
}


def run_step(name: str, overrides: Sequence[str] = ()) -> dict[str, float | int]:
    """Run one step in this process and record its peak RSS and wall time.

    Parameters
    ----------
    name
        Step name, a key of :data:`STEPS`.
    overrides
        Hydra overrides, e.g. ``["data.subset=dev"]``.

    Returns
    -------
    dict[str, float | int]
        The record written to the steps JSON.
    """
    cfg = load_config(overrides)
    raw, out = raw_paths(cfg), output_paths(cfg)
    baseline = psutil.Process().memory_info().rss / 2**20
    start = time.perf_counter()
    rows = STEPS[name](cfg, raw, out)
    record = {
        "rows_out": rows,
        "wall_s": round(time.perf_counter() - start, 2),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "baseline_rss_mb": round(baseline, 1),
    }
    record_step(out.steps, name, **record)
    return record


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point: ``<step> [overrides...]``; ``all`` runs each step in a subprocess."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in (*STEPS, "all"):
        raise SystemExit(f"usage: pipeline {{{'|'.join((*STEPS, 'all'))}}} [overrides...]")
    step, overrides = args[0], args[1:]
    if step == "all":
        for name in STEPS:
            subprocess.run(
                [sys.executable, "-m", "retailoptima.data.pipeline", name, *overrides],
                check=True,
            )
        return
    record = run_step(step, overrides)
    print(f"[ingest:{step}] {json.dumps(record)}")


if __name__ == "__main__":
    main()
