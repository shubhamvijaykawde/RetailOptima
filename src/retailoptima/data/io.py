"""Input/output paths for the data stage and a Parquet writer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl
from omegaconf import DictConfig

from retailoptima.utils.paths import resolve_path


@dataclass(frozen=True)
class RawPaths:
    """Locations of the three Kaggle M5 input files."""

    calendar: Path
    sales: Path
    prices: Path


@dataclass(frozen=True)
class OutputPaths:
    """Locations of everything the data stage writes."""

    calendar: Path
    prices: Path
    sales_daily: Path
    weekly_panel: Path
    profile: Path
    steps: Path


def raw_paths(cfg: DictConfig, root: Path | None = None) -> RawPaths:
    """Return the raw M5 file paths from config.

    Parameters
    ----------
    cfg
        Composed project config.
    root
        Project root for relative paths; defaults to the detected root.

    Returns
    -------
    RawPaths
        Absolute paths of calendar, sales and price CSVs.
    """
    raw = resolve_path(cfg.paths.raw, root)
    files = cfg.data.files
    return RawPaths(
        calendar=raw / files.calendar,
        sales=raw / files.sales,
        prices=raw / files.prices,
    )


def output_paths(cfg: DictConfig, root: Path | None = None) -> OutputPaths:
    """Return output paths; the dev subset writes into gitignored ``dev/`` subfolders.

    Parameters
    ----------
    cfg
        Composed project config.
    root
        Project root for relative paths; defaults to the detected root.

    Returns
    -------
    OutputPaths
        Absolute output paths for the configured ``data.subset``.
    """
    out = cfg.data.outputs
    if cfg.data.subset == "dev":
        # Dev runs never touch DVC outputs or git-tracked reports/.
        interim = resolve_path(cfg.paths.interim, root) / "dev"
        processed = resolve_path(cfg.paths.processed, root) / "dev"
        reports = interim / "reports"
    else:
        interim = resolve_path(cfg.paths.interim, root)
        processed = resolve_path(cfg.paths.processed, root)
        reports = resolve_path(cfg.paths.reports, root) / out.reports_dir
    return OutputPaths(
        calendar=interim / out.calendar,
        prices=interim / out.prices,
        sales_daily=processed / out.sales_daily,
        weekly_panel=processed / out.weekly_panel,
        profile=reports / out.profile,
        steps=reports / out.steps,
    )


def write_parquet(df: pl.DataFrame, path: Path) -> Path:
    """Write ``df`` to ``path`` as zstd-compressed Parquet, creating parent folders.

    Parameters
    ----------
    df
        Frame to write.
    path
        Destination file.

    Returns
    -------
    Path
        The written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd", statistics=True)
    return path
