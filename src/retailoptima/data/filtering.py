"""Scope filtering: CA stores, FOODS category, configured departments."""

from __future__ import annotations

import polars as pl
from omegaconf import DictConfig


def selected_stores(cfg: DictConfig) -> list[str]:
    """Return the stores in scope for ``cfg.data.subset``.

    Parameters
    ----------
    cfg
        Composed project config.

    Returns
    -------
    list[str]
        ``data.stores`` for the full scope, ``data.dev_stores`` for ``subset=dev``.

    Raises
    ------
    ValueError
        If ``data.subset`` is neither ``full`` nor ``dev``.
    """
    subset = cfg.data.subset
    if subset == "full":
        return list(cfg.data.stores)
    if subset == "dev":
        return list(cfg.data.dev_stores)
    raise ValueError(f"data.subset must be 'full' or 'dev', got {subset!r}")


def filter_scope(lf: pl.LazyFrame, cfg: DictConfig) -> pl.LazyFrame:
    """Keep rows of the configured stores and departments.

    Works on both the sales file (has ``state_id``, ``cat_id``, ``dept_id``) and the
    price file (only ``store_id`` and ``item_id``; department is the item-id prefix).

    Parameters
    ----------
    lf
        Lazy frame with at least ``store_id`` and ``item_id``.
    cfg
        Composed project config.

    Returns
    -------
    pl.LazyFrame
        Filtered lazy frame (nothing is collected).
    """
    cols = lf.collect_schema().names()
    stores = selected_stores(cfg)
    depts = list(cfg.data.depts)

    dept = pl.col("dept_id") if "dept_id" in cols else dept_from_item(pl.col("item_id"))
    pred = pl.col("store_id").is_in(stores) & dept.is_in(depts)
    if "state_id" in cols:
        pred = pred & (pl.col("state_id") == cfg.data.state)
    if "cat_id" in cols:
        pred = pred & (pl.col("cat_id") == cfg.data.category)
    return lf.filter(pred)


def id_dtypes(cfg: DictConfig) -> dict[str, pl.DataType]:
    """Return fixed dtypes for id columns so every output file encodes them identically.

    Stores and departments are ``pl.Enum`` over the full configured lists (also for the
    dev subset); ``item_id`` is ``pl.Categorical``.

    Parameters
    ----------
    cfg
        Composed project config.

    Returns
    -------
    dict[str, pl.DataType]
        Mapping ``column -> dtype`` for ``store_id``, ``dept_id`` and ``item_id``.
    """
    return {
        "store_id": pl.Enum(list(cfg.data.stores)),
        "dept_id": pl.Enum(list(cfg.data.depts)),
        "item_id": pl.Categorical(),
    }


def dept_from_item(item: pl.Expr) -> pl.Expr:
    """Derive the department from an M5 item id (``FOODS_3_090`` -> ``FOODS_3``).

    Parameters
    ----------
    item
        String expression holding item ids of the form ``<CAT>_<n>_<nnn>``.

    Returns
    -------
    pl.Expr
        Department id expression.
    """
    return item.str.replace(r"_\d+$", "")
