"""Hydra config loading shared by pipeline scripts, tests and the Streamlit app."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from retailoptima.utils.paths import project_root

CONFIG_NAME = "config"


def load_config(
    overrides: Sequence[str] | None = None,
    config_dir: Path | None = None,
) -> DictConfig:
    """Compose the project config with Hydra's compose API.

    Parameters
    ----------
    overrides
        Hydra override strings, e.g. ``["data.subset=dev"]``.
    config_dir
        Directory holding ``config.yaml``; defaults to ``<project root>/conf``.

    Returns
    -------
    DictConfig
        The composed configuration.
    """
    conf_dir = (config_dir or project_root() / "conf").resolve()
    with initialize_config_dir(config_dir=str(conf_dir), version_base="1.3"):
        return compose(config_name=CONFIG_NAME, overrides=list(overrides or []))
