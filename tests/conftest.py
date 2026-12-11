from pathlib import Path

import pytest
from omegaconf import DictConfig

from retailoptima.utils.config import load_config
from retailoptima.utils.paths import project_root


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return project_root()


@pytest.fixture
def cfg() -> DictConfig:
    """Default composed config."""
    return load_config()


@pytest.fixture
def dev_cfg() -> DictConfig:
    """Config with the single-store dev subset."""
    return load_config(["data.subset=dev"])
