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


@pytest.fixture
def tiny_overrides(tmp_path: Path) -> list[str]:
    """Hydra overrides pointing raw/interim/processed/reports at a tiny synthetic M5 set."""
    from fixtures.m5_tiny import write_tiny_m5

    write_tiny_m5(tmp_path / "raw")
    return [
        f"paths.raw={tmp_path / 'raw'}",
        f"paths.interim={tmp_path / 'interim'}",
        f"paths.processed={tmp_path / 'processed'}",
        f"paths.reports={tmp_path / 'reports'}",
    ]


@pytest.fixture
def tiny_cfg(tiny_overrides: list[str]) -> DictConfig:
    """Full-scope config on the tiny synthetic M5 set."""
    return load_config(tiny_overrides)
