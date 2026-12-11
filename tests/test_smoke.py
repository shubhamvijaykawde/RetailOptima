import importlib

import pytest

import retailoptima

SUBPACKAGES = ["data", "features", "forecasting", "elasticity", "optimization", "utils"]


def test_version_exposed():
    assert isinstance(retailoptima.__version__, str)
    assert retailoptima.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_import(name):
    importlib.import_module(f"retailoptima.{name}")
