"""RetailOptima: demand forecasting, causal price elasticity and promotion optimization."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("retailoptima")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
