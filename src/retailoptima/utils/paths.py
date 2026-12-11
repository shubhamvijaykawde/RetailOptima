"""Project-root discovery and path resolution (pathlib only, no hard-coded drives)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_ENV_VAR = "RETAILOPTIMA_ROOT"
_MARKER = "pyproject.toml"


def _search_upwards(start: Path) -> Path | None:
    for candidate in (start, *start.parents):
        if (candidate / _MARKER).is_file() and (candidate / "conf").is_dir():
            return candidate
    return None


def project_root() -> Path:
    """Return the repository root.

    Resolution order: the ``RETAILOPTIMA_ROOT`` environment variable, then the first parent
    of this file containing ``pyproject.toml`` and ``conf/``, then the same search from the
    current working directory.

    Returns
    -------
    Path
        Absolute path of the project root.

    Raises
    ------
    FileNotFoundError
        If no root can be found.
    """
    env_root = os.environ.get(ROOT_ENV_VAR)
    if env_root:
        return Path(env_root).resolve()
    for start in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        found = _search_upwards(start)
        if found is not None:
            return found
    raise FileNotFoundError(f"Could not locate project root (no {_MARKER} with conf/ found).")


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    """Resolve a config path against the project root.

    Parameters
    ----------
    path
        Absolute path, or a path relative to the project root.
    root
        Root to resolve against; defaults to :func:`project_root`.

    Returns
    -------
    Path
        Absolute path.
    """
    p = Path(path)
    if p.is_absolute():
        return p
    return (root if root is not None else project_root()) / p
