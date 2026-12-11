"""Peak-memory and timing records for pipeline steps (one process per step)."""

from __future__ import annotations

import json
import resource
import sys
from pathlib import Path
from typing import Any


def peak_rss_mb() -> float:
    """Return this process's peak resident set size in MiB.

    ``ru_maxrss`` is the high-water mark for the whole process lifetime, so call it at
    the end of a step that runs in its own process to get that step's peak.

    Returns
    -------
    float
        Peak RSS in MiB.
    """
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes.
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def record_step(path: Path, step: str, **fields: Any) -> dict[str, Any]:
    """Merge one step's record into a JSON file keyed by step name.

    Parameters
    ----------
    path
        JSON file to update (created if missing).
    step
        Step name; an existing record for it is replaced.
    **fields
        Values to store, e.g. ``peak_rss_mb``, ``wall_s``, ``rows_out``.

    Returns
    -------
    dict[str, Any]
        The full updated mapping.
    """
    data: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    data[step] = fields
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return data
