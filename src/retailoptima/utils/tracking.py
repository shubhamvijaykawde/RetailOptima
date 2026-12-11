"""MLflow setup: local SQLite tracking store, artifacts under ``mlruns/``."""

from __future__ import annotations

from pathlib import Path

import mlflow
from omegaconf import DictConfig

from retailoptima.utils.paths import project_root, resolve_path

_SQLITE_PREFIX = "sqlite:///"


def resolve_tracking_uri(uri: str, root: Path) -> str:
    """Make a relative ``sqlite:///`` URI absolute against ``root``; leave others unchanged.

    Parameters
    ----------
    uri
        Tracking URI from config, e.g. ``sqlite:///mlflow.db``.
    root
        Directory that relative database paths are resolved against.

    Returns
    -------
    str
        Tracking URI with an absolute database path.
    """
    if not uri.startswith(_SQLITE_PREFIX):
        return uri
    db_path = Path(uri.removeprefix(_SQLITE_PREFIX))
    if not db_path.is_absolute():
        db_path = root / db_path
    return _SQLITE_PREFIX + db_path.resolve().as_posix()


def setup_mlflow(cfg: DictConfig, root: Path | None = None) -> str:
    """Point MLflow at the configured store and activate the configured experiment.

    New experiments get ``<root>/<cfg.mlflow.artifact_dir>`` as artifact location; an
    existing experiment keeps the location it was created with.

    Parameters
    ----------
    cfg
        Composed config with an ``mlflow`` section (``tracking_uri``, ``artifact_dir``,
        ``experiment_name``).
    root
        Base directory for relative paths; defaults to the project root.

    Returns
    -------
    str
        The experiment id.
    """
    base = root if root is not None else project_root()
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg.mlflow.tracking_uri, base))

    name = cfg.mlflow.experiment_name
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        artifact_dir = resolve_path(cfg.mlflow.artifact_dir, base)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        experiment_id = mlflow.create_experiment(name, artifact_location=artifact_dir.as_uri())
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id
