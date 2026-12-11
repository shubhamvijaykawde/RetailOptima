import mlflow
import pytest
from omegaconf import OmegaConf

from retailoptima.utils.tracking import resolve_tracking_uri, setup_mlflow


@pytest.fixture
def restore_tracking_uri():
    previous = mlflow.get_tracking_uri()
    yield
    mlflow.set_tracking_uri(previous)


def _cfg(experiment_name: str = "test-exp"):
    return OmegaConf.create(
        {
            "mlflow": {
                "tracking_uri": "sqlite:///mlflow.db",
                "artifact_dir": "mlruns",
                "experiment_name": experiment_name,
            }
        }
    )


def test_relative_sqlite_uri_made_absolute(tmp_path):
    uri = resolve_tracking_uri("sqlite:///mlflow.db", tmp_path)
    assert uri == "sqlite:///" + (tmp_path / "mlflow.db").resolve().as_posix()


def test_non_sqlite_uri_unchanged(tmp_path):
    assert resolve_tracking_uri("http://localhost:5000", tmp_path) == "http://localhost:5000"


@pytest.mark.usefixtures("restore_tracking_uri")
def test_setup_mlflow_logs_run_to_tmp_store(tmp_path):
    exp_id = setup_mlflow(_cfg(), root=tmp_path)

    with mlflow.start_run(experiment_id=exp_id) as run:
        mlflow.log_param("alpha", 0.5)
        mlflow.log_metric("wape", 0.123)
        (tmp_path / "note.txt").write_text("hello")
        mlflow.log_artifact(str(tmp_path / "note.txt"))

    fetched = mlflow.get_run(run.info.run_id)
    assert fetched.data.params["alpha"] == "0.5"
    assert fetched.data.metrics["wape"] == pytest.approx(0.123)
    assert (tmp_path / "mlflow.db").is_file()
    assert list((tmp_path / "mlruns").rglob("note.txt")), "artifact not stored under mlruns/"


@pytest.mark.usefixtures("restore_tracking_uri")
def test_setup_mlflow_is_idempotent(tmp_path):
    first = setup_mlflow(_cfg(), root=tmp_path)
    second = setup_mlflow(_cfg(), root=tmp_path)
    assert first == second
