from pathlib import Path

from retailoptima.utils.paths import ROOT_ENV_VAR, project_root, resolve_path


def test_project_root_has_markers(repo_root):
    assert (repo_root / "pyproject.toml").is_file()
    assert (repo_root / "conf" / "config.yaml").is_file()


def test_env_var_overrides_root(monkeypatch, tmp_path):
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    assert project_root() == tmp_path.resolve()


def test_resolve_relative_path(tmp_path):
    assert resolve_path("data/raw", root=tmp_path) == tmp_path / "data" / "raw"


def test_resolve_absolute_path_unchanged(tmp_path):
    absolute = tmp_path / "x.parquet"
    assert resolve_path(absolute, root=Path("ignored")) == absolute
