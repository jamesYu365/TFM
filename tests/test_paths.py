from tfm.paths import PROJECT_ROOT, Paths


def test_paths_are_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ["DATA", "MODEL", "OUTPUT", "SCRATCH"]:
        monkeypatch.delenv(f"TFM_{name}_DIR", raising=False)
    assert Paths.resolve().data == (PROJECT_ROOT / "data").resolve()
    monkeypatch.setenv("TFM_DATA_DIR", str(tmp_path / "external"))
    assert Paths.resolve().data == tmp_path / "external"


def test_relative_override_is_project_relative(monkeypatch):
    monkeypatch.setenv("TFM_MODEL_DIR", "local-models")
    assert Paths.resolve().models == PROJECT_ROOT / "local-models"
