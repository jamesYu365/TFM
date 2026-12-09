import subprocess
import sys

from tfm.paths import PROJECT_ROOT


def test_bootstrap_creates_real_project_directories_and_is_repeatable(tmp_path):
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    script = scripts / "bootstrap.py"
    script.write_bytes((PROJECT_ROOT / "scripts/bootstrap.py").read_bytes())
    command = [sys.executable, str(script), "--nvme-root", str(tmp_path / "nvme")]
    subprocess.run(command, check=True)
    for name in ["data", "models", "outputs"]:
        folder = project / name
        assert folder.is_dir() and not folder.is_symlink()
    marker = project / "data/keep.txt"
    marker.write_text("preserve")
    subprocess.run(command, check=True)
    assert marker.read_text() == "preserve"
    assert str(project / "models") in (project / ".env").read_text()
