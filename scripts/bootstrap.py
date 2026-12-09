"""Create local storage and .env; uses only Python's standard library."""

import argparse
import getpass
import shlex
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nvme-root", type=Path, default=Path("/nvme") / getpass.getuser())
    p.add_argument("--data-root", type=Path, default=Path("/data") / getpass.getuser())
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    nvme, data = args.nvme_root.resolve(), args.data_root.resolve()
    scratch = nvme / "scratch/TFM"
    values = {
        "UV_PROJECT_ENVIRONMENT": nvme / "envs/tfm",
        "UV_CACHE_DIR": nvme / "uv/cache",
        "UV_PYTHON_INSTALL_DIR": nvme / "uv/python",
        "TFM_DATA_DIR": data / "datasets/TFM",
        "TFM_MODEL_DIR": data / "models/TFM",
        "TFM_OUTPUT_DIR": data / "experiments/TFM",
        "TFM_SCRATCH_DIR": scratch,
        "TMPDIR": scratch / "tmp",
        "HF_HOME": data / "models/TFM/.hf_home",
        "HF_DATASETS_CACHE": data / "datasets/TFM/hf_cache",
        "TABARENA_CACHE": data / "datasets/TFM/tabarena_cache",
        "TORCH_EXTENSIONS_DIR": scratch / "torch-extensions",
        "TRITON_CACHE_DIR": scratch / "triton",
        "TORCHINDUCTOR_CACHE_DIR": scratch / "inductor",
        "PRE_COMMIT_HOME": scratch / "pre-commit",
    }
    text = f'export PATH={shlex.quote(str(nvme / "uv/bin"))}:"$PATH"\n'
    text += "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in values.items())
    env = root / ".env"
    if env.exists() and env.read_text() != text:
        p.error(".env already exists with different contents; edit it manually")
    links = {"data": "TFM_DATA_DIR", "models": "TFM_MODEL_DIR", "outputs": "TFM_OUTPUT_DIR"}
    for name, key in links.items():
        link = root / name
        if (link.exists() or link.is_symlink()) and not (
            link.is_symlink() and link.resolve() == values[key]
        ):
            p.error(f"Refusing to replace existing path: {link}")
    for v in values.values():
        v.mkdir(parents=True, exist_ok=True)
    env.write_text(text)
    for name, key in links.items():
        link = root / name
        if not link.is_symlink():
            link.symlink_to(values[key], target_is_directory=True)
    print("Storage ready. Run: source .env && uv sync --locked")


if __name__ == "__main__":
    main()
