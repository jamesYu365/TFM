"""Create local storage and .env; uses only Python's standard library."""

import argparse
import getpass
import shlex
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nvme-root", type=Path, default=Path("/nvme") / getpass.getuser())
    p.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    nvme, data = args.nvme_root.resolve(), args.data_root.resolve()
    scratch = nvme / "scratch/TFM"
    build_cache = scratch / "torch-2.14.1-cu130"
    values = {
        "UV_PROJECT_ENVIRONMENT": nvme / "envs/tfm",
        "UV_CACHE_DIR": nvme / "uv/cache",
        "UV_PYTHON_INSTALL_DIR": nvme / "uv/python",
        "TFM_DATA_DIR": data / "data",
        "TFM_MODEL_DIR": data / "models",
        "TFM_OUTPUT_DIR": data / "outputs",
        "TFM_SCRATCH_DIR": scratch,
        "TMPDIR": scratch / "tmp",
        "HF_HOME": data / "models/.hf_home",
        "HF_DATASETS_CACHE": data / "data/hf_cache",
        "TABARENA_CACHE": data / "data/tabarena_cache",
        "TORCH_EXTENSIONS_DIR": build_cache / "torch-extensions",
        "TRITON_CACHE_DIR": build_cache / "triton",
        "TORCHINDUCTOR_CACHE_DIR": build_cache / "inductor",
        "PRE_COMMIT_HOME": scratch / "pre-commit",
    }
    text = f'export PATH={shlex.quote(str(nvme / "uv/bin"))}:"$PATH"\n'
    text += "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in values.items())
    text += "export HF_ENDPOINT=https://hf-mirror.com\n"
    text += "export HF_HUB_DISABLE_XET=1\n"
    text += "export TFM_DOWNLOAD_DIRECT=1\n"
    text += (
        'export NO_PROXY="${NO_PROXY:+${NO_PROXY},}mirrors.huaweicloud.com,repo.huaweicloud.com"\n'
    )
    text += 'export no_proxy="$NO_PROXY"\n'
    env = root / ".env"
    if env.exists() and env.read_text() != text:
        p.error(".env already exists with different contents; edit it manually")
    for key in ["TFM_DATA_DIR", "TFM_MODEL_DIR", "TFM_OUTPUT_DIR"]:
        if values[key].is_symlink():
            p.error(f"Expected a real resource directory: {values[key]}")
    for v in values.values():
        v.mkdir(parents=True, exist_ok=True)
    env.write_text(text)
    print("Storage ready. Run: source .env && uv sync --locked")


if __name__ == "__main__":
    main()
