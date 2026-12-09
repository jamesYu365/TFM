"""Inspect the selected environment and run a tiny CUDA smoke check."""

import importlib.metadata
import json
import os
import shutil
import subprocess
import sys

import torch

from tfm.paths import Paths

result = {
    "python": sys.version,
    "prefix": sys.prefix,
    "versions": {p: importlib.metadata.version(p) for p in ["torch", "tabicl", "triton"]},
    "cuda_runtime": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "compiled_architectures": torch.cuda.get_arch_list(),
    "toolchain": {
        name: subprocess.check_output([name, "--version"], text=True).strip()
        if shutil.which(name)
        else None
        for name in ["nvcc", "g++"]
    },
    "paths": {k: str(v) for k, v in vars(Paths.resolve()).items()},
}
if torch.cuda.is_available():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("Check occupancy and set CUDA_VISIBLE_DEVICES before CUDA tests")
    x = torch.eye(16, device="cuda")
    torch.testing.assert_close(x @ x, x)
    torch.cuda.synchronize()
    result["gpu"] = torch.cuda.get_device_name()
    result["cuda_smoke"] = "passed"
print(json.dumps(result, indent=2))
