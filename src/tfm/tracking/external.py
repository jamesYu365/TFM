"""Track only external source trees actually imported by the current process."""

import importlib.metadata
import json
import sys
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlparse

import yaml

from tfm.paths import PROJECT_ROOT


def verify_editable(root, spec, checkout):
    if spec["mode"] != "editable":
        raise ValueError(f"Imported reference checkout {checkout}; declare an editable uv source")
    package = spec["package"]
    config = tomllib.loads((root / "pyproject.toml").read_text())
    source = config.get("tool", {}).get("uv", {}).get("sources", {}).get(package, {})
    if (
        not isinstance(source, dict)
        or source.get("editable") is not True
        or (root / source.get("path", "")).resolve() != checkout
    ):
        raise ValueError(f"Loaded external package {package} has no matching editable uv source")
    try:
        distribution = importlib.metadata.distribution(package)
        direct = json.loads(distribution.read_text("direct_url.json") or "{}")
    except importlib.metadata.PackageNotFoundError as error:
        raise ValueError(f"Run uv sync for editable package {package}") from error
    url = urlparse(direct.get("url", ""))
    if (
        url.scheme != "file"
        or url.netloc not in {"", "localhost"}
        or Path(unquote(url.path)).resolve() != checkout
        or direct.get("dir_info", {}).get("editable") is not True
    ):
        raise ValueError(f"Installed source differs from {checkout}; run uv sync, avoid PYTHONPATH")


def loaded_repositories(root=PROJECT_ROOT, modules=None):
    """Find imports by actual file location; never import configured packages to inspect them."""
    external = root / "external"
    if not external.is_dir():
        return {}
    external = external.resolve()
    imported = {}
    for name, module in list((sys.modules if modules is None else modules).items()):
        filename = vars(module).get("__file__") if module is not None else None
        if not isinstance(filename, str):
            continue
        path = Path(filename).resolve()
        if path.is_relative_to(external):
            imported[name] = path
    if not imported:
        return {}
    registry = root / "configs/repositories.yaml"
    specs = yaml.safe_load(registry.read_text())["repositories"] if registry.is_file() else {}
    result = {}
    for module, path in imported.items():
        matches = [
            (name, spec, (root / spec["path"]).resolve())
            for name, spec in specs.items()
            if path.is_relative_to((root / spec["path"]).resolve())
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Imported external module {module} needs an unambiguous registry entry"
            )
        name, spec, checkout = matches[0]
        if not checkout.is_relative_to(external) or not (checkout / ".git").is_dir():
            raise ValueError(f"Expected an independent external Git checkout: {checkout}")
        if name not in result:
            verify_editable(root, spec, checkout)
            result[name] = {"path": checkout, "spec": spec, "modules": {}}
        result[name]["modules"][module] = str(path.relative_to(checkout))
    return result
