"""Resolve local paths without depending on the working directory."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    data: Path
    models: Path
    outputs: Path
    scratch: Path

    @classmethod
    def resolve(cls):
        def get(variable, default):
            value = Path(os.environ.get(variable, str(PROJECT_ROOT / default))).expanduser()
            if not value.is_absolute():
                value = PROJECT_ROOT / value
            return value.resolve()

        return cls(
            get("TFM_DATA_DIR", "data"),
            get("TFM_MODEL_DIR", "models"),
            get("TFM_OUTPUT_DIR", "outputs"),
            get("TFM_SCRATCH_DIR", ".scratch"),
        )
