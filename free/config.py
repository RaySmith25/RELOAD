from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"configuration {path} must contain a mapping")
    return value


def require_path(config: dict[str, Any], dotted_key: str) -> Path:
    value: Any = config
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(f"missing configuration key: {dotted_key}")
        value = value[part]
    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"{dotted_key} does not exist: {path}")
    return path

