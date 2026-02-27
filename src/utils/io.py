from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

import yaml


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r") as f:
        return json.load(f)


def save_yaml(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r") as f:
        return yaml.safe_load(f)


def resolve_path(base: str | Path, target: str | Path) -> Path:
    base_path = Path(base)
    target_path = Path(target)
    if target_path.is_absolute():
        return target_path
    return (base_path / target_path).resolve()
