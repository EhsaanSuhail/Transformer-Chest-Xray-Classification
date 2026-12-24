"""YAML configuration with command-line overrides.

Relative paths written in the YAML file (``data.root``, ``experiment.output_dir``)
are resolved against the directory containing that YAML file, so a config works
from any working directory on Windows and Linux. Paths supplied through
overrides or the ``CXR_DATA_ROOT`` environment variable are resolved against the
current working directory instead.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

import yaml

DATA_ROOT_ENV = "CXR_DATA_ROOT"
PATH_KEYS = (("data", "root"), ("experiment", "output_dir"))


def load_config(path: str | os.PathLike, overrides: Iterable[str] = ()) -> dict:
    """Load a YAML config, apply ``key.subkey=value`` overrides and resolve paths."""
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    _resolve_paths(cfg, base=path.parent)

    env_root = os.environ.get(DATA_ROOT_ENV)
    if env_root:
        cfg["data"]["root"] = env_root
    for item in overrides:
        apply_override(cfg, item)
    _resolve_paths(cfg, base=Path.cwd())
    return cfg


def apply_override(cfg: dict, item: str) -> None:
    """Apply a single ``a.b.c=value`` override in place. Unknown keys raise ``KeyError``."""
    if "=" not in item:
        raise ValueError(f"override {item!r} must look like key.subkey=value")
    dotted, raw_value = item.split("=", 1)
    keys = dotted.strip().split(".")
    node = cfg
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            raise KeyError(f"unknown config section {key!r} in override {item!r}")
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"unknown config key {dotted!r}; check the spelling against configs/default.yaml")
    is_path = tuple(keys) in PATH_KEYS or tuple(keys) == ("experiment", "name")
    node[keys[-1]] = raw_value.strip() if is_path else parse_value(raw_value.strip())


def parse_value(text: str) -> Any:
    """Parse an override value: int, float (including ``1e-4``), bool, null, list or string."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    # PyYAML handles true/false/null and [lists]; anything else stays a string.
    return yaml.safe_load(text)


def save_config(cfg: dict, path: str | os.PathLike) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def _resolve_paths(cfg: dict, base: Path) -> None:
    for section, key in PATH_KEYS:
        value = cfg.get(section, {}).get(key)
        if value is None:
            continue
        p = Path(os.path.expanduser(str(value)))
        if not p.is_absolute():
            p = base / p
        cfg[section][key] = str(p.resolve())
