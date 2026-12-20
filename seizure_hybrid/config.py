"""Configuration loading: configs/default.yaml merged with a dataset or experiment config."""
from __future__ import annotations

import copy
import json
import platform
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(path_like: str | Path, relative_to: Path) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (relative_to / p)


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Load a dataset or experiment config on top of the defaults.

    Relative paths inside configs are resolved against the repository root, so the
    scripts can be run from any working directory.
    """
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    with open(DEFAULT_CONFIG, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    with open(path, encoding="utf-8") as fh:
        cfg = _merge(cfg, yaml.safe_load(fh))
    cfg = _merge(cfg, overrides or {})
    for key in ("root", "cache_dir"):
        if key in cfg:
            cfg[key] = str(_resolve(cfg[key], REPO_ROOT))
    for key in ("source_config", "target_config"):
        if key in cfg:
            cfg[key] = load_config(_resolve(cfg[key], REPO_ROOT), overrides)
    cfg["_config_path"] = str(path)
    return cfg


def environment_record() -> dict:
    """Versions of everything that can change the numbers."""
    rec = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "scipy", "pandas", "sklearn", "mne", "tensorflow", "keras"):
        try:
            m = __import__(mod)
            rec[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001 - optional modules
            rec[mod] = "not installed"
    return rec


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
