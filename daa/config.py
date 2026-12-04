"""Config loading: configs/base.yaml plus ``--set a.b=value`` overrides (values YAML-parsed)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT = REPO_ROOT / "configs" / "base.yaml"


def set_key(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"--set {dotted}: no section {k!r}")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"--set {dotted}: unknown key {keys[-1]!r} (refusing to add new keys)")
    node[keys[-1]] = value


def load(path: str | Path = DEFAULT, overrides: list[str] | None = None) -> dict:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        set_key(cfg, k, yaml.safe_load(v))
    cfg["_path"] = str(path)
    return cfg


def resolve(cfg: dict, p: str | Path) -> Path:
    """A config path: absolute as given, else relative to the repo root."""
    p = Path(str(p).format(user_dir=cfg["paths"]["user_dir"]))
    return p if p.is_absolute() else REPO_ROOT / p


def thicket(cfg: dict, rel: str | Path = "") -> Path:
    """A path inside the read-only thicket-coverage checkout."""
    return resolve(cfg, cfg["paths"]["thicket_coverage"]) / rel


def config_hash(cfg: dict) -> str:
    """12-hex sha256 of the config's content (keys starting with '_' are dropped)."""
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:12]


def git_commit(repo: Path = REPO_ROOT) -> dict:
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def add_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--config", default=str(DEFAULT))
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    return ap


def from_args(a: argparse.Namespace) -> dict:
    return load(a.config, a.overrides)


def deepcopy(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
