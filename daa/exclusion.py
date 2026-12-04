"""The exclusion set: every Countdown item any thicket-coverage run evaluated, selected on or reserved.

Sources (all read-only, under ``paths.thicket_coverage``):

1. Declared item sets in experiment configs (``exclusion.declared``): file positions [start, stop) or a first-n
   count, positions in thicket-coverage's Countdown file (id == position, checked on load).
2. The grid manifest's Countdown lists (S, T, test, reserved, calibration, randopt_test; ``cd:<id>``).
3. Every row file under ``exclusion.scan_dirs``: a row counts when its ``task`` is countdown, its ``uid`` is
   ``cd:<id>``, or it sits in a Countdown-named file (the geometry study's rows carry no ``task`` field) and has
   a ``task_id``.
4. If ``exclusion.whole_thicket_file``: every item of that file, used or not (conservative).

Items are turned into canonical keys (sorted numbers, target) so the set also removes TinyZero duplicates of
them. The output records each source's ids and the thicket-coverage commit.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import yaml

from daa.config import git_commit, thicket
from daa.data import load_thicket_countdown

ROW_SUFFIXES = (".jsonl", ".jsonl.gz", ".ndjson")
TASK_ID = re.compile(r'(?<!\\)"task_id": (\d+)')
CD_UID = re.compile(r'(?<!\\)"uid": "cd:(\d+)"')
TASK = re.compile(r'(?<!\\)"task": "([a-z0-9_]+)"')


def _get(d: dict, dotted: str):
    for k in dotted.split("."):
        d = d[k]
    return d


def _positions(value) -> set[int]:
    """[start, stop), a dict of those, or an int n (= positions 0..n-1)."""
    if isinstance(value, int):
        return set(range(value))
    if isinstance(value, dict):
        out: set[int] = set()
        for v in value.values():
            out |= _positions(v)
        return out
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(x, int) for x in value):
        return set(range(value[0], value[1]))
    raise ValueError(f"Unrecognised item-set value {value!r}")


def declared_ids(cfg: dict) -> dict[str, set[int]]:
    out = {}
    for entry in cfg["exclusion"]["declared"]:
        doc = yaml.safe_load(open(thicket(cfg, entry["config"])))
        for key in entry["keys"]:
            out[f"{entry['config']}:{key}"] = _positions(_get(doc, key))
    return out


def grid_ids(cfg: dict) -> dict[str, set[int]]:
    import json

    m = json.load(open(thicket(cfg, cfg["exclusion"]["grid_manifest"])))
    cd = m["core"]["tasks"]["countdown"]
    return {f"grid_manifest:{k}": {int(u.split(":")[1]) for u in v} for k, v in cd.items() if isinstance(v, list)}


def _open(path: Path):
    return gzip.open(path, "rt", errors="replace") if path.suffix == ".gz" else open(path, errors="replace")


def scan_file(path: Path) -> set[int]:
    named = "countdown" in path.name
    found: set[int] = set()
    with _open(path) as fh:
        for line in fh:
            m = CD_UID.search(line)
            if m:
                found.add(int(m.group(1)))
                continue
            t = TASK.search(line)
            if (t and t.group(1) == "countdown") or (named and t is None):
                m = TASK_ID.search(line)
                if m:
                    found.add(int(m.group(1)))
    return found


def scanned_ids(cfg: dict, progress=None) -> dict[str, set[int]]:
    out = {}
    for d in cfg["exclusion"]["scan_dirs"]:
        root = thicket(cfg, d)
        for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name.endswith(ROW_SUFFIXES)):
            ids = scan_file(path)
            if progress:
                progress(path, len(ids))
            if ids:
                out[str(path.relative_to(thicket(cfg)))] = ids
    return out


def build(cfg: dict, progress=None) -> dict:
    items = load_thicket_countdown(cfg)
    n = len(items)
    sources = {**declared_ids(cfg), **grid_ids(cfg), **scanned_ids(cfg, progress)}
    if cfg["exclusion"]["whole_thicket_file"]:
        sources["whole_thicket_file"] = set(range(n))
    bad = {k: sorted(i for i in v if not 0 <= i < n)[:5] for k, v in sources.items() if any(not 0 <= i < n for i in v)}
    if bad:
        raise ValueError(f"Ids outside thicket-coverage's Countdown file: {bad}")
    used = set().union(*(v for k, v in sources.items() if k != "whole_thicket_file"))
    every = set().union(*sources.values())
    keys = sorted({items[i]["key"] for i in every})
    return {"thicket_coverage_commit": git_commit(thicket(cfg))["commit"],
            "thicket_countdown_sha256": cfg["data"]["thicket_countdown"]["sha256"],
            "n_ids_used_by_runs": len(used), "n_ids": len(every), "n_keys": len(keys),
            "sources": {k: {"n": len(v), "ids": sorted(v)} for k, v in sorted(sources.items())},
            "keys": keys}
