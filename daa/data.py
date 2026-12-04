"""Countdown data: TinyZero's set (eval, monitor, pool) and thicket-coverage's file (exclusion, stored checks).

Both files are vendored and checked (sha256, row count) on every load; nothing is downloaded at run time.
Items are matched across files by ``canonical_key`` = (sorted numbers, target), never by dataset id:
Countdown sets contain duplicate problems (TinyZero's has 490,364 rows but 449,570 distinct keys).
"""

from __future__ import annotations

import json
from functools import lru_cache

from daa.config import resolve
from daa.io import sha256_file


def canonical_target(target) -> str:
    v = float(target)
    return str(int(v)) if v.is_integer() else repr(v)


def canonical_key(numbers, target) -> str:
    return ",".join(str(n) for n in sorted(int(x) for x in numbers)) + "|" + canonical_target(target)


def _checked(cfg: dict, which: str):
    d = cfg["data"][which]
    path = resolve(cfg, d["path"])
    digest = sha256_file(path)
    if digest != d["sha256"]:
        raise ValueError(f"{path}: sha256 {digest} != pinned {d['sha256']}; refusing to use it.")
    return path, d


@lru_cache(maxsize=4)
def _tinyzero(path: str) -> tuple:
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["target", "nums"])
    return tuple(zip(t.column("nums").to_pylist(), t.column("target").to_pylist()))


def load_tinyzero(cfg: dict) -> list[dict]:
    """Every TinyZero row in file order: {question_id 'tz:<pos>', position, numbers, target, key}."""
    path, d = _checked(cfg, "tinyzero")
    rows = _tinyzero(str(path))
    if len(rows) != d["rows"]:
        raise ValueError(f"{path}: {len(rows)} rows, expected {d['rows']}.")
    return [{"question_id": f"tz:{i}", "position": i, "numbers": list(nums), "target": int(tgt),
             "key": canonical_key(nums, tgt), "source": "tinyzero"} for i, (nums, tgt) in enumerate(rows)]


def load_thicket_countdown(cfg: dict) -> list[dict]:
    """thicket-coverage's Countdown file: {question_id 'cd:<id>', position, numbers, target, key}; id == position."""
    path, d = _checked(cfg, "thicket_countdown")
    rows = json.load(open(path))
    if len(rows) != d["rows"]:
        raise ValueError(f"{path}: {len(rows)} rows, expected {d['rows']}.")
    out = []
    for i, r in enumerate(rows):
        if int(r["id"]) != i:
            raise ValueError(f"{path}: row {i} has id {r['id']}; expected id == position.")
        out.append({"question_id": f"cd:{i}", "position": i, "numbers": list(r["numbers"]), "target": r["target"],
                    "key": canonical_key(r["numbers"], r["target"]), "source": "thicket"})
    return out


def items_by_id(cfg: dict) -> dict[str, dict]:
    """Both files' items by question_id."""
    return {it["question_id"]: it for it in load_tinyzero(cfg) + load_thicket_countdown(cfg)}


def n_numbers(item: dict) -> int:
    return len(item["numbers"])
