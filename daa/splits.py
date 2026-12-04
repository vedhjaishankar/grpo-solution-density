"""Eval, monitor, pool and train-probe sets (spec sections 1-2). IDs are frozen to disk once.

* Items come from TinyZero's set in file order, from ``splits.start_position`` on. A row is skipped when its
  canonical key (sorted numbers, target) is in the exclusion set or already taken, so every set is free of
  duplicates of itself, of the others and of thicket-coverage's items.
* eval = the first ``eval.n`` such rows; monitor = the next ``monitor.n``; pool = the next ``pool.n``.
* Eval halves A/B: stratified by number count (3 vs 4), seeded (``eval.half_seed``): within each stratum the
  ids are shuffled, the strata are concatenated, and A/B alternate, so A and B have exactly n/2 each and every
  stratum splits within one item.
* train_probe = ``train_probe.n`` items of the pool, a seeded sample, kept in pool order.

``write`` refuses to overwrite a frozen file whose content would change (``io.write_frozen_json``).
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from daa.config import config_hash, resolve
from daa.data import load_tinyzero, n_numbers
from daa.io import write_frozen_json

NAMES = ("eval", "monitor", "pool", "train_probe")


def splits_dir(cfg: dict) -> Path:
    return resolve(cfg, cfg["paths"]["splits"])


def exclusion_keys(cfg: dict) -> set[str]:
    path = splits_dir(cfg) / "exclusion.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/build_exclusion.py first.")
    return set(json.load(open(path))["keys"])


def assign_halves(ids: list[str], strata: dict[str, int], halves: list[str], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    by: dict[int, list[str]] = defaultdict(list)
    for q in ids:
        by[strata[q]].append(q)
    order: list[str] = []
    for s in sorted(by):
        group = list(by[s])
        rng.shuffle(group)
        order += group
    return {q: halves[i % len(halves)] for i, q in enumerate(order)}


def build(cfg: dict, items: list[dict] | None = None, excluded: set[str] | None = None) -> dict:
    s = cfg["splits"]
    items = load_tinyzero(cfg) if items is None else items
    excluded = exclusion_keys(cfg) if excluded is None else excluded
    need = [("eval", s["eval"]["n"]), ("monitor", s["monitor"]["n"]), ("pool", s["pool"]["n"])]
    out: dict[str, list[dict]] = {k: [] for k, _ in need}
    taken: set[str] = set()
    k = 0
    n_skipped_excluded = n_skipped_duplicate = 0
    for it in items:
        if it["position"] < s["start_position"]:
            continue
        if it["key"] in excluded:
            n_skipped_excluded += 1
            continue
        if it["key"] in taken:
            n_skipped_duplicate += 1
            continue
        while k < len(need) and len(out[need[k][0]]) >= need[k][1]:
            k += 1
        if k == len(need):
            break
        out[need[k][0]].append(it)
        taken.add(it["key"])
    for name, n in need:
        if len(out[name]) != n:
            raise ValueError(f"Only {len(out[name])} items for {name}; need {n}.")
    strata = {it["question_id"]: n_numbers(it) for it in out["eval"]}
    halves = assign_halves([it["question_id"] for it in out["eval"]], strata, s["eval"]["halves"],
                           s["eval"]["half_seed"])
    rng = random.Random(s["train_probe"]["seed"])
    pool_ids = [it["question_id"] for it in out["pool"]]
    probe = set(rng.sample(pool_ids, s["train_probe"]["n"]))
    res = {name: {"ids": [it["question_id"] for it in out[name]], "keys": [it["key"] for it in out[name]]}
           for name, _ in need}
    res["eval"]["halves"] = halves
    res["train_probe"] = {"ids": [q for q in pool_ids if q in probe]}
    res["_meta"] = {"start_position": s["start_position"], "last_position_used": out["pool"][-1]["position"],
                    "n_skipped_excluded": n_skipped_excluded, "n_skipped_duplicate": n_skipped_duplicate,
                    "n_excluded_keys": len(excluded),
                    "eval_strata": {h: {str(nn): sum(1 for q, hh in halves.items() if hh == h and strata[q] == nn)
                                        for nn in sorted(set(strata.values()))} for h in s["eval"]["halves"]},
                    "splits_config": s}
    check_disjoint(res, excluded)
    return res


def check_disjoint(res: dict, excluded: set[str]) -> None:
    """eval, monitor, pool and the exclusion set are pairwise disjoint by key; train_probe is inside pool."""
    sets = {name: set(res[name]["keys"]) for name in ("eval", "monitor", "pool")}
    sets["exclusion"] = set(excluded)
    for name in ("eval", "monitor", "pool"):
        if len(sets[name]) != len(res[name]["keys"]):
            raise AssertionError(f"{name} has duplicate keys")
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = sets[a] & sets[b]
            if both:
                raise AssertionError(f"{a} and {b} share {len(both)} keys, e.g. {sorted(both)[:3]}")
    if not set(res["train_probe"]["ids"]) <= set(res["pool"]["ids"]):
        raise AssertionError("train_probe is not inside pool")


def write(cfg: dict, res: dict) -> dict[str, str]:
    d = splits_dir(cfg)
    status = {name: write_frozen_json(d / f"{name}.json", res[name]) for name in NAMES}
    status["meta"] = write_frozen_json(d / "splits_meta.json", res["_meta"])
    return status


def load(cfg: dict) -> dict:
    """The frozen splits, re-checked for disjointness against the frozen exclusion set."""
    d = splits_dir(cfg)
    res = {name: json.load(open(d / f"{name}.json")) for name in NAMES}
    check_disjoint(res, exclusion_keys(cfg))
    return res


def eval_items(cfg: dict, which: str = "eval") -> list[dict]:
    """Items of a frozen split, in its frozen order (the fixed call order). Eval items carry their half."""
    from daa.data import load_tinyzero

    res = load(cfg)
    by = {it["question_id"]: it for it in load_tinyzero(cfg)}
    out = []
    for q in res[which]["ids"]:
        it = dict(by[q])
        if which == "eval":
            it["split_half"] = res["eval"]["halves"][q]
        out.append(it)
    return out


__all__ = ["build", "write", "load", "eval_items", "check_disjoint", "assign_halves", "config_hash"]
