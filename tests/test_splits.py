"""Frozen splits: disjoint from each other and from the exclusion set; halves balanced; frozen files refuse change."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from daa import splits
from daa.data import canonical_key, load_thicket_countdown
from daa.io import write_frozen_json


def test_frozen_splits_disjoint_and_sized(cfg):
    res = splits.load(cfg)               # re-checks disjointness against the frozen exclusion set
    s = cfg["splits"]
    assert len(res["eval"]["ids"]) == s["eval"]["n"]
    assert len(res["monitor"]["ids"]) == s["monitor"]["n"]
    assert len(res["pool"]["ids"]) == s["pool"]["n"]
    assert len(res["train_probe"]["ids"]) == s["train_probe"]["n"]
    ids = [q for k in ("eval", "monitor", "pool") for q in res[k]["ids"]]
    assert len(ids) == len(set(ids))


def test_every_thicket_item_is_excluded(cfg):
    ex = splits.exclusion_keys(cfg)
    keys = {canonical_key(it["numbers"], it["target"]) for it in load_thicket_countdown(cfg)}
    assert keys <= ex
    res = splits.load(cfg)
    for k in ("eval", "monitor", "pool"):
        assert not set(res[k]["keys"]) & keys


def test_halves_stratified(cfg):
    from daa.data import n_numbers

    items = splits.eval_items(cfg, "eval")
    c = Counter((it["split_half"], n_numbers(it)) for it in items)
    for n in {n_numbers(it) for it in items}:
        assert abs(c[("A", n)] - c[("B", n)]) <= 1
    assert sum(v for (h, _), v in c.items() if h == "A") == len(items) // 2


def test_frozen_files_match_a_rebuild(cfg):
    res = splits.build(cfg)
    d = splits.splits_dir(cfg)
    for name in splits.NAMES:
        assert json.load(open(d / f"{name}.json")) == json.loads(json.dumps(res[name]))


def test_frozen_write_refuses_change(tmp_path):
    p = tmp_path / "x.json"
    assert write_frozen_json(p, {"ids": [1, 2]}) == "written"
    assert write_frozen_json(p, {"ids": [1, 2]}) == "unchanged"
    with pytest.raises(FileExistsError):
        write_frozen_json(p, {"ids": [2, 1]})


def _items(n, start=0, dup_every=None):
    out = []
    for i in range(n):
        j = i if not dup_every or i % dup_every else i - 1
        nums = [j % 97 + 1, j // 97 + 1, 3] if i % 2 else [j % 97 + 1, j // 97 + 1, 3, 4]
        out.append({"question_id": f"tz:{start + i}", "position": start + i, "numbers": nums, "target": 10 + j,
                    "key": canonical_key(nums, 10 + j)})
    return out


def test_build_skips_excluded_and_duplicates(cfg):
    c = json.loads(json.dumps(cfg))
    c["splits"].update({"start_position": 5, "eval": {"n": 10, "halves": ["A", "B"], "stratify_by": "n_numbers",
                                                      "half_seed": 0},
                        "monitor": {"n": 4}, "pool": {"n": 20}, "train_probe": {"n": 6, "seed": 0}})
    items = _items(80)
    items[10]["key"] = items[9]["key"]                       # a duplicate
    excluded = {items[12]["key"], items[0]["key"]}
    res = splits.build(c, items, excluded)
    used = res["eval"]["ids"] + res["monitor"]["ids"] + res["pool"]["ids"]
    assert "tz:10" not in used and "tz:12" not in used and all(int(q[3:]) >= 5 for q in used)
    assert res["_meta"]["n_skipped_duplicate"] == 1 and res["_meta"]["n_skipped_excluded"] == 1
    bad = dict(res)
    bad["monitor"] = {"ids": res["monitor"]["ids"], "keys": res["monitor"]["keys"][:-1] + [res["eval"]["keys"][0]]}
    with pytest.raises(AssertionError):
        splits.check_disjoint(bad, excluded)
