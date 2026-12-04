"""CPU: choose early / middle / final GRPO checkpoints from monitor-slice greedy accuracy (TOLERANT, center).

Reads the monitor table (results/table/monitor). Writes configs/checkpoints.yaml once (refuses to change it).
If gain <= 0: reports and exits 2 without writing.
"""

from __future__ import annotations

import argparse
import json
import sys

import yaml

import _common  # noqa: F401

from daa import config as C
from daa.analysis.checkpoints import choose
from daa.evaluate import table_dir
from daa.io import read_parts
from daa.train_grpo import ckpt_label, label_step


def main() -> None:
    a = C.add_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = C.from_args(a)
    df = read_parts(table_dir(cfg, "table", "monitor"))
    df = df[(df["perturb_seed"] == -1) & df["checkpoint"].str.match(r"^step(0|_\d+)$")]
    col = f"correct_{cfg['checkpoints']['scorer']}"
    acc = {label_step(k): float(v) for k, v in df.groupby("checkpoint")[col].mean().items()}
    g = cfg["grpo"]
    want = [0] + list(range(int(g["save_every"]), int(g["max_steps"]) + 1, int(g["save_every"])))
    res = choose(acc, cfg["checkpoints"]["early_fraction"], cfg["checkpoints"]["middle_fraction"], expected_steps=want)
    print(json.dumps({**res, "acc_by_step": acc}, indent=1))
    if not res["ok"]:
        sys.exit(2)
    out = {"scorer": cfg["checkpoints"]["scorer"], "early": ckpt_label(res["early"]["step"]),
           "middle": ckpt_label(res["middle"]["step"]), "final": ckpt_label(res["final"]["step"]),
           "acc_by_step": acc, "rule": res}
    path = C.resolve(cfg, "configs/checkpoints.yaml")
    text = yaml.safe_dump(out, sort_keys=False)
    if path.exists() and yaml.safe_load(path.read_text()).get("early") not in (None, out["early"]):
        sys.exit(f"{path} already holds a different choice; refusing to overwrite.")
    if not path.exists():
        path.write_text("# written by scripts/choose_checkpoints.py; do not edit\n" + text)
    print("->", path)


if __name__ == "__main__":
    main()
