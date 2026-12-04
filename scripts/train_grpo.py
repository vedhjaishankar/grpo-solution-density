"""GPU: GRPO from theta_0 on the fixed pool (sanity: --sanity, 30 steps; full: run_pipeline.sh stage grpo)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _common  # noqa: F401

from daa import config as C
from daa import jobs as J
from daa import splits
from daa.train_grpo import train


def main() -> None:
    ap = C.add_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", default=None, help="default <ckpt_dir>/grpo (sanity: <ckpt_dir>/grpo_sanity)")
    ap.add_argument("--sanity", action="store_true", help="grpo.sanity_steps steps into <ckpt_dir>/grpo_sanity")
    a = ap.parse_args()
    cfg = C.from_args(a)
    sp = J.server_paths(cfg, a.server)
    if a.sanity:
        cfg["grpo"]["max_steps"] = int(cfg["grpo"]["sanity_steps"])
    out = Path(a.out or Path(sp["ckpt_dir"]) / ("grpo_sanity" if a.sanity else "grpo"))
    s = splits.load(cfg)
    items = splits.eval_items(cfg, "pool")
    train(cfg, J.base_model_path(cfg), out, items, set(s["train_probe"]["ids"]), use_vllm=True)
    print(json.dumps({"out": str(out)}))


if __name__ == "__main__":
    main()
