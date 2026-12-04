"""SFT control. Subcommands:
  data   (CPU)  build the SFT set from the sampled pool part of theta_final (stage sft runs sample_eval first)
  train  (GPU)  full-parameter SFT from theta_0, a checkpoint per epoch (saved as <ckpt_dir>/sft/sft_epoch_<k>)
  pick   (CPU)  sft_matched = the epoch whose monitor accuracy (TOLERANT) is closest to theta_final's
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import yaml

import _common  # noqa: F401

from daa import config as C
from daa import jobs as J
from daa import train_sft as S
from daa.data import load_tinyzero
from daa.evaluate import table_dir
from daa.io import read_parts


def main() -> None:
    ap = C.add_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("cmd", choices=("data", "train", "pick"))
    ap.add_argument("--server", required=True)
    ap.add_argument("--tag", default="sft_data")
    a = ap.parse_args()
    cfg = C.from_args(a)
    chosen = yaml.safe_load(open(J.checkpoints_file(cfg)))
    final = chosen["final"]
    data_path = C.resolve(cfg, cfg["paths"]["results"]) / "sft" / "sft_data.parquet"
    if a.cmd == "data":
        import pandas as pd
        from transformers import AutoTokenizer

        part = table_dir(cfg, "samples", "pool") / final / f"{a.tag}.parquet"
        scored = pd.read_parquet(part)
        tok = AutoTokenizer.from_pretrained(J.base_model_path(cfg))
        items = {it["question_id"]: it for it in load_tinyzero(cfg)}
        df = S.build_data(cfg, part.with_suffix(".completions.jsonl.gz"), scored, items, tok)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(data_path, index=False)
        print(json.dumps({"n_samples": len(scored), "n_kept": len(df), "n_items_kept": df["question_id"].nunique()}))
    elif a.cmd == "train":
        import pandas as pd

        out = Path(J.server_paths(cfg, a.server)["ckpt_dir"]) / "sft"
        S.train(cfg, J.base_model_path(cfg), pd.read_parquet(data_path), out / "_trainer")
        ckpts = sorted((p for p in (out / "_trainer").glob("checkpoint-*")), key=lambda p: int(p.name.split("-")[1]))
        for k, p in enumerate(ckpts, 1):
            dst = out / f"sft_epoch_{k}"
            if not dst.exists():
                shutil.copytree(p, dst)
        print(json.dumps({"epochs": [f"sft_epoch_{k}" for k in range(1, len(ckpts) + 1)]}))
    else:
        df = read_parts(table_dir(cfg, "table", "monitor"))
        df = df[df["perturb_seed"] == -1]
        acc = df.groupby("checkpoint")["correct_tolerant"].mean().to_dict()
        sft = {k: acc[k] for k in sorted((k for k in acc if re.fullmatch(r"sft_epoch_\d+", k)),
                                         key=lambda k: int(k.split("_")[-1]))}
        pick = S.pick_matched(sft, acc[final])
        path = J.checkpoints_file(cfg)
        doc = yaml.safe_load(path.read_text())
        if doc.get("sft_matched") not in (None, pick):
            sys.exit(f"configs/checkpoints.yaml already has sft_matched = {doc['sft_matched']}; refusing to change it.")
        doc["sft_matched"] = pick
        doc["sft_monitor_acc"] = sft
        path.write_text("# written by scripts/choose_checkpoints.py and scripts/sft.py pick; do not edit\n"
                        + yaml.safe_dump(doc, sort_keys=False))
        print(json.dumps({"final": final, "acc_final": acc[final], "sft": sft, "sft_matched": pick}))


if __name__ == "__main__":
    main()
