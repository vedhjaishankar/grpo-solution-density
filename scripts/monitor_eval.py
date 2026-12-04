"""GPU: monitor-slice greedy accuracy (center, batch-invariant) of step 0 and every saved GRPO / SFT checkpoint.

The training curve's "every 25 steps" monitor accuracy, measured from the saved checkpoints. Resumable.
  --family grpo  -> step0 + step_025 ... step_400      --family sft -> sft_epoch_1 ... (and the GRPO final)
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import _common  # noqa: F401

from daa import config as C
from daa import evaluate as E
from daa import jobs as J
from daa.train_grpo import ckpt_label


def labels(cfg: dict, server: str, family: str) -> list[str]:
    sp = J.server_paths(cfg, server)
    if family == "grpo":
        steps = sorted(int(m.group(1)) for p in (Path(sp["ckpt_dir"]) / "grpo").glob("checkpoint-*")
                       if (m := re.fullmatch(r"checkpoint-(\d+)", p.name)))
        return ["step0"] + [ckpt_label(s) for s in steps]
    return sorted(p.name for p in (Path(sp["ckpt_dir"]) / "sft").glob("sft_epoch_*"))


def main() -> None:
    ap = C.add_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--server", required=True)
    ap.add_argument("--family", choices=("grpo", "sft"), default="grpo")
    a = ap.parse_args()
    cfg = C.from_args(a)
    # One process per checkpoint: an in-process vLLM engine does not reliably free GPU memory when deleted.
    passthrough = ["--config", a.config] + [x for o in a.overrides for x in ("--set", o)]
    for lab in labels(cfg, a.server, a.family):
        if E.part_path(cfg, "monitor", lab, "center", -1).exists():
            print(lab, "done", flush=True)
            continue
        cmd = [sys.executable, str(Path(__file__).with_name("eval_density.py")), "--server", a.server,
               "--checkpoint", lab, "--eval-set", "monitor", "--center-only", *passthrough]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
