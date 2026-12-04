"""CPU: train-probe labels (GRPO probe log), held-out labels (theta_0 samples), rescue / break rates per question
and checkpoint. Writes results/reports/collapse_*.parquet."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import _common  # noqa: F401

from daa import collapse as CL
from daa import config as C
from daa import jobs as J
from daa import splits
from daa.density import SCORERS
from daa.evaluate import table_dir
from daa.io import read_parts, write_parquet_atomic


def main() -> None:
    ap = C.add_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--server", required=True)
    ap.add_argument("--tag", default="collapse_G8")
    a = ap.parse_args()
    cfg = C.from_args(a)
    rep = C.resolve(cfg, cfg["paths"]["results"]) / "reports"
    log = Path(J.server_paths(cfg, a.server)["ckpt_dir"]) / "grpo" / "logs" / "probe_appearances.parquet"
    if log.exists():
        lab = CL.probe_labels(pd.read_parquet(log), splits.load(cfg)["train_probe"]["ids"], cfg["collapse"]["probe_bins"])
        write_parquet_atomic(lab, rep / "collapse_probe_labels.parquet")
    samples = read_parts(table_dir(cfg, "samples", "eval") / "step0", f"{a.tag}.parquet")
    if len(samples):
        h = pd.concat([CL.heldout_labels(samples, s, cfg["collapse"]["heldout"]["G"]) for s in SCORERS])
        write_parquet_atomic(h, rep / "collapse_heldout_labels.parquet")
    res = read_parts(table_dir(cfg, "table", "eval"))
    rb = [CL.rescue_break(res, ck, sch, s) for ck, sch in sorted(set(zip(res.loc[res.perturb_seed >= 0, "checkpoint"],
                                                                          res.loc[res.perturb_seed >= 0, "sigma_scheme"])))
          for s in SCORERS]
    if rb:
        write_parquet_atomic(pd.concat(rb), rep / "collapse_rescue_break.parquet")
    print("->", rep)


if __name__ == "__main__":
    main()
