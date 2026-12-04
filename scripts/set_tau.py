"""CPU: freeze tau (absolute-density threshold) = step-0 center accuracy + density.tau_pp, per scorer.

Written once to density.tau_file after the step-0 density run; refuses to change an existing file.
"""

from __future__ import annotations

import argparse
import sys

import yaml

import _common  # noqa: F401

from daa import config as C
from daa.density import SCORERS, tau_from_center
from daa.evaluate import table_dir
from daa.io import read_parts


def main() -> None:
    a = C.add_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = C.from_args(a)
    df = read_parts(table_dir(cfg, "table", "eval"))
    tau = {s: tau_from_center(df, "step0", s, cfg["density"]["tau_pp"]) for s in SCORERS}
    path = C.resolve(cfg, cfg["density"]["tau_file"])
    if path.exists():
        old = yaml.safe_load(path.read_text())
        if {k: old[k] for k in SCORERS} != tau:
            sys.exit(f"{path} exists with {old}; tau is never changed.")
        print("unchanged", old)
        return
    path.write_text("# frozen by scripts/set_tau.py after step 0: step-0 center accuracy + tau_pp; never change\n"
                    + yaml.safe_dump({**tau, "tau_pp": cfg["density"]["tau_pp"]}, sort_keys=True))
    print(tau, "->", path)


if __name__ == "__main__":
    main()
