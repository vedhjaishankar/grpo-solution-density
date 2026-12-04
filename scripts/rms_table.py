"""CPU: per-tensor RMS of theta_0 (HF names), the reference for the norm_aware scheme (rms_reference: step0)."""

from __future__ import annotations

import argparse
import json

import _common  # noqa: F401

from daa import config as C
from daa import geometry as G
from daa import jobs as J
from daa import perturb as P


def main() -> None:
    ap = C.add_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = C.from_args(a)
    path = J.base_model_path(cfg)
    sd = G.SafeDir(path)
    names = G.common_names(sd, sd, cfg["perturb"]["include"], cfg["perturb"]["exclude"])
    rms = {n: P.rms_table({n: sd.get(n)})[n] for n in names}
    J.write_json(a.out, {"model": path, "rms": rms, "norm_aware_factor": P.norm_aware_factor(rms),
                         "d": sum(v["n"] for v in rms.values())})
    print(a.out, len(rms), "tensors")


if __name__ == "__main__":
    main()
