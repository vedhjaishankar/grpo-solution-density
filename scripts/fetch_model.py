"""Fetch and verify theta_0 before any GPU job (CPU; run_pipeline.sh stage fetch).

Downloads Qwen2.5-3B-Instruct at the pinned ``model.revision`` into $HF_HOME if any file is missing, checks every
file against ``model.files_sha256`` (jobs.base_model_path raises on a mismatch), and writes
results/checks/model_pin.json with the snapshot path and the weights fingerprint that every runs-table row of a
step0 job must carry.
"""

from __future__ import annotations

import argparse
import json
import os

import _common  # noqa: F401

from daa import config as C
from daa import evaluate as E
from daa import io
from daa import jobs as J


def main() -> None:
    a = C.add_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = C.from_args(a)
    path = J.base_model_path(cfg)
    fp = io.weights_fingerprint(path)
    want = J.theta0_weights_sha256(cfg)
    res = {"server": E.server_name(cfg), "hf_home": os.environ.get("HF_HOME"), "model": cfg["model"]["name"],
           "revision": cfg["model"]["revision"], "path": path, "weights_sha256": fp, "expected": want,
           "pass": fp == want}
    J.write_json(C.resolve(cfg, cfg["paths"]["results"]) / "checks" / "model_pin.json", res)
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
