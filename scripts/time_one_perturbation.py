"""GPU (optional check): time one perturbation end to end at step 0, and estimate every job's GPU-hours from it.

Times: engine load, snapshot hash, perturb, the fixed eval call (800 items), restore + hash. Then
scripts/estimate_cost.py turns results/checks/timing.json into per-job GPU-hours. Nothing is guessed before this.
"""

from __future__ import annotations

import argparse
import json
import time

import _common  # noqa: F401

from daa import config as C
from daa import evaluate as E
from daa import jobs as J
from daa import splits


def main() -> None:
    ap = C.add_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--server", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = C.from_args(a)
    from daa.backends import VLLMBackend

    items = splits.eval_items(cfg, "eval")
    t0 = time.time()
    backend = VLLMBackend(cfg, J.model_path(cfg, a.server, "step0"), perturb=True)
    t_load = time.time() - t0
    ids, budgets = E.prepare(cfg, backend, items)
    t1 = time.time(); h = backend.sha256("snapshot"); t_hash = time.time() - t1
    t1 = time.time(); backend.restore(); center = backend.generate(ids, budgets); t_center = time.time() - t1
    t1 = time.time(); backend.perturb(a.seed, float(cfg["perturb"]["sigma"]), "iso"); t_perturb = time.time() - t1
    t1 = time.time(); outs = backend.generate(ids, budgets); t_gen = time.time() - t1
    t1 = time.time(); backend.restore(); ok = backend.sha256("model") == h; t_restore = time.time() - t1
    res = {"server": a.server, "gpu": E.gpu_model(), "load_s": t_load, "hash_s": t_hash, "center_generate_s": t_center,
           "perturb_s": t_perturb, "generate_s": t_gen, "restore_hash_s": t_restore, "restore_ok": ok,
           "n_items": len(items), "completion_tokens_center": sum(o["n_tokens"] for o in center),
           "completion_tokens_perturbed": sum(o["n_tokens"] for o in outs), "setup": backend.setup}
    J.write_json(C.resolve(cfg, cfg["paths"]["results"]) / "checks" / "timing.json", res)
    E.write_run(cfg, "time_one_perturbation", "step0", backend, time.time() - t0, 0, res)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
