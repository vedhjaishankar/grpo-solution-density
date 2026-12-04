"""GPU: evaluate one checkpoint, its center and perturbations, on a frozen split (one fixed call each).

  python scripts/eval_density.py --server local --checkpoint step0 --eval-set eval --scheme iso --seeds 0-199
  python scripts/eval_density.py --server local --checkpoint step_400 --eval-set monitor --center-only

Resumable: rerun the same command (finished parts are skipped). Writes a runs-table row at the end.
"""

from __future__ import annotations

import argparse
import json

import _common  # noqa: F401

from daa import config as C
from daa import evaluate as E
from daa import jobs as J
from daa import splits


def main() -> None:
    ap = C.add_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--server", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model-path", default=None, help="default: from the checkpoint label")
    ap.add_argument("--eval-set", choices=("eval", "monitor"), default="eval")
    ap.add_argument("--scheme", choices=("iso", "norm_aware"), default="iso")
    ap.add_argument("--seeds", default=None, help="default 0..perturb.n_seeds-1")
    ap.add_argument("--center-only", action="store_true")
    ap.add_argument("--rms-table", default=None, help="norm_aware: JSON from scripts/rms_table.py")
    ap.add_argument("--max-parts", type=int, default=None)
    a = ap.parse_args()
    cfg = C.from_args(a)
    from daa.backends import VLLMBackend

    path = a.model_path or J.model_path(cfg, a.server, a.checkpoint)
    items = splits.eval_items(cfg, a.eval_set)
    if a.eval_set == "monitor":
        items = [{**it, "split_half": "M"} for it in items]
    backend = VLLMBackend(cfg, path, perturb=not a.center_only)
    if a.checkpoint == "step0" and backend.weights_sha256 != J.theta0_weights_sha256(cfg):
        raise SystemExit(f"--checkpoint step0 but {path} is not the pinned theta_0 (model.files_sha256); refusing.")
    if a.scheme == "norm_aware" and not a.center_only:
        backend.set_rms(json.load(open(a.rms_table))["rms"])
    seeds = [] if a.center_only else J.parse_seeds(a.seeds or f"0-{cfg['perturb']['n_seeds'] - 1}")
    if a.center_only:
        prepared = E.prepare(cfg, backend, items)
        r = E.evaluate_call(cfg, backend, items, prepared, a.checkpoint, a.eval_set, -1, None, 0.0)
        res = {"n_parts": 1, "wall_s": r.get("generate_s", 0.0), **r}
    else:
        res = J.density_job(cfg, backend, items, a.checkpoint, a.eval_set, seeds, a.scheme,
                            float(cfg["perturb"]["sigma"]), max_parts=a.max_parts)
    run = E.write_run(cfg, f"eval_density:{a.eval_set}:{a.scheme}", a.checkpoint, backend, res["wall_s"],
                      res["n_parts"], {"model_path": path, "setup": backend.setup, "load_s": backend.load_s,
                                       "call_hash": E.call_hash(items), "timings": res.get("timings")})
    print(json.dumps({k: v for k, v in res.items() if k != "timings"}, default=str), "->", run)


if __name__ == "__main__":
    main()
