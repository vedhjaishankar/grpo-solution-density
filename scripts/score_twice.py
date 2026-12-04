"""GPU (optional check): score the step-0 center twice with the same fixed call; report completion agreement.

Requirement: >= ``score_twice.min_identical`` identical completions; otherwise the disagreement rate is reported
as part of the noise floor (exit code 3). Writes results/checks/score_twice.json.
"""

from __future__ import annotations

import argparse
import json
import sys

import _common  # noqa: F401

from daa import config as C
from daa import evaluate as E
from daa import jobs as J
from daa import splits
from daa.scoring import score


def main() -> None:
    ap = C.add_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--server", required=True)
    a = ap.parse_args()
    cfg = C.from_args(a)
    from daa.backends import VLLMBackend

    items = splits.eval_items(cfg, "eval")
    backend = VLLMBackend(cfg, J.model_path(cfg, a.server, "step0"), perturb=False)
    E.assert_batch_invariant(cfg, backend)
    ids, budgets = E.prepare(cfg, backend, items)
    runs = [backend.generate(ids, budgets) for _ in range(2)]
    same = sum(x["text"] == y["text"] and x["finish_reason"] == y["finish_reason"] for x, y in zip(*runs))
    verdicts = [[score(o["text"], o["finish_reason"], it["numbers"], it["target"]) for o, it in zip(r, items)] for r in runs]
    flips = {k: sum(u[k] != v[k] for u, v in zip(*verdicts)) for k in ("correct_strict", "correct_tolerant")}
    res = {"n": len(items), "identical": same, "share_identical": same / len(items),
           "min_identical": cfg["score_twice"]["min_identical"], "verdict_flips": flips,
           "acc_tolerant": [sum(v["correct_tolerant"] for v in vs) / len(vs) for vs in verdicts],
           "call_hash": E.call_hash(items)}
    res["pass"] = res["share_identical"] >= res["min_identical"]
    if not res["pass"]:
        res["noise_floor_disagreement_rate"] = 1 - res["share_identical"]
    J.write_json(C.resolve(cfg, cfg["paths"]["results"]) / "checks" / "score_twice.json", res)
    E.write_run(cfg, "score_twice", "step0", backend, 0.0, 0, res)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 3)


if __name__ == "__main__":
    main()
