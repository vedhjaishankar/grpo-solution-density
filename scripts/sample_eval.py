"""GPU: sampled evaluation of a checkpoint's center (one call, a seed per item and sample).

  stage theta0: --checkpoint step0 --eval-set eval --n-samples 8 --temperature 1.0 --tag collapse_G8   (collapse labels)
  stage sft:    --checkpoint step_400 --eval-set pool --n-samples 4 --temperature 1.0 --tag sft_data   (SFT data)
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
    ap.add_argument("--eval-set", choices=("eval", "pool"), required=True)
    ap.add_argument("--n-samples", type=int, required=True)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    cfg = C.from_args(a)
    from daa.backends import VLLMBackend

    items = splits.eval_items(cfg, a.eval_set)
    if a.eval_set == "pool":
        items = [{**it, "split_half": "P"} for it in items]
    backend = VLLMBackend(cfg, J.model_path(cfg, a.server, a.checkpoint), perturb=False)
    prepared = E.prepare(cfg, backend, items)
    r = E.sample_call(cfg, backend, items, prepared, a.checkpoint, a.eval_set, a.n_samples, a.temperature, a.top_p, a.tag)
    E.write_run(cfg, f"sample_eval:{a.tag}", a.checkpoint, backend, r.get("generate_s", 0.0), 1, r)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
