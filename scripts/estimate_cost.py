"""CPU: per-job GPU-hour estimates from results/checks/timing.json (scripts/time_one_perturbation.py). No numbers before that file exists."""

from __future__ import annotations

import argparse
import json

import _common  # noqa: F401

from daa import config as C


def estimate(cfg: dict, t: dict) -> dict:
    per = t["perturb_s"] + t["generate_s"]
    n = int(cfg["perturb"]["n_seeds"])
    every = int(cfg["perturb"]["check_every"])
    density = (t["load_s"] + t["center_generate_s"] + n * per + (n // every) * t["restore_hash_s"]) / 3600
    g = cfg["grpo"]
    return {"assumption": "every checkpoint's completions are as long as step 0's (perturbed); GRPO not estimated "
                          "from this (06_grpo_sanity times 30 steps)",
            "per_perturbation_s": per,
            "04_t0_density_gpu_h": density, "08_density_ckpt_gpu_h_each": density,
            "10_density_sft_gpu_h": density, "11_norm_aware_gpu_h_each": density,
            "05_t0_collapse_labels_gpu_h": (t["load_s"] + cfg["collapse"]["heldout"]["G"] * t["center_generate_s"]) / 3600,
            "12_interpolation_gpu_h": len(cfg["geometry"]["interpolation_alphas"]) * (t["load_s"] + t["center_generate_s"]) / 3600,
            "07_grpo_full_gpu_h": "scale from 06_grpo_sanity: (wall of 30 steps) x 400/30"}


def main() -> None:
    a = C.add_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = C.from_args(a)
    t = json.load(open(C.resolve(cfg, cfg["paths"]["results"]) / "checks" / "timing.json"))
    est = estimate(cfg, t)
    out = C.resolve(cfg, cfg["paths"]["results"]) / "checks" / "cost.json"
    out.write_text(json.dumps(est, indent=1) + "\n")
    print(json.dumps(est, indent=1), "->", out)


if __name__ == "__main__":
    main()
