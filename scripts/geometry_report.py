"""GPU (noise regeneration) or CPU: geometry of Delta_theta = theta_t - theta_0 for one checkpoint.

Delta norm vs sigma sqrt(d), per-module norms, sparsity; cosine with each confirmed-improver direction at
theta_0 (from the step-0 results table: CONFIRMED, pp3, the given scorer) against as many non-improver seeds.
Writes results/geometry/<checkpoint>.json.
"""

from __future__ import annotations

import argparse

import _common  # noqa: F401

from daa import config as C
from daa import density as D
from daa import geometry as G
from daa import jobs as J
from daa.evaluate import table_dir
from daa.io import read_parts
from daa.perturb import sigma_scheme_label


def main() -> None:
    ap = C.add_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--server", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--scorer", choices=D.SCORERS, default="tolerant")
    ap.add_argument("--device", default=None, help="default perturb.noise_device")
    a = ap.parse_args()
    cfg = C.from_args(a)
    p = cfg["perturb"]
    t0, tt = G.SafeDir(J.base_model_path(cfg)), G.SafeDir(J.model_path(cfg, a.server, a.checkpoint))
    names = G.common_names(t0, tt, p["include"], p["exclude"])
    stats = G.delta_stats(t0, tt, names, float(p["sigma"]), float(cfg["geometry"]["sparsity_rel_threshold"]))
    df = read_parts(table_dir(cfg, "table", "eval"))
    scheme = sigma_scheme_label("iso", float(p["sigma"]))
    ind = D.confirmed_indicator(df, "step0", scheme, a.scorer, "pp", 3)
    improvers = [s for s, v in ind.items() if v]
    null = G.cosine_summary({s: 0.0 for s in ind}, improvers, sorted(ind), stats["d"], cfg["density"]["bootstrap_seed"],
                            10, 0.95)["null_seeds"]
    cos = G.cosines(t0, tt, names, improvers + null, p["seed_namespace"], "iso", float(p["sigma"]),
                    a.device or p["noise_device"])
    summ = G.cosine_summary(cos, improvers, sorted(ind), stats["d"], cfg["density"]["bootstrap_seed"],
                            cfg["density"]["n_bootstrap"], cfg["density"]["confidence"])
    out = {"checkpoint": a.checkpoint, "delta": stats, "cosine": summ, "cos_by_seed": cos, "scorer": a.scorer}
    J.write_json(C.resolve(cfg, cfg["paths"]["results"]) / "geometry" / f"{a.checkpoint}.json", out)
    print({k: v for k, v in stats.items() if k != "per_module"}, summ)


if __name__ == "__main__":
    main()
