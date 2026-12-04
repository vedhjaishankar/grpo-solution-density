"""CPU: write theta_0 + alpha * Delta_theta (geometry.interpolation_alphas) as model dirs interp_<alpha> for stage interp."""

from __future__ import annotations

import argparse
from pathlib import Path

import _common  # noqa: F401

from daa import config as C
from daa import geometry as G
from daa import jobs as J


def main() -> None:
    ap = C.add_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--server", required=True)
    ap.add_argument("--checkpoint", default=None, help="default: configs/checkpoints.yaml final")
    a = ap.parse_args()
    cfg = C.from_args(a)
    import yaml

    ck = a.checkpoint or yaml.safe_load(open(J.checkpoints_file(cfg)))["final"]
    base = J.base_model_path(cfg)
    t0, tt = G.SafeDir(base), G.SafeDir(J.model_path(cfg, a.server, ck))
    names = G.common_names(t0, tt, cfg["perturb"]["include"], cfg["perturb"]["exclude"])
    root = Path(J.server_paths(cfg, a.server)["model_dir"])
    for alpha in cfg["geometry"]["interpolation_alphas"]:
        out = root / f"interp_{alpha:g}"
        if (out / "daa_interpolation.json").exists():
            print("exists", out)
            continue
        print(G.write_interpolation(base, tt, names, float(alpha), out), flush=True)


if __name__ == "__main__":
    main()
