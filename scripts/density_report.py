"""CPU: every density number from the results table (results/reports/density.json): per checkpoint and scheme,
both scorers; paired Delta vs step0 for every other checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

import _common  # noqa: F401

from daa import config as C
from daa import density as D
from daa import schema
# (no daa.evaluate import: it pulls in torch, and this report runs on any CPU machine)
from daa.io import read_parts


def write_json(path: Path, obj) -> None:
    """Same as daa.jobs.write_json (not imported: daa.jobs pulls in torch through daa.evaluate)."""
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")


def main() -> None:
    a = C.add_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = C.from_args(a)
    df = read_parts(C.resolve(cfg, cfg["paths"]["results"]) / "table" / "eval")   # = evaluate.table_dir
    schema.validate_results(df, "eval")
    tau_path = C.resolve(cfg, cfg["density"]["tau_file"])
    tau = yaml.safe_load(tau_path.read_text()) if Path(tau_path).exists() else {}
    out = {"densities": [], "paired": []}
    pert = df[df["perturb_seed"] >= 0]
    for (ck, sch) in sorted(set(zip(pert["checkpoint"], pert["sigma_scheme"]))):
        for sc in D.SCORERS:
            out["densities"].append(D.densities(df, ck, sch, sc, cfg, tau.get(sc)))
            if ck != "step0" and ((pert["checkpoint"] == "step0") & (pert["sigma_scheme"] == sch)).any():
                out["paired"].append(D.paired(df, ck, "step0", sch, sc, cfg))
    path = C.resolve(cfg, cfg["paths"]["results"]) / "reports" / "density.json"
    write_json(path, out)
    print(path, len(out["densities"]), "density rows,", len(out["paired"]), "paired")


if __name__ == "__main__":
    main()
