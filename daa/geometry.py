"""Weight-space geometry of the GRPO update (no generation; spec section 6).

Delta_theta = theta_t - theta_0 over the perturbed parameter set (HF names, fp32 arithmetic), streamed one
tensor at a time from safetensors files:

* ||Delta_theta||_2 against sigma * sqrt(d) (d = exact number of perturbed elements, the expected norm of one
  isotropic perturbation), and per-module norms (``module_of``).
* sparsity: share of elements with |Delta| > threshold * |theta_0| (``geometry.sparsity_rel_threshold``; an
  element with theta_0 = 0 counts when Delta != 0).
* cosine between Delta_theta and each confirmed-improver noise direction at theta_0, regenerated from its seed
  (``daa.perturb``, identity layout over HF names, the run's scheme and noise device), streamed per tensor;
  against a null of the same number of non-improver seeds (seeded choice). A random direction's |cos| is about
  sqrt(2 / (pi d)), given for reference.
* the interpolation set theta_0 + alpha * Delta_theta for ``geometry.interpolation_alphas`` (written as HF model
  dirs for a center-only eval job).
"""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import torch

from daa import perturb as P

_MODULE = re.compile(r"(?:^|\.)((?:embed_tokens|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|"
                     r"input_layernorm|post_attention_layernorm|norm|lm_head)\.(?:weight|bias))$")


def module_of(name: str) -> str:
    m = _MODULE.search(name)
    if not m:
        return "other"
    mod = m.group(1)
    return "final_norm.weight" if name in ("model.norm.weight", "norm.weight") else mod


class SafeDir:
    """Tensors of an HF model dir (or a single .safetensors file), by name, loaded one at a time."""

    def __init__(self, path: str | Path):
        from safetensors import safe_open

        path = Path(path)
        files = [path] if path.suffix == ".safetensors" else sorted(path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors under {path}")
        self.where = {}
        self._open = {}
        for f in files:
            h = safe_open(str(f), framework="pt")
            self._open[f] = h
            for k in h.keys():
                self.where[k] = f
        self.path = path

    def names(self) -> list[str]:
        return sorted(self.where)

    def get(self, name: str) -> torch.Tensor:
        return self._open[self.where[name]].get_tensor(name)

    def shape(self, name: str) -> tuple:
        return tuple(self._open[self.where[name]].get_slice(name).get_shape())

    def dtype(self, name: str) -> str:
        return self._open[self.where[name]].get_slice(name).get_dtype()


def common_names(a: SafeDir, b: SafeDir, include=("*",), exclude=()) -> list[str]:
    """Float tensors selected by the perturbation globs; both models must hold exactly the same names."""
    na, nb = set(a.names()), set(b.names())
    if na != nb:
        raise ValueError(f"Tensor names differ: only in theta_0 {sorted(na - nb)[:3]}, only in theta_t {sorted(nb - na)[:3]}")
    floats = [n for n in sorted(na) if a.dtype(n) in ("F16", "BF16", "F32", "F64")]
    return P.select({n: torch.empty(0, dtype=torch.float32) for n in floats}, include, exclude)


@torch.no_grad()
def delta_stats(theta0: SafeDir, thetat: SafeDir, names: list[str], sigma: float, rel_threshold: float) -> dict:
    total = 0.0
    d = 0
    changed = 0
    mods: dict[str, dict] = {}
    for n in names:
        a, b = theta0.get(n).double(), thetat.get(n).double()
        if a.shape != b.shape:
            raise ValueError(f"{n}: shapes {tuple(a.shape)} vs {tuple(b.shape)}")
        delta = b - a
        sq = float(delta.pow(2).sum())
        total += sq
        d += delta.numel()
        changed += int((delta.abs() > rel_threshold * a.abs()).sum())
        m = mods.setdefault(module_of(n), {"sq": 0.0, "n": 0, "theta0_sq": 0.0})
        m["sq"] += sq
        m["n"] += delta.numel()
        m["theta0_sq"] += float(a.pow(2).sum())
    norm = math.sqrt(total)
    return {"norm": norm, "d": d, "sigma_sqrt_d": sigma * math.sqrt(d), "ratio_to_sigma_sqrt_d": norm / (sigma * math.sqrt(d)),
            "sparsity_share": changed / d, "rel_threshold": rel_threshold,
            "per_module": {k: {"norm": math.sqrt(v["sq"]), "n": v["n"], "rms": math.sqrt(v["sq"] / v["n"]),
                               "rel_to_theta0": math.sqrt(v["sq"] / v["theta0_sq"]) if v["theta0_sq"] else None}
                           for k, v in sorted(mods.items())}}


@torch.no_grad()
def cosines(theta0: SafeDir, thetat: SafeDir, names: list[str], seeds: list[int], namespace: str, scheme: str,
            sigma: float, device: str, rms: dict | None = None) -> dict[int, float]:
    """cos(Delta_theta, direction of seed i) for every seed, one pass over the tensors."""
    layout = P.identity_layout({n: theta0.shape(n) for n in names})
    c = P.norm_aware_factor({n: rms[n] for n in names}) if scheme == "norm_aware" else None
    dot = {s: 0.0 for s in seeds}
    nn = {s: 0.0 for s in seeds}
    dd = 0.0
    for n in names:
        delta = (thetat.get(n).to(device, torch.float32) - theta0.get(n).to(device, torch.float32))
        dd += float(delta.double().pow(2).sum())
        for s in seeds:
            e = P.scaled_noise(namespace, s, layout[n], delta.shape, device, scheme, sigma, rms, c)
            dot[s] += float((e.double() * delta.double()).sum())
            nn[s] += float(e.double().pow(2).sum())
    return {s: dot[s] / math.sqrt(nn[s] * dd) if dd and nn[s] else float("nan") for s in seeds}


def cosine_summary(cos_by_seed: dict[int, float], improvers: list[int], all_seeds: list[int], d: int,
                   null_seed: int, n_boot: int, conf: float) -> dict:
    """Improver cosines vs a null of the same number of non-improver seeds."""
    non = [s for s in all_seeds if s not in set(improvers)]
    rng = np.random.default_rng(null_seed)
    k = min(len(improvers), len(non))
    null = sorted(rng.choice(non, size=k, replace=False).tolist()) if k else []
    a = np.array([cos_by_seed[s] for s in improvers])
    b = np.array([cos_by_seed[s] for s in null])
    q = (1 - conf) / 2
    diff = None
    if len(a) and len(b):
        bs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(n_boot)]
        diff = {"est": float(a.mean() - b.mean()), "ci": [float(np.quantile(bs, q)), float(np.quantile(bs, 1 - q))]}
    return {"n_improvers": len(a), "n_null": len(b), "null_seeds": null,
            "mean_cos_improvers": float(a.mean()) if len(a) else None, "mean_cos_null": float(b.mean()) if len(b) else None,
            "mean_abs_cos_improvers": float(np.abs(a).mean()) if len(a) else None,
            "mean_abs_cos_null": float(np.abs(b).mean()) if len(b) else None,
            "improvers_minus_null": diff, "random_abs_cos_reference": math.sqrt(2 / (math.pi * d))}


@torch.no_grad()
def write_interpolation(theta0_dir: str | Path, thetat: SafeDir, names: list[str], alpha: float, out_dir: str | Path,
                        dtype: torch.dtype = torch.bfloat16) -> Path:
    """theta_0 + alpha * (theta_t - theta_0) for the perturbed set (other tensors copied from theta_0), as an HF dir."""
    from safetensors.torch import save_file

    theta0_dir, out_dir = Path(theta0_dir), Path(out_dir)
    theta0 = SafeDir(theta0_dir)
    sel = set(names)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in theta0_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, out_dir / f.name)
    weight_map = {}
    for f in sorted(set(theta0.where.values())):
        tensors = {}
        for n in [k for k, v in theta0.where.items() if v == f]:
            a = theta0.get(n)
            if n in sel:
                v = a.float() + alpha * (thetat.get(n).float() - a.float())
                tensors[n] = v.to(dtype).contiguous()
            else:
                tensors[n] = a.contiguous()
            weight_map[n] = f.name
        save_file(tensors, str(out_dir / f.name), metadata={"format": "pt"})
    if len(set(weight_map.values())) > 1:
        (out_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (out_dir / "daa_interpolation.json").write_text(json.dumps({"alpha": alpha, "theta_t": str(thetat.path),
                                                                 "theta_0": str(theta0_dir)}))
    return out_dir
