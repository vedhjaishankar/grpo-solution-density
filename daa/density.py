"""Local solution density, from the results table only (spec section 6). Everything for STRICT and TOLERANT.

Per (checkpoint, sigma_scheme, scorer), with the center = the unperturbed checkpoint (perturb_seed -1):

* relative delta(m): share of perturbations whose accuracy on the whole eval set is >= center + m, for
  m = k * SE (k in ``density.margins.se``; SE = sqrt(p(1-p)/n) at the center) and m = fixed pp.
* CONFIRMED delta (primary): accuracy >= center + m on half A AND on half B, each half scored separately with
  its own center accuracy and (for SE margins) its own SE.
* noise null: the expected raw and confirmed delta when a perturbation has no effect, two ways.
  (1) binomial: a no-effect perturbation's accuracy on a half is Binomial(n_h, p_h) / n_h, independent across
  halves; delta_null = P(>= p + m). (2) question-level bootstrap of the center: resample the center's
  per-question correctness within each half; delta_null = share of resamples >= center + m.
* absolute density: share of perturbations with whole-set accuracy >= tau, tau = step-0 center accuracy +
  ``density.tau_pp`` per scorer, frozen in ``density.tau_file`` after step 0 and never changed.
* Wilson CIs on every share; a bootstrap over seeds as well.
* format split (user, 2026-11-26): a confirmed improver is a *format* improver if it is no longer confirmed when
  the questions the center truncated are dropped from both halves (same margin rule, recomputed on what is left:
  center accuracy, and SE for SE margins). The rest are *reasoning* improvers. Wilson CIs, shares over all seeds.
* paired Delta_i(t) = [s(theta_t + eps_i) - s(theta_t)] - [s(theta_0 + eps_i) - s(theta_0)], same seed i, s =
  whole-set accuracy: mean with a bootstrap CI over seeds; McNemar (exact) on the confirmed-improver indicator,
  theta_0 vs theta_t, paired by seed.

"Share" is over the perturbations present in the table (N = ``perturb.n_seeds`` when complete).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom, binomtest

SCORERS = ("tolerant", "strict")
Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> list[float] | None:
    """Wilson score interval (thicket-coverage src/geometry/stats.py)."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _z(conf: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(0.5 + conf / 2))


def per_seed(df, checkpoint: str, scheme: str, scorer: str) -> dict:
    """Center and per-seed accuracies (whole set and per half) and per-question center correctness."""
    col = f"correct_{scorer}"
    d = df[df["checkpoint"] == checkpoint]
    center = d[d["perturb_seed"] == -1]
    pert = d[(d["sigma_scheme"] == scheme) & (d["perturb_seed"] >= 0)]
    if center.empty:
        raise ValueError(f"{checkpoint}: no center rows")
    qids = sorted(center["question_id"])
    halves = dict(zip(center["question_id"], center["split_half"]))
    hs = sorted(set(halves.values()))
    acc = pert.groupby("perturb_seed")[col].mean()
    n_by_seed = pert.groupby("perturb_seed")[col].size()
    incomplete = n_by_seed[n_by_seed != len(qids)]
    if len(incomplete):
        raise ValueError(f"{checkpoint}/{scheme}: seeds {list(incomplete.index)[:5]} lack questions")
    acc_h = {h: pert[pert["split_half"] == h].groupby("perturb_seed")[col].mean() for h in hs}
    c = center.set_index("question_id")[col]
    return {"seeds": np.array(acc.index), "acc": acc.to_numpy(), "acc_h": {h: acc_h[h].reindex(acc.index).to_numpy()
                                                                              for h in hs},
            "center": float(c.mean()), "center_h": {h: float(c[[q for q in qids if halves[q] == h]].mean()) for h in hs},
            "center_q": {h: c[[q for q in qids if halves[q] == h]].to_numpy().astype(float) for h in hs},
            "n": len(qids), "n_h": {h: sum(1 for q in qids if halves[q] == h) for h in hs}}


def margin(kind: str, k: float, p: float, n: int) -> float:
    return k * math.sqrt(p * (1 - p) / n) if kind == "se" else k / 100.0


def _share(x: np.ndarray, conf: float, n_boot: int, rng) -> dict:
    x = np.asarray(x, dtype=bool)
    n, k = len(x), int(x.sum())
    boot = rng.integers(0, n, size=(n_boot, n)) if n else None
    bs = x[boot].mean(axis=1) if n else np.array([np.nan])
    a = (1 - conf) / 2
    return {"k": k, "n": n, "share": k / n if n else None, "wilson": wilson(k, n, _z(conf)),
            "boot_ci": [float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))] if n else None}


def null_binomial(p: float, n: int, m: float) -> float:
    """P(Binomial(n, p) / n >= p + m)."""
    need = math.ceil(round((p + m) * n, 9))
    return float(binom.sf(need - 1, n, p))


def null_bootstrap(center_q: np.ndarray, m: float, n_boot: int, rng) -> float:
    n = len(center_q)
    p = center_q.mean()
    res = center_q[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return float((res >= p + m - 1e-12).mean())


def center_truncated(df, checkpoint: str) -> set[str]:
    """Questions whose center (unperturbed) completion hit the token cap."""
    c = df[(df["checkpoint"] == checkpoint) & (df["perturb_seed"] == -1)]
    return set(c.loc[c["truncated"].astype(bool), "question_id"])


def _confirmed(s: dict, kind: str, k: float) -> np.ndarray:
    hs = sorted(s["acc_h"])
    m_h = {h: margin(kind, k, s["center_h"][h], s["n_h"][h]) for h in hs}
    return np.all([s["acc_h"][h] >= s["center_h"][h] + m_h[h] - 1e-12 for h in hs], axis=0)


def _without_truncated(df, checkpoint: str, scheme: str, scorer: str, s: dict) -> tuple[dict, dict]:
    """per_seed on the questions the center did not truncate, and how many were dropped per half."""
    trunc = center_truncated(df, checkpoint)
    d = df[(df["checkpoint"] == checkpoint) & ~df["question_id"].isin(trunc)]
    sub = per_seed(d, checkpoint, scheme, scorer)
    if not np.array_equal(sub["seeds"], s["seeds"]):
        raise ValueError(f"{checkpoint}/{scheme}: seeds differ after dropping truncated questions")
    if any(n == 0 for n in sub["n_h"].values()):
        raise ValueError(f"{checkpoint}: a half has no untruncated question at the center")
    return sub, {"n": len(trunc), "n_h": {h: s["n_h"][h] - sub["n_h"][h] for h in s["n_h"]}}


def densities(df, checkpoint: str, scheme: str, scorer: str, cfg: dict, tau: float | None = None) -> dict:
    dc = cfg["density"]
    rng = np.random.default_rng(dc["bootstrap_seed"])
    s = per_seed(df, checkpoint, scheme, scorer)
    out = {"checkpoint": checkpoint, "sigma_scheme": scheme, "scorer": scorer, "n_seeds": len(s["seeds"]),
           "center": s["center"], "center_h": s["center_h"], "mean_acc": float(np.mean(s["acc"])), "margins": {}}
    hs = sorted(s["acc_h"])
    sub, dropped = _without_truncated(df, checkpoint, scheme, scorer, s)
    out["center_truncated"] = dropped
    for kind, ks in (("se", dc["margins"]["se"]), ("pp", dc["margins"]["pp"])):
        for k in ks:
            m_all = margin(kind, k, s["center"], s["n"])
            m_h = {h: margin(kind, k, s["center_h"][h], s["n_h"][h]) for h in hs}
            raw = s["acc"] >= s["center"] + m_all - 1e-12
            conf = np.all([s["acc_h"][h] >= s["center_h"][h] + m_h[h] - 1e-12 for h in hs], axis=0)
            nb_raw = null_binomial(s["center"], s["n"], m_all)
            nb_conf = float(np.prod([null_binomial(s["center_h"][h], s["n_h"][h], m_h[h]) for h in hs]))
            bs_raw = null_bootstrap(np.concatenate([s["center_q"][h] for h in hs]), m_all, dc["n_bootstrap"], rng)
            bs_h = [null_bootstrap(s["center_q"][h], m_h[h], dc["n_bootstrap"], rng) for h in hs]
            out["margins"][f"{kind}{k:g}"] = {
                "m": m_all, "m_h": m_h, "raw": _share(raw, dc["confidence"], dc["n_bootstrap"], rng),
                "confirmed": _share(conf, dc["confidence"], dc["n_bootstrap"], rng),
                "null": {"binomial": {"raw": nb_raw, "confirmed": nb_conf},
                         "bootstrap": {"raw": bs_raw, "confirmed": float(np.prod(bs_h))}},
                "improver_seeds": [int(x) for x in s["seeds"][conf]],
                "format_split": _format_split(s["seeds"], conf, _confirmed(sub, kind, k), dc["confidence"])}
    if tau is not None:
        out["absolute"] = {"tau": tau, **_share(s["acc"] >= tau - 1e-12, dc["confidence"], dc["n_bootstrap"], rng)}
    return out


def _format_split(seeds: np.ndarray, conf: np.ndarray, conf_sub: np.ndarray, confidence: float) -> dict:
    fmt, reas = conf & ~conf_sub, conf & conf_sub
    n, z = len(seeds), _z(confidence)

    def share(x):
        return {"k": int(x.sum()), "n": n, "share": float(x.mean()) if n else None, "wilson": wilson(int(x.sum()), n, z)}

    return {"format": share(fmt), "reasoning": share(reas), "confirmed_without_truncated": share(conf_sub),
            "format_seeds": [int(x) for x in seeds[fmt]], "reasoning_seeds": [int(x) for x in seeds[reas]]}


def confirmed_indicator(df, checkpoint: str, scheme: str, scorer: str, kind: str, k: float) -> dict[int, bool]:
    s = per_seed(df, checkpoint, scheme, scorer)
    return dict(zip((int(x) for x in s["seeds"]), (bool(c) for c in _confirmed(s, kind, k))))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant pairs (b, c)."""
    if b + c == 0:
        return 1.0
    return float(binomtest(b, b + c, 0.5).pvalue)


def paired(df, ckpt_t: str, ckpt_0: str, scheme: str, scorer: str, cfg: dict, kind: str = "pp", k: float = 3) -> dict:
    dc = cfg["density"]
    t, z = per_seed(df, ckpt_t, scheme, scorer), per_seed(df, ckpt_0, scheme, scorer)
    common = np.intersect1d(t["seeds"], z["seeds"])
    it = {s: i for i, s in enumerate(t["seeds"])}
    iz = {s: i for i, s in enumerate(z["seeds"])}
    d = np.array([(t["acc"][it[s]] - t["center"]) - (z["acc"][iz[s]] - z["center"]) for s in common])
    rng = np.random.default_rng(dc["bootstrap_seed"])
    a = (1 - dc["confidence"]) / 2
    bs = d[rng.integers(0, len(d), size=(dc["n_bootstrap"], len(d)))].mean(axis=1) if len(d) else np.array([np.nan])
    ct = confirmed_indicator(df, ckpt_t, scheme, scorer, kind, k)
    c0 = confirmed_indicator(df, ckpt_0, scheme, scorer, kind, k)
    b = sum(1 for s in common if c0[int(s)] and not ct[int(s)])
    c = sum(1 for s in common if ct[int(s)] and not c0[int(s)])
    return {"checkpoint": ckpt_t, "reference": ckpt_0, "sigma_scheme": scheme, "scorer": scorer, "n_seeds": len(d),
            "mean_delta": float(d.mean()) if len(d) else None,
            "boot_ci": [float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))] if len(d) else None,
            "mcnemar": {"margin": f"{kind}{k:g}", "improver_at_ref_only": b, "improver_at_t_only": c,
                        "both": sum(1 for s in common if c0[int(s)] and ct[int(s)]), "p": mcnemar_exact(b, c)}}


def tau_from_center(df, checkpoint: str, scorer: str, tau_pp: float) -> float:
    d = df[(df["checkpoint"] == checkpoint) & (df["perturb_seed"] == -1)]
    return float(d[f"correct_{scorer}"].mean()) + tau_pp / 100.0
