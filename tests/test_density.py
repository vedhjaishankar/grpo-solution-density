"""Density on synthetic tables: no-effect perturbations sit at the null; a planted share is recovered; paired = 0."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from daa import config as C
from daa import density as D

N_H = 400
P0 = 0.3


def synth(n_seeds, p_seed, rng, checkpoint="step0", scheme="iso_0.001"):
    """Center: exactly P0 on each half. Seed i: every question correct with prob p_seed[i], independently."""
    q = [f"tz:{i}" for i in range(2 * N_H)]
    half = ["A"] * N_H + ["B"] * N_H
    center = np.zeros(2 * N_H, bool)
    k = int(P0 * N_H)
    center[:k] = True
    center[N_H:N_H + k] = True
    frames = [pd.DataFrame({"checkpoint": checkpoint, "perturb_seed": -1, "sigma_scheme": "center",
                            "question_id": q, "split_half": half, "correct_strict": center, "correct_tolerant": center,
                            "truncated": False})]
    for s in range(n_seeds):
        c = rng.random(2 * N_H) < p_seed[s]
        frames.append(pd.DataFrame({"checkpoint": checkpoint, "perturb_seed": s, "sigma_scheme": scheme,
                                    "question_id": q, "split_half": half, "correct_strict": c, "correct_tolerant": c,
                                    "truncated": False}))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def dcfg(cfg):
    c = C.deepcopy(cfg)
    c["density"]["n_bootstrap"] = 2000
    return c


def test_wilson_matches_scipy():
    lo, hi = D.wilson(20, 400)
    ci = binomtest(20, 400).proportion_ci(method="wilson")
    assert lo == pytest.approx(ci.low, abs=1e-9) and hi == pytest.approx(ci.high, abs=1e-9)


def test_no_effect_sits_at_the_null(dcfg):
    n = 1500
    df = synth(n, [P0] * n, np.random.default_rng(1))
    r = D.densities(df, "step0", "iso_0.001", "tolerant", dcfg)
    for key in ("se1", "se2", "pp3"):
        m = r["margins"][key]
        for kind in ("raw", "confirmed"):
            null = m["null"]["binomial"][kind]
            se = math.sqrt(max(null * (1 - null), 1e-4) / n)
            assert abs(m[kind]["share"] - null) < 4 * se + 0.005, (key, kind, m[kind]["share"], null)
            assert abs(m["null"]["bootstrap"][kind] - null) < 0.05, (key, kind)


def test_planted_improvers_recovered(dcfg):
    n, share = 600, 0.3
    rng = np.random.default_rng(2)
    planted = set(rng.choice(n, int(share * n), replace=False).tolist())
    df = synth(n, [P0 + 0.12 if s in planted else P0 for s in range(n)], rng)
    r = D.densities(df, "step0", "iso_0.001", "strict", dcfg)
    m = r["margins"]["pp3"]
    null = m["null"]["binomial"]["confirmed"]
    expect = share * 0.99 + (1 - share) * null           # a +12 pp seed clears +3 pp on both halves ~always
    assert m["confirmed"]["share"] == pytest.approx(expect, abs=0.05)
    lo, hi = m["confirmed"]["wilson"]
    assert lo <= m["confirmed"]["share"] <= hi
    hit = set(m["improver_seeds"])
    assert len(hit & planted) / len(planted) > 0.95


def test_paired_delta_zero_for_identical_checkpoints(dcfg):
    rng = np.random.default_rng(3)
    p = [P0 + (0.1 if s % 4 == 0 else 0) for s in range(200)]
    a = synth(200, p, rng)
    b = a.copy()
    b["checkpoint"] = "step_400"
    r = D.paired(pd.concat([a, b]), "step_400", "step0", "iso_0.001", "tolerant", dcfg)
    assert r["mean_delta"] == 0 and r["boot_ci"] == [0, 0]
    assert r["mcnemar"]["improver_at_ref_only"] == r["mcnemar"]["improver_at_t_only"] == 0
    assert r["mcnemar"]["p"] == 1.0 and r["n_seeds"] == 200


def test_paired_detects_a_shift(dcfg):
    rng = np.random.default_rng(4)
    a = synth(200, [P0] * 200, rng)
    b = synth(200, [P0 + 0.1] * 200, rng, checkpoint="step_400")
    r = D.paired(pd.concat([a, b]), "step_400", "step0", "iso_0.001", "tolerant", dcfg)
    assert r["mean_delta"] == pytest.approx(0.1, abs=0.01) and r["boot_ci"][0] > 0.08
    assert r["mcnemar"]["p"] < 1e-6


def test_absolute_density_and_tau(dcfg):
    df = synth(100, [P0 + 0.2] * 50 + [P0] * 50, np.random.default_rng(5))
    tau = D.tau_from_center(df, "step0", "strict", dcfg["density"]["tau_pp"])
    assert tau == pytest.approx(P0 + dcfg["density"]["tau_pp"] / 100)
    r = D.densities(df, "step0", "iso_0.001", "strict", dcfg, tau)
    assert r["absolute"]["share"] == pytest.approx(0.5, abs=0.03)


def test_missing_questions_refused(dcfg):
    df = synth(5, [P0] * 5, np.random.default_rng(6))
    df = df.drop(df[(df.perturb_seed == 2)].index[:3])
    with pytest.raises(ValueError, match="lack questions"):
        D.densities(df, "step0", "iso_0.001", "strict", dcfg)


def test_null_binomial_exact():
    # P(Bin(400, .3)/400 >= .33) = P(X >= 132)
    from scipy.stats import binom

    assert D.null_binomial(0.3, 400, 0.03) == pytest.approx(float(binom.sf(131, 400, 0.3)))


def test_format_split_separates_truncation_winners(dcfg):
    """Center: 120/400 right per half; questions 300-339 of each half truncated (so wrong). Seed 0 fixes only those
    (format), seed 1 fixes 200-239 instead (reasoning), seed 2 is the center (no improver)."""
    q = [f"tz:{i}" for i in range(2 * N_H)]
    half = ["A"] * N_H + ["B"] * N_H
    idx = np.arange(2 * N_H) % N_H
    center = idx < 120
    trunc = (idx >= 300) & (idx < 340)
    gains = {0: trunc, 1: (idx >= 200) & (idx < 240), 2: np.zeros(2 * N_H, bool)}
    frames = [pd.DataFrame({"checkpoint": "step0", "perturb_seed": -1, "sigma_scheme": "center", "question_id": q,
                            "split_half": half, "correct_strict": center, "correct_tolerant": center, "truncated": trunc})]
    for seed, g in gains.items():
        c = center | g
        frames.append(pd.DataFrame({"checkpoint": "step0", "perturb_seed": seed, "sigma_scheme": "iso_0.001",
                                    "question_id": q, "split_half": half, "correct_strict": c, "correct_tolerant": c,
                                    "truncated": trunc & ~g}))
    df = pd.concat(frames, ignore_index=True)
    r = D.densities(df, "step0", "iso_0.001", "tolerant", dcfg)
    assert r["center_truncated"] == {"n": 80, "n_h": {"A": 40, "B": 40}}
    for key in ("se1", "se2", "pp3"):
        m = r["margins"][key]
        assert m["improver_seeds"] == [0, 1], key
        f = m["format_split"]
        assert f["format_seeds"] == [0] and f["reasoning_seeds"] == [1], key
        assert f["format"]["k"] + f["reasoning"]["k"] == m["confirmed"]["k"]
        assert f["format"]["share"] == pytest.approx(1 / 3)
