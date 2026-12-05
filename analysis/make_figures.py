"""Every figure of the analysis, as PNGs in figures/, from the results tables only (CPU; run by reproduce_figures.sh).

Inputs (all in this repository; nothing here needs a GPU):
  results/table/{eval,monitor}/...      per-question rows (daa/schema.py)
  results/reports/density.json          scripts/density_report.py (reproduce_figures.sh runs it first)
  results/reports/collapse_*.parquet    scripts/collapse_report.py
  results/geometry/<checkpoint>.json    scripts/geometry_report.py
  results/grpo_logs/*.parquet           GRPO trainer logs
  configs/{base,checkpoints}.yaml

The SFT control is not included: that run diverged to NaN during training and its results are invalid.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

FIG = ROOT / "figures"

# ---- palette: dataviz reference instance, light mode (static print figures) ----
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
GRAY_MARK = "#b9b8b2"

CKPTS = ["step0", "step_025", "step_050", "step_400"]
CK_LABEL = {"step0": r"$\theta_0$", "step_025": "step 25\n(early)", "step_050": "step 50\n(middle)",
            "step_400": "step 400\n(final)"}
CK_SHORT = {"step0": r"$\theta_0$", "step_025": "step 25", "step_050": "step 50", "step_400": "step 400"}
SCHEMES = ["iso_0.001", "norm_aware_0.001"]
SCH_LABEL = {"iso_0.001": "isotropic", "norm_aware_0.001": "norm-aware"}


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.bbox": "tight", "savefig.dpi": 200,
        "pdf.fonttype": 42,
    })


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# ---------------------------------------------------------------- loading
def load_eval() -> pd.DataFrame:
    parts = sorted(glob.glob(str(ROOT / "results/table/eval/*/*/*.parquet")))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    assert not (df["checkpoint"] == "sft_matched").any(), "SFT tables must stay quarantined"
    return df


def load_monitor() -> pd.DataFrame:
    parts = sorted(glob.glob(str(ROOT / "results/table/monitor/*/*/*.parquet")))
    m = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    return m[~m["checkpoint"].str.startswith("sft")]


def items_table() -> pd.DataFrame:
    from daa import config as C
    from daa import splits as SP

    cfg = C.load()
    rows = []
    for which in ("eval", "monitor"):
        for it in SP.eval_items(cfg, which):
            rows.append({"set": which, "question_id": it["question_id"], "split_half": it.get("split_half"),
                         "numbers": " ".join(str(x) for x in it["numbers"]), "n_numbers": len(it["numbers"]),
                         "target": it["target"]})
    return pd.DataFrame(rows)


def per_seed(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (checkpoint, scheme, seed) incl. centers: accuracy overall and per half, both scorers."""
    g = df.groupby(["checkpoint", "sigma_scheme", "perturb_seed"])
    out = g.agg(acc_tolerant=("correct_tolerant", "mean"), acc_strict=("correct_strict", "mean"),
                truncated=("truncated", "mean"), parse_ok=("parse_ok", "mean"),
                mean_tokens=("n_tokens", "mean")).reset_index()
    for h in ("A", "B"):
        gh = df[df["split_half"] == h].groupby(["checkpoint", "sigma_scheme", "perturb_seed"])
        hh = gh.agg(**{f"acc_tolerant_{h}": ("correct_tolerant", "mean"),
                       f"acc_strict_{h}": ("correct_strict", "mean")}).reset_index()
        out = out.merge(hh, on=["checkpoint", "sigma_scheme", "perturb_seed"])
    return out


# ---------------------------------------------------------------- figures
def fig_monitor(mon: pd.DataFrame, ev_ctr: pd.DataFrame, chosen: dict):
    acc = mon.groupby("checkpoint")["correct_tolerant"].mean()
    steps = sorted(int(c.split("_")[1]) if c != "step0" else 0 for c in acc.index)
    y = [acc["step0" if s == 0 else f"step_{s:03d}"] for s in steps]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(steps, y, color=BLUE, marker="o", ms=4, label="monitor slice (200 items)")
    e = {0: "step0", 25: "step_025", 50: "step_050", 400: "step_400"}
    ax.plot(list(e), [ev_ctr.loc[v, "acc_tolerant"] for v in e.values()], ls="none", marker="D", ms=6,
            color=ORANGE, mec=SURFACE, mew=1.2, label="eval set (800 items)", zorder=4)
    for key in ("early", "middle"):
        thr = chosen[key]["threshold"]
        ax.axhline(thr, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(402, thr, f"{key} threshold {thr:.3f}", va="center", ha="left", fontsize=7.5, color=INK2)
    for key in ("early", "middle", "final"):
        s = chosen[key]["step"]
        pos = {"early": (70, 0.25), "middle": (105, 0.42), "final": (370, 0.56)}[key]
        ax.annotate(f"{key} (step {s})", (s, acc[f'step_{s:03d}']), xytext=pos, textcoords="data",
                    ha="left" if key != "final" else "center", fontsize=7.5, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("greedy accuracy (TOLERANT)")
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xlim(-8, 400 + 8)
    ax.set_ylim(-0.02, 0.85)
    ax.legend(loc="upper left")
    save(fig, "monitor_curve")


def fig_training(tr: pd.DataFrame):
    panels = [("mean_reward", "mean rollout reward (STRICT)", True),
              ("trl_frac_reward_zero_std", "groups with zero reward variance", True),
              ("kl", r"KL to $\theta_0$ (as logged)", False),
              ("entropy", "token entropy", False),
              ("mean_response_length", "completion length (tokens)", False),
              ("truncation_rate", "rollout truncation rate", True)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=True)
    for ax, (col, title, is_pct) in zip(axes.flat, panels):
        s = tr[["step", col]].dropna()
        ax.plot(s["step"], s[col], color=GRAY_MARK, lw=0.8)
        sm = s[col].rolling(10, center=True, min_periods=3).mean()
        ax.plot(s["step"], sm, color=BLUE, lw=1.8)
        ax.set_title(title, loc="left")
        if is_pct:
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    for ax in axes[1]:
        ax.set_xlabel("GRPO step")
    fig.text(0.99, 0.005, "gray: per step; blue: 10-step rolling mean", ha="right", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, "grpo_training")


def fig_perturbed(ps: pd.DataFrame):
    """(a) perturbed accuracies with the center; (b) the same as difference from the center."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    rng = np.random.default_rng(0)
    for panel, ax in enumerate(axes):
        for i, ck in enumerate(CKPTS):
            ctr = ps[(ps.checkpoint == ck) & (ps.perturb_seed == -1)]["acc_tolerant"].iloc[0]
            for j, sch in enumerate(SCHEMES):
                v = ps[(ps.checkpoint == ck) & (ps.sigma_scheme == sch) & (ps.perturb_seed >= 0)]["acc_tolerant"]
                if v.empty:
                    continue
                x0 = i + (-0.17 if j == 0 else 0.17)
                vals = v.to_numpy() - (ctr if panel == 1 else 0)
                ax.scatter(x0 + rng.uniform(-0.11, 0.11, len(vals)), vals, s=7, color=[BLUE, ORANGE][j],
                           alpha=0.55, lw=0, label=SCH_LABEL[sch] if i in (0,) else None)
            yc = 0 if panel == 1 else ctr
            ax.plot([i - 0.38, i + 0.38], [yc, yc], color=INK, lw=1.6, label="center (unperturbed)" if i == 0 else None)
        ax.set_xticks(range(len(CKPTS)), [CK_LABEL[c] for c in CKPTS])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("eval accuracy (TOLERANT)")
    axes[0].set_title("(a) accuracy of the 200 perturbed models", loc="left")
    axes[1].set_ylabel("perturbed minus center accuracy")
    axes[1].set_title("(b) gain over the unperturbed center", loc="left")
    axes[1].axhline(0.03, color=MUTED, lw=1, ls=(0, (4, 3)))
    axes[1].text(3.45, 0.03, "+3 pp", fontsize=7.5, color=INK2, va="bottom", ha="right")
    axes[0].legend(loc="upper left", markerscale=2)
    fig.tight_layout()
    save(fig, "perturbed_accuracy")


def fig_density(dens: list[dict]):
    margins = [("se1", "1 SE"), ("se2", "2 SE"), ("pp3", "3 pp")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    rows = [(ck, sch) for ck in CKPTS for sch in SCHEMES
            if any(d["checkpoint"] == ck and d["sigma_scheme"] == sch for d in dens)]
    for ax, scorer in zip(axes, ("tolerant", "strict")):
        w = 0.25
        for mi, (mk, ml) in enumerate(margins):
            xs, ys, lo, hi = [], [], [], []
            for ri, (ck, sch) in enumerate(rows):
                d = next(d for d in dens if d["checkpoint"] == ck and d["sigma_scheme"] == sch and d["scorer"] == scorer)
                c = d["margins"][mk]["confirmed"]
                xs.append(ri + (mi - 1) * w)
                ys.append(c["share"])
                lo.append(max(0.0, c["share"] - c["wilson"][0]))
                hi.append(max(0.0, c["wilson"][1] - c["share"]))
            ax.bar(xs, ys, width=w - 0.03, color=[BLUE, ORANGE, AQUA][mi], label=ml)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
        for ri, (ck, sch) in enumerate(rows):
            d = next(d for d in dens if d["checkpoint"] == ck and d["sigma_scheme"] == sch and d["scorer"] == scorer)
            k = d["margins"]["pp3"]["confirmed"]["k"]
            ax.text(ri + w, d["margins"]["pp3"]["confirmed"]["wilson"][1] + 0.02, str(k), ha="center", fontsize=7,
                    color=INK2)
        ax.set_xticks(range(len(rows)), [f"{CK_SHORT[ck]}\n{'iso' if sch.startswith('iso') else 'norm-aw.'}" for ck, sch in rows],
                      fontsize=7)
        ax.set_title(f"{scorer.upper()} scorer" + (" (primary)" if scorer == "tolerant" else ""), loc="left")
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("confirmed density (share of 200)")
    axes[0].legend(title="margin", loc="upper right", title_fontsize=8)
    fig.text(0.99, -0.02, "bars: share of 200 perturbations better on half A and half B; whiskers: Wilson 95% CI; "
             "number: k/200 at 3 pp", ha="right", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, "density_bars")


def fig_halves(ps: pd.DataFrame):
    sel = [("step0", "iso_0.001"), ("step_025", "iso_0.001"), ("step_400", "iso_0.001")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharex=True, sharey=True)
    for ax, (ck, sch) in zip(axes, sel):
        c = ps[(ps.checkpoint == ck) & (ps.perturb_seed == -1)].iloc[0]
        v = ps[(ps.checkpoint == ck) & (ps.sigma_scheme == sch) & (ps.perturb_seed >= 0)]
        dA = v["acc_tolerant_A"] - c["acc_tolerant_A"]
        dB = v["acc_tolerant_B"] - c["acc_tolerant_B"]
        conf = (dA >= 0.03 - 1e-12) & (dB >= 0.03 - 1e-12)
        ax.add_patch(plt.Rectangle((0.03, 0.03), 1, 1, color=BLUE, alpha=0.07, lw=0))
        ax.scatter(dA[~conf], dB[~conf], s=9, color=GRAY_MARK, lw=0)
        ax.scatter(dA[conf], dB[conf], s=9, color=BLUE, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(f"{CK_SHORT[ck]}: {int(conf.sum())}/200 confirmed", loc="left")
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlabel("gain on half A")
    axes[0].set_ylabel("gain on half B")
    axes[0].set_xlim(-0.2, 0.3)
    axes[0].set_ylim(-0.2, 0.3)
    fig.text(0.99, -0.04, "one dot per seed; shaded: both halves gain at least 3 pp (TOLERANT, isotropic noise)",
             ha="right", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, "halves_scatter")


def fig_paired(ps: pd.DataFrame):
    def gain(ck, sch):
        c = ps[(ps.checkpoint == ck) & (ps.perturb_seed == -1)]["acc_tolerant"].iloc[0]
        v = ps[(ps.checkpoint == ck) & (ps.sigma_scheme == sch) & (ps.perturb_seed >= 0)].set_index("perturb_seed")
        return v["acc_tolerant"] - c
    g0 = gain("step0", "iso_0.001")
    sel = ["step_025", "step_050", "step_400"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharex=True, sharey=True)
    for ax, ck in zip(axes, sel):
        gt = gain(ck, "iso_0.001").reindex(g0.index)
        r = np.corrcoef(g0, gt)[0, 1]
        ax.scatter(g0, gt, s=9, color=BLUE, lw=0, alpha=0.8)
        ax.plot([-0.1, 0.25], [-0.1, 0.25], color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(f"{CK_SHORT[ck]} (r = {r:.2f})", loc="left")
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlabel(r"gain of seed $i$ at $\theta_0$")
    axes[0].set_ylabel(r"gain of seed $i$ at checkpoint")
    fig.text(0.99, -0.04, "same noise seed at both points; dashed: equal gain (TOLERANT, isotropic)", ha="right",
             fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, "paired_seeds")
    return {ck: float(np.corrcoef(g0, gain(ck, "iso_0.001").reindex(g0.index))[0, 1]) for ck in sel}


def fig_interp(ps: pd.DataFrame, norms: dict):
    it = ps[ps.checkpoint.str.startswith("interp_")].copy()
    it["alpha"] = it.checkpoint.str.replace("interp_", "").astype(float)
    it = it.sort_values("alpha")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axes[0]
    ax.plot(it.alpha, it.acc_tolerant, color=BLUE, marker="o", ms=5, label="TOLERANT")
    ax.plot(it.alpha, it.acc_strict, color=ORANGE, marker="s", ms=4, label="STRICT")
    for ck in ("step_025", "step_050"):
        a = norms[ck] / norms["step_400"]
        y = ps[(ps.checkpoint == ck) & (ps.perturb_seed == -1)]["acc_tolerant"].iloc[0]
        ax.scatter([a], [y], marker="D", s=36, color=AQUA, edgecolor=SURFACE, lw=1, zorder=5,
                   label="GRPO checkpoint" if ck == "step_025" else None)
        ax.annotate(CK_SHORT[ck], (a, y), xytext=(6, -10), textcoords="offset points", fontsize=7.5, color=INK2)
    ax.axvline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlabel(r"$\alpha$ in $\theta_0 + \alpha\,\Delta\theta_{400}$")
    ax.set_ylabel("eval accuracy (center)")
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_title("(a) accuracy along the straight line", loc="left")
    ax.legend(loc="lower right")
    ax = axes[1]
    ax.plot(it.alpha, it.truncated, color=BLUE, marker="o", ms=5)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("truncated at 1,024 tokens")
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.axvline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_title("(b) truncation along the line", loc="left")
    fig.text(0.99, -0.04, r"checkpoints placed at $\alpha=\|\Delta\theta_t\|/\|\Delta\theta_{400}\|$; they are not "
             "on the line", ha="right", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, "interpolation")
    return it


def fig_trunc(ps: pd.DataFrame):
    rows = [(ck, "iso_0.001") for ck in CKPTS]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, col, title in ((axes[0], "truncated", "(a) truncated at the 1,024-token cap"),
                           (axes[1], "parse_ok", "(b) an answer could be parsed")):
        xs = np.arange(len(rows))
        c = [ps[(ps.checkpoint == ck) & (ps.perturb_seed == -1)][col].iloc[0] for ck, _ in rows]
        p = [ps[(ps.checkpoint == ck) & (ps.sigma_scheme == sch) & (ps.perturb_seed >= 0)][col].mean() for ck, sch in rows]
        ax.bar(xs - 0.18, c, 0.34, color=INK2, label="center")
        ax.bar(xs + 0.18, p, 0.34, color=BLUE, label="mean of 200 perturbed")
        for x, a, b in zip(xs, c, p):
            ax.text(x - 0.18, a + 0.015, f"{100*a:.0f}", ha="center", fontsize=7, color=INK2)
            ax.text(x + 0.18, b + 0.015, f"{100*b:.0f}", ha="center", fontsize=7, color=INK2)
        ax.set_xticks(xs, [CK_LABEL[ck] for ck, _ in rows], fontsize=7.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "truncation")


def fig_lengths(df: pd.DataFrame):
    ctr = df[(df.perturb_seed == -1) & df.checkpoint.isin(CKPTS)]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True)
    bins = np.arange(0, 1025, 32)
    for ax, ck in zip(axes, CKPTS):
        t = ctr[ctr.checkpoint == ck]["n_tokens"]
        ax.hist(t, bins=bins, color=BLUE, rwidth=0.85)
        ax.axvline(t.median(), color=INK, lw=1)
        ax.set_title(f"{CK_SHORT[ck]}: median {int(t.median())}", loc="left", fontsize=8.5)
        ax.set_xlabel("completion tokens")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("eval items")
    fig.tight_layout()
    save(fig, "lengths")


def fig_by_n(df: pd.DataFrame, items: pd.DataFrame):
    nn = items[items.set == "eval"].set_index("question_id")["n_numbers"]
    d = df[df.checkpoint.isin(CKPTS) & (df.sigma_scheme.isin(["center", "iso_0.001"]))].copy()
    d["n_numbers"] = d.question_id.map(nn)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, n in zip(axes, (3, 4)):
        xs = np.arange(len(CKPTS))
        c = [d[(d.checkpoint == ck) & (d.perturb_seed == -1) & (d.n_numbers == n)].correct_tolerant.mean() for ck in CKPTS]
        p = [d[(d.checkpoint == ck) & (d.perturb_seed >= 0) & (d.n_numbers == n)].correct_tolerant.mean() for ck in CKPTS]
        ax.bar(xs - 0.18, c, 0.34, color=INK2, label="center")
        ax.bar(xs + 0.18, p, 0.34, color=BLUE, label="mean of 200 perturbed")
        for x, a, b in zip(xs, c, p):
            ax.text(x - 0.18, a + 0.015, f"{100*a:.0f}", ha="center", fontsize=7, color=INK2)
            ax.text(x + 0.18, b + 0.015, f"{100*b:.0f}", ha="center", fontsize=7, color=INK2)
        k = int(nn.eq(n).sum())
        ax.set_title(f"{n}-number problems ({k} items)", loc="left")
        ax.set_xticks(xs, [CK_LABEL[c] for c in CKPTS], fontsize=7.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("accuracy (TOLERANT)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "by_n_numbers")


def fig_geometry(geo: dict, norms_curve: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    nc = norms_curve.sort_values("step")
    ax.plot(nc.step, nc.norm, color=BLUE, marker="o", ms=4)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel(r"$\|\theta_t-\theta_0\|_2$")
    ax.set_title("(a) distance travelled from $\\theta_0$", loc="left")
    sd = geo["step_400"]["delta"]["sigma_sqrt_d"]
    ax.text(0.03, 0.95, f"one perturbation has norm\n$\\sigma\\sqrt{{d}}$ = {sd:.1f}, "
            f"{sd / geo['step_400']['delta']['norm']:.0f}x the final update", transform=ax.transAxes,
            va="top", fontsize=7.5, color=INK2)
    ax = axes[1]
    mods = sorted(geo["step_400"]["delta"]["per_module"],
                  key=lambda m: geo["step_400"]["delta"]["per_module"][m]["rel_to_theta0"])
    ys = np.arange(len(mods))
    for j, ck in enumerate(["step_025", "step_050", "step_400"]):
        v = [geo[ck]["delta"]["per_module"][m]["rel_to_theta0"] for m in mods]
        ax.barh(ys + (j - 1) * 0.27, v, 0.25, color=[BLUE, ORANGE, AQUA][j], label=CK_SHORT[ck])
    ax.set_yticks(ys, [m.replace(".weight", "").replace(".bias", " (bias)") for m in mods], fontsize=7)
    ax.set_xlabel(r"$\|\Delta\theta_m\| / \|\theta_{0,m}\|$ ($\times 10^{-4}$)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 1e4:g}"))
    ax.set_title("(b) relative update by module type", loc="left")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "geometry")


def fig_cosine(geo: dict, dens_step0_improvers: set[int]):
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    rng = np.random.default_rng(1)
    for i, ck in enumerate(["step_025", "step_050", "step_400"]):
        cb = {int(k): v for k, v in geo[ck]["cos_by_seed"].items()}
        imp = np.array([v for k, v in cb.items() if k in dens_step0_improvers])
        nul = np.array([v for k, v in cb.items() if k not in dens_step0_improvers])
        ax.scatter(i - 0.17 + rng.uniform(-0.1, 0.1, len(imp)), imp, s=8, color=BLUE, lw=0, alpha=0.7,
                   label=r"$\theta_0$ confirmed improvers" if i == 0 else None)
        ax.scatter(i + 0.17 + rng.uniform(-0.1, 0.1, len(nul)), nul, s=8, color=GRAY_MARK, lw=0,
                   label="other seeds" if i == 0 else None)
        ax.plot([i - 0.3, i - 0.04], [imp.mean()] * 2, color=INK, lw=1.5)
        ax.plot([i + 0.04, i + 0.3], [nul.mean()] * 2, color=INK, lw=1.5)
        e = geo[ck]["cosine"]["improvers_minus_null"]
        ax.text(i, 7.6e-5, f"improvers $-$ others: {e['est']*1e6:.1f}\n95% CI [{e['ci'][0]*1e6:.1f}, "
                f"{e['ci'][1]*1e6:.1f}] ($\\times10^{{-6}}$)", ha="center", va="top", fontsize=7, color=INK2)
    r = geo["step_400"]["cosine"]["random_abs_cos_reference"]
    for s in (r, -r):
        ax.axhline(s, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(2.45, r, r"random $|\cos|$", fontsize=7, color=INK2, va="bottom", ha="right")
    ax.set_xticks(range(3), [CK_SHORT[c] for c in ["step_025", "step_050", "step_400"]])
    ax.set_ylabel(r"$\cos(\Delta\theta_t,\ \varepsilon_i)$")
    ax.set_ylim(-7.5e-5, 8.0e-5)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.legend(loc="lower left", markerscale=2, ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, "cosine")


def fig_collapse(rb: pd.DataFrame, held: pd.DataFrame):
    r = rb[(rb.scorer == "tolerant") & (rb.sigma_scheme == "iso_0.001")]
    lab = held[held.scorer == "tolerant"].set_index("question_id")["label"]
    r = r.assign(label=r.question_id.map(lab))
    order = [x for x in ["all_wrong", "mixed", "all_correct"] if (r.label == x).any()]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, col, title in ((axes[0], "rescue_rate", "(a) rescue rate on items the center gets wrong"),
                           (axes[1], "break_rate", "(b) break rate on items the center gets right")):
        xs = np.arange(len(CKPTS))
        for j, lb in enumerate(order):
            v = [r[(r.checkpoint == ck) & (r.label == lb)][col].mean() for ck in CKPTS]
            ax.bar(xs + (j - 1) * 0.27, np.nan_to_num(v), 0.25, color=[BLUE, ORANGE, AQUA][j],
                   label=lb.replace("_", " "))
        ax.set_xticks(xs, [CK_LABEL[c] for c in CKPTS], fontsize=7.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean share of 200 perturbations")
    axes[0].legend(title=r"$\theta_0$ sampled label (G = 8, T = 1)", loc="upper left", title_fontsize=7.5)
    axes[0].set_ylim(0, 1)
    fig.tight_layout()
    save(fig, "collapse")


def fig_rescue_concentration(rb: pd.DataFrame):
    r = rb[(rb.scorer == "tolerant") & (rb.sigma_scheme == "iso_0.001") & (rb.checkpoint == "step0")]
    v = np.sort(r["rescue_rate"].dropna().to_numpy())[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    ax.bar(np.arange(len(v)), v, width=1.0, color=BLUE)
    ax.set_xlabel(r"eval items the $\theta_0$ center gets wrong, sorted by rescue rate")
    ax.set_ylabel("rescue rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    n_any = int((v > 0).sum())
    ax.text(0.98, 0.9, f"{n_any} of {len(v)} wrong items are rescued by at least one perturbation",
            transform=ax.transAxes, ha="right", fontsize=7.5, color=INK2)
    ax.grid(axis="x", visible=False)
    save(fig, "rescue_concentration")
    return n_any, len(v)


SHORT = 100  # post-hoc: a completion of <= SHORT tokens is a "short answer" (no worked reasoning)


def fig_short_mode(df: pd.DataFrame):
    """Post hoc (not in the 2026-11-05 spec): per seed, accuracy against the share of short answers."""
    d = df[df.checkpoint.isin(CKPTS) & df.sigma_scheme.isin(["center", "iso_0.001"])].assign(short=lambda x: x.n_tokens <= SHORT)
    s = d.groupby(["checkpoint", "perturb_seed"]).agg(acc=("correct_tolerant", "mean"), short=("short", "mean")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    v = s[(s.checkpoint == "step0") & (s.perturb_seed >= 0)]
    c = s[(s.checkpoint == "step0") & (s.perturb_seed == -1)].iloc[0]
    ax.scatter(v.short, v.acc, s=10, color=BLUE, lw=0, alpha=0.8, label="perturbed (200 seeds)")
    ax.scatter([c.short], [c.acc], s=60, marker="D", color=ORANGE, edgecolor=SURFACE, lw=1, zorder=4, label="center")
    r = np.corrcoef(v.short, v.acc)[0, 1]
    ax.set_title(rf"(a) $\theta_0$: accuracy vs short answers (r = {r:.2f})", loc="left")
    ax.set_xlabel(f"share of items answered in $\\leq${SHORT} tokens")
    ax.set_ylabel("eval accuracy (TOLERANT)")
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(loc="upper right")
    ax = axes[1]
    xs = np.arange(len(CKPTS))
    cs = [s[(s.checkpoint == ck) & (s.perturb_seed == -1)].short.iloc[0] for ck in CKPTS]
    pm = [s[(s.checkpoint == ck) & (s.perturb_seed >= 0)].short.mean() for ck in CKPTS]
    ax.bar(xs - 0.18, cs, 0.34, color=INK2, label="center")
    ax.bar(xs + 0.18, pm, 0.34, color=BLUE, label="mean of 200 perturbed")
    for x, a_, b_ in zip(xs, cs, pm):
        ax.text(x - 0.18, a_ + 0.015, f"{100*a_:.0f}", ha="center", fontsize=7, color=INK2)
        ax.text(x + 0.18, b_ + 0.015, f"{100*b_:.0f}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(xs, [CK_LABEL[c] for c in CKPTS], fontsize=7.5)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_title(f"(b) items answered in $\\leq${SHORT} tokens", loc="left")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "short_mode")
    pert = d[(d.checkpoint == "step0") & (d.perturb_seed >= 0)]
    ctr = d[(d.checkpoint == "step0") & (d.perturb_seed == -1)]
    return {"r": r, "ctr_short": c.short, "pert_short": pm[0], "ctr_acc_short": ctr[ctr.short].correct_tolerant.mean(),
            "ctr_acc_long": ctr[~ctr.short & ~ctr.truncated].correct_tolerant.mean(),
            "pert_acc_long": pert[~pert.short & ~pert.truncated].correct_tolerant.mean(),
            "ctr_med": ctr.n_tokens.median(), "pert_med": pert.n_tokens.median(),
            "short400": cs[-1]}


def fig_monitor_vs_eval(mon: pd.DataFrame, ps: pd.DataFrame, items: pd.DataFrame):
    nn = pd.concat([items.set_index("question_id")["n_numbers"]])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for ck in CKPTS:
        m = mon[mon.checkpoint == ck]["correct_tolerant"].mean()
        e = ps[(ps.checkpoint == ck) & (ps.perturb_seed == -1)]["acc_tolerant"].iloc[0]
        ax.scatter([e], [m], s=40, color=ORANGE if ck == "step0" else BLUE, zorder=3)
        ax.annotate(CK_SHORT[ck], (e, m), xytext=(6, -3), textcoords="offset points", fontsize=7.5, color=INK2)
    ax.plot([0, 0.8], [0, 0.8], color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlabel("eval accuracy (800 items)")
    ax.set_ylabel("monitor accuracy (200 items)")
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    save(fig, "monitor_vs_eval")


# ---------------------------------------------------------------- main
def main():
    style()
    chosen = yaml.safe_load(open(ROOT / "configs/checkpoints.yaml"))["rule"]
    rep = json.load(open(ROOT / "results/reports/density.json"))
    dens = rep["densities"]
    geo = {ck: json.load(open(ROOT / f"results/geometry/{ck}.json")) for ck in ["step_025", "step_050", "step_400"]}
    tr = pd.read_parquet(ROOT / "results/grpo_logs/train_steps.parquet")
    norms_curve = pd.read_parquet(ROOT / "results/grpo_logs/norms.parquet")
    rb = pd.read_parquet(ROOT / "results/reports/collapse_rescue_break.parquet")
    held = pd.read_parquet(ROOT / "results/reports/collapse_heldout_labels.parquet")

    df = load_eval()
    mon = load_monitor()
    items = items_table()
    ps = per_seed(df)
    ev_ctr = ps[ps.perturb_seed == -1].set_index("checkpoint")

    # ---- figures
    fig_monitor(mon, ev_ctr, chosen)
    fig_training(tr)
    fig_perturbed(ps)
    fig_density(dens)
    fig_halves(ps)
    corr = fig_paired(ps)
    gnorm = {ck: geo[ck]["delta"]["norm"] for ck in geo}
    it = fig_interp(ps, gnorm)
    fig_trunc(ps)
    fig_lengths(df)
    fig_by_n(df, items)
    fig_geometry(geo, norms_curve)
    d0 = next(d for d in dens if d["checkpoint"] == "step0" and d["sigma_scheme"] == "iso_0.001" and d["scorer"] == "tolerant")
    s0 = ps[(ps.checkpoint == "step0") & (ps.sigma_scheme == "iso_0.001") & (ps.perturb_seed >= 0)]
    c0 = ev_ctr.loc["step0"]
    imp0 = set(s0[(s0.acc_tolerant_A - c0.acc_tolerant_A >= 0.03 - 1e-12) &
                  (s0.acc_tolerant_B - c0.acc_tolerant_B >= 0.03 - 1e-12)].perturb_seed.astype(int))
    assert len(imp0) == d0["margins"]["pp3"]["confirmed"]["k"], (len(imp0), d0["margins"]["pp3"]["confirmed"]["k"])
    # geometry's improver set is the step-0 confirmed set at its own margin; use its null list for the split
    for ck in geo:
        nulls = set(int(s) for s in geo[ck]["cosine"]["null_seeds"])
        geo_imp = set(int(k) for k in geo[ck]["cos_by_seed"]) - nulls
    fig_cosine(geo, geo_imp)
    fig_collapse(rb, held)
    n_resc, n_wrong = fig_rescue_concentration(rb)
    fig_monitor_vs_eval(mon, ps, items)
    fig_short_mode(df)
    print(f"{len(list(FIG.glob('*.png')))} figures -> {FIG}")

if __name__ == "__main__":
    main()
