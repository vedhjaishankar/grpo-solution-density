"""Collapse labels and rescue / break rates (spec section 6).

* Train-probe labels, from the GRPO per-prompt log (``probe_appearances``: one row per appearance of a
  train-probe item, with ``n_correct`` of G and ``collapsed`` = all-correct or all-wrong): the number of
  appearances in a NON-collapsed group, binned by ``collapse.probe_bins`` (never / 1-2 / >=3).
* Held-out labels, from G samples at temperature T from theta_0 on the eval set (the samples table):
  all-correct / all-wrong / mixed.
* Per question and checkpoint (results table): rescue rate = share of perturbations that get the item right
  when the center gets it wrong; break rate = share that get it wrong when the center gets it right. A
  question has one of the two, by its center's verdict.
"""

from __future__ import annotations

import pandas as pd


def bin_label(n: int, bins) -> str:
    for lo, hi, name in bins:
        if n >= lo and (hi is None or n <= hi):
            return name
    raise ValueError(f"No bin for {n}")


def probe_labels(log: pd.DataFrame, probe_ids: list[str], bins) -> pd.DataFrame:
    """One row per train-probe item: appearances, non-collapsed appearances, label."""
    log = log[log["question_id"].isin(probe_ids)]
    g = log.groupby("question_id")
    out = pd.DataFrame({"question_id": probe_ids})
    out["n_appearances"] = out["question_id"].map(g.size()).fillna(0).astype(int)
    out["n_noncollapsed"] = out["question_id"].map(g["collapsed"].apply(lambda c: int((~c.astype(bool)).sum()))) \
        .fillna(0).astype(int)
    out["label"] = out["n_noncollapsed"].map(lambda n: bin_label(int(n), bins))
    return out


def heldout_labels(samples: pd.DataFrame, scorer: str, G: int) -> pd.DataFrame:
    col = f"correct_{scorer}"
    g = samples.groupby("question_id")[col]
    n = g.size()
    if (n != G).any():
        raise ValueError(f"questions without exactly {G} samples: {list(n[n != G].index)[:5]}")
    k = g.sum().astype(int)
    lab = k.map(lambda x: "all_correct" if x == G else ("all_wrong" if x == 0 else "mixed"))
    return pd.DataFrame({"question_id": k.index, "n_correct": k.values, "label": lab.values, "scorer": scorer})


def rescue_break(results: pd.DataFrame, checkpoint: str, scheme: str, scorer: str) -> pd.DataFrame:
    col = f"correct_{scorer}"
    d = results[results["checkpoint"] == checkpoint]
    center = d[d["perturb_seed"] == -1].set_index("question_id")[col]
    pert = d[(d["sigma_scheme"] == scheme) & (d["perturb_seed"] >= 0)]
    share = pert.groupby("question_id")[col].mean()
    n = pert.groupby("question_id")[col].size()
    out = pd.DataFrame({"question_id": center.index, "center_correct": center.values.astype(bool)})
    out["n_perturbations"] = out["question_id"].map(n).fillna(0).astype(int)
    s = out["question_id"].map(share)
    out["rescue_rate"] = s.where(~out["center_correct"])
    out["break_rate"] = (1 - s).where(out["center_correct"])
    out["checkpoint"], out["sigma_scheme"], out["scorer"] = checkpoint, scheme, scorer
    return out
