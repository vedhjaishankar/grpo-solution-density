"""Collapse labels and rescue / break rates, by hand."""

from __future__ import annotations

import pandas as pd
import pytest

from daa import collapse as CL

BINS = [[0, 0, "never"], [1, 2, "1-2"], [3, None, ">=3"]]


def test_probe_labels():
    log = pd.DataFrame([
        {"step": 1, "question_id": "a", "n_correct": 0, "G": 8, "collapsed": True},
        {"step": 2, "question_id": "a", "n_correct": 3, "G": 8, "collapsed": False},
        {"step": 1, "question_id": "b", "n_correct": 8, "G": 8, "collapsed": True},
        *[{"step": s, "question_id": "c", "n_correct": 4, "G": 8, "collapsed": False} for s in range(3)],
        {"step": 1, "question_id": "x", "n_correct": 4, "G": 8, "collapsed": False},     # not a probe item
    ])
    out = CL.probe_labels(log, ["a", "b", "c", "d"], BINS).set_index("question_id")
    assert out.loc["a", "label"] == "1-2" and out.loc["a", "n_appearances"] == 2
    assert out.loc["b", "label"] == "never" and out.loc["d", "label"] == "never" and out.loc["d", "n_appearances"] == 0
    assert out.loc["c", "label"] == ">=3" and "x" not in out.index


def test_heldout_labels():
    rows = [{"question_id": q, "correct_strict": v} for q, vals in
            (("a", [1] * 8), ("b", [0] * 8), ("c", [1] + [0] * 7)) for v in vals]
    out = CL.heldout_labels(pd.DataFrame(rows).astype({"correct_strict": bool}), "strict", 8).set_index("question_id")
    assert list(out["label"]) == ["all_correct", "all_wrong", "mixed"]
    with pytest.raises(ValueError):
        CL.heldout_labels(pd.DataFrame(rows[:-1]), "strict", 8)


def test_rescue_break():
    rows = []
    for q, center, pert in (("a", False, [1, 0, 0, 1]), ("b", True, [1, 1, 0, 1])):
        rows.append({"checkpoint": "step0", "perturb_seed": -1, "sigma_scheme": "center", "question_id": q,
                     "correct_tolerant": center})
        rows += [{"checkpoint": "step0", "perturb_seed": s, "sigma_scheme": "iso_0.001", "question_id": q,
                  "correct_tolerant": bool(v)} for s, v in enumerate(pert)]
    out = CL.rescue_break(pd.DataFrame(rows), "step0", "iso_0.001", "tolerant").set_index("question_id")
    assert out.loc["a", "rescue_rate"] == 0.5 and pd.isna(out.loc["a", "break_rate"])
    assert out.loc["b", "break_rate"] == 0.25 and pd.isna(out.loc["b", "rescue_rate"])
    assert (out["n_perturbations"] == 4).all()
