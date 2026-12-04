"""Evaluation on a tiny Qwen2 (transformers backend): one call per part, table schema, resume, hash checks."""

from __future__ import annotations

import pandas as pd
import pytest

from daa import evaluate as E
from daa import jobs as J
from daa import schema, splits
from daa.backends import HFBackend
from daa.io import read_parts


@pytest.fixture
def small_cfg(cfg_tmp):
    cfg_tmp["generation"]["max_total_tokens"] = 150        # short completions on CPU
    cfg_tmp["perturb"]["check_every"] = 2
    return cfg_tmp


@pytest.fixture
def items(cfg):
    ev = splits.eval_items(cfg, "eval")
    a = [it for it in ev if it["split_half"] == "A"][:2]
    b = [it for it in ev if it["split_half"] == "B"][:2]
    return a + b


def backend(cfg, model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m = AutoModelForCausalLM.from_pretrained(model_dir).eval()
    return HFBackend(cfg, m, AutoTokenizer.from_pretrained(model_dir), model_path=str(model_dir))


def table(cfg):
    df = read_parts(E.table_dir(cfg, "table", "eval"))
    return df.sort_values(["perturb_seed", "question_id"]).reset_index(drop=True)


def test_density_job_writes_valid_table(small_cfg, tiny_model_dir, items):
    be = backend(small_cfg, tiny_model_dir)
    r = J.density_job(small_cfg, be, items, "step0", "eval", [0, 1, 2], "iso", 1e-2, log=lambda *_: None)
    assert r["n_new"] == 4
    df = table(small_cfg)
    schema.validate_results(df, "eval")
    assert len(df) == 4 * len(items)
    assert set(df["sigma_scheme"]) == {"center", "iso_0.01"}
    assert (df.loc[df.perturb_seed == -1, "sigma_scheme"] == "center").all()
    p = E.part_path(small_cfg, "eval", "step0", "iso_0.01", 1)
    assert p.exists() and p.with_suffix(".completions.jsonl.gz").exists()
    assert be.sha256("model") == be.sha256("snapshot")
    again = J.density_job(small_cfg, be, items, "step0", "eval", [0, 1, 2], "iso", 1e-2, log=lambda *_: None)
    assert again["n_new"] == 0
    run = E.write_run(small_cfg, "test", "step0", be, 1.0, 4)
    schema.validate_runs(pd.read_parquet(run))


def test_resume_equals_uninterrupted(cfg, tmp_path, tiny_model_dir, items):
    from daa import config as C

    def run(root, max_parts=None, again=False):
        c = C.deepcopy(cfg)
        c["paths"]["results"] = str(root)
        c["generation"]["max_total_tokens"] = 150
        be = backend(c, tiny_model_dir)
        J.density_job(c, be, items, "step0", "eval", [0, 1, 2], "iso", 1e-2, log=lambda *_: None, max_parts=max_parts)
        if again:
            J.density_job(c, backend(c, tiny_model_dir), items, "step0", "eval", [0, 1, 2], "iso", 1e-2,
                          log=lambda *_: None)
        return table(c)

    full = run(tmp_path / "a")
    resumed = run(tmp_path / "b", max_parts=2, again=True)
    pd.testing.assert_frame_equal(full, resumed)


def test_perturbation_changes_and_center_restores(small_cfg, tiny_model_dir, items):
    be = backend(small_cfg, tiny_model_dir)
    prepared = E.prepare(small_cfg, be, items)
    c1 = E.evaluate_call(small_cfg, be, items, prepared, "step0", "eval", -1, "iso", 1e-2)
    be.perturb(0, 0.5, "iso")             # leave the engine perturbed: the center call must restore it
    E.part_path(small_cfg, "eval", "step0", "center", -1).unlink()
    c2 = E.evaluate_call(small_cfg, be, items, prepared, "step0", "eval", -1, "iso", 1e-2)
    assert c1["acc_tolerant"] == c2["acc_tolerant"]
    assert be.sha256("model") == be.sha256("snapshot")


def test_drift_is_caught(small_cfg, tiny_model_dir, items, monkeypatch):
    be = backend(small_cfg, tiny_model_dir)
    monkeypatch.setattr(be, "restore", lambda: None)            # a broken reset
    with pytest.raises(RuntimeError, match="pristine"):
        J.density_job(small_cfg, be, items, "step0", "eval", [0, 1], "iso", 1e-2, log=lambda *_: None)


def test_batch_invariant_is_asserted(small_cfg, tiny_model_dir, items):
    small_cfg["vllm"]["batch_invariant"] = False
    be = backend(small_cfg, tiny_model_dir)
    with pytest.raises(RuntimeError, match="batch-invariant"):
        E.evaluate_call(small_cfg, be, items, E.prepare(small_cfg, be, items), "step0", "eval", -1, None, 0.0)
    small_cfg["vllm"]["batch_invariant"] = True
    be.batch_invariant = False
    with pytest.raises(RuntimeError, match="batch-invariant"):
        E.evaluate_call(small_cfg, be, items, E.prepare(small_cfg, be, items), "step0", "eval", -1, None, 0.0)


@pytest.mark.parametrize("eval_set", ["eval", "pool"])
def test_sample_call_schema(small_cfg, tiny_model_dir, items, eval_set):
    """pool is what stage sft samples for SFT data (a missing 'pool' entry once raised KeyError after sampling)."""
    if eval_set == "pool":
        items = [{**it, "split_half": "P"} for it in items]     # as scripts/sample_eval.py labels pool items
    be = backend(small_cfg, tiny_model_dir)
    r = E.sample_call(small_cfg, be, items, E.prepare(small_cfg, be, items), "step0", eval_set, 2, 1.0, 1.0, "t")
    df = pd.read_parquet(r["path"])
    schema.validate_samples(df, eval_set)
    assert len(df) == 2 * len(items) and df["sample_seed"].nunique() == len(df)


def test_schema_rejects_bad_rows():
    good = pd.DataFrame([{"checkpoint": "step0", "perturb_seed": -1, "sigma_scheme": "center", "question_id": "tz:1",
                          "split_half": "A", "correct_strict": True, "correct_tolerant": True, "parse_ok": True,
                          "truncated": False, "n_tokens": 10}])
    schema.validate_results(good, "eval")
    for col, val in (("split_half", "M"), ("sigma_scheme", "iso"), ("perturb_seed", -2)):
        bad = good.copy()
        bad[col] = val
        with pytest.raises(ValueError):
            schema.validate_results(bad, "eval")
