"""GRPO: reward wrapper and logs by hand; a 5-step CPU smoke run on a tiny Qwen2 (TRL, no vLLM)."""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from daa import config as C
from daa import prompt as PR
from daa import splits
from daa import train_grpo as TG
from daa.io import read_jsonl


class State:
    def __init__(self, step):
        self.global_step = step


def test_reward_logger_groups_and_probe(tmp_path):
    rl = TG.RewardLogger(tmp_path, 2, {"q1"})
    ok, bad = "<answer> 44 + 19 + 35 </answer>", "<answer> 1 </answer>"
    n, t = [44, 19, 35], 98
    r = rl(prompts=["p"] * 4, completions=[ok, ok, ok, bad], question_id=["q1", "q1", "q2", "q2"],
           numbers=[n] * 4, target=[t] * 4, trainer_state=State(4))
    assert r == [1.0, 1.0, 1.0, 0.0]
    probe = list(read_jsonl(tmp_path / "probe_appearances.jsonl"))
    assert probe == [{"step": 5, "question_id": "q1", "n_correct": 2, "G": 2, "collapsed": True}]
    step = list(read_jsonl(tmp_path / "step_rewards.jsonl"))[0]
    assert step["acr"] == 0.5 and step["mean_reward"] == 0.75 and step["n_groups"] == 2
    with pytest.raises(ValueError, match="mixes prompts"):
        rl(prompts=["p"] * 2, completions=[ok, ok], question_id=["q1", "q2"], numbers=[n] * 2, target=[t] * 2)
    with pytest.raises(ValueError, match="multiple of G"):
        rl(prompts=["p"] * 3, completions=[ok] * 3, question_id=["q1"] * 3, numbers=[n] * 3, target=[t] * 3)


def test_completion_cap(cfg):
    c = C.deepcopy(cfg)
    assert TG.completion_cap(c, [100, 130]) == (cfg["generation"]["max_total_tokens"] - 100,
                                                 cfg["generation"]["max_total_tokens"])
    c["grpo"]["cap_mode"] = "uniform"
    assert TG.completion_cap(c, [100, 130])[0] == cfg["generation"]["max_total_tokens"] - 130


def test_grad_accumulation_from_config(cfg, tmp_path):
    a = TG.grpo_args(cfg, tmp_path, 900, 1024, use_vllm=False, cpu=True)
    g = cfg["grpo"]
    assert a.gradient_accumulation_steps * a.per_device_train_batch_size == g["prompts_per_step"] * g["G"]
    assert a.num_generations == g["G"] and a.beta == g["kl_coef"] and a.learning_rate == g["learning_rate"]
    assert a.top_k == 0 or a.top_k is None


@pytest.mark.slow
def test_grpo_smoke(cfg_tmp, tmp_path, tiny_model_dir, monkeypatch):
    from trl import GRPOTrainer

    c = cfg_tmp
    c["generation"]["max_total_tokens"] = 160
    c["grpo"].update({"G": 2, "prompts_per_step": 2, "per_device_train_batch_size": 2, "max_steps": 5,
                      "save_every": 5, "warmup_steps": 1, "gradient_checkpointing": False})
    items = splits.eval_items(c, "pool")[:6]
    probe = {items[0]["question_id"], items[1]["question_id"]}
    seen = []
    orig = GRPOTrainer._tokenize_prompts

    def spy(self, prompts):
        ids, *rest = orig(self, prompts)
        seen.extend(zip(prompts, [list(x) for x in ids]))
        return (ids, *rest)

    monkeypatch.setattr(GRPOTrainer, "_tokenize_prompts", spy)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    out = TG.train(c, str(tiny_model_dir), tmp_path / "grpo", items, probe, use_vllm=False, cpu=True,
                   base_reward=lambda comp, n, t: float(len(comp) % 2))
    logs = out / "logs"
    steps = pd.read_parquet(logs / "train_steps.parquet")
    assert list(steps["step"]) == [1, 2, 3, 4, 5]
    assert steps["mean_reward"].between(0, 1).all() and steps["acr"].between(0, 1).all()
    trl = [r for r in read_jsonl(logs / "trl_log.jsonl") if "loss" in r]
    assert trl and all(math.isfinite(r["loss"]) for r in trl)
    assert (out / "checkpoint-5" / "model.safetensors").exists()
    assert json.load(open(logs / "setup.json"))["cap_mode"] == "total"
    norms = pd.read_parquet(logs / "norms.parquet")          # ||theta_t - theta_0|| at each save, vs the ref model
    assert list(norms["step"]) == [5] and 0 < norms["norm"].iloc[0] < 1
    if (logs / "probe_appearances.jsonl").exists():
        assert {r["question_id"] for r in read_jsonl(logs / "probe_appearances.jsonl")} <= probe
    # the ids TRL generated from are exactly the evaluation prompt's ids
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    rendered = {PR.render(c, it, tok): it for it in items}
    assert seen and all(p in rendered and ids == PR.token_ids(tok, p) for p, ids in seen)


def test_train_refuses_batch_invariant(cfg_tmp, tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with pytest.raises(RuntimeError, match="VLLM_BATCH_INVARIANT"):
        TG.train(cfg_tmp, "unused", tmp_path, [], set(), use_vllm=False, cpu=True)
