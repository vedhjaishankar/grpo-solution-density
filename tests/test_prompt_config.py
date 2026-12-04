"""Prompt freeze, render against the stored manifest, total-cap budget; config overrides."""

from __future__ import annotations

import json

import pytest

from daa import config as C
from daa import prompt as PR
from daa.data import load_thicket_countdown


def test_template_frozen(cfg):
    PR.check_frozen(cfg)
    c = C.deepcopy(cfg)
    c["prompt"]["user_template"] += " "
    with pytest.raises(ValueError):
        PR.check_frozen(c)
    c = C.deepcopy(cfg)
    c["prompt"]["system"] = "You are helpful."
    with pytest.raises(ValueError):
        PR.check_frozen(c)


def test_render_matches_stored_item0(cfg, tokenizer):
    man = C.thicket(cfg, cfg["stored_bank"]["run_dir"]) / "manifest_run.json"
    if not man.exists():
        pytest.skip("thicket-coverage stored bank not present")
    item0 = load_thicket_countdown(cfg)[0]
    assert PR.render(cfg, item0, tokenizer) == json.load(open(man))["prompt_item0"]


def test_user_text_formatting(cfg):
    t = PR.user_text(cfg, {"numbers": [44, 19, 35], "target": 98})
    assert "[44, 19, 35]" in t and "equals 98." in t


def test_completion_budget_is_total_cap(cfg):
    assert PR.completion_budget(cfg, 119) == cfg["generation"]["max_total_tokens"] - 119
    with pytest.raises(ValueError):
        PR.completion_budget(cfg, cfg["generation"]["max_total_tokens"])


def test_set_override_and_unknown_key(cfg):
    c = C.load(overrides=["grpo.max_steps=30"])
    assert c["grpo"]["max_steps"] == 30
    with pytest.raises(KeyError):
        C.load(overrides=["grpo.no_such_key=1"])
    assert C.config_hash(c) != C.config_hash(cfg)
