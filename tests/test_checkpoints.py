"""Checkpoint choice from monitor accuracy."""

from __future__ import annotations

import pytest

from daa.analysis.checkpoints import choose
from daa.train_grpo import ckpt_label, label_step


def test_choose_first_crossings():
    acc = {0: 0.10, 25: 0.12, 50: 0.16, 75: 0.15, 100: 0.21, 125: 0.30}
    r = choose(acc, 0.25, 0.5)        # gain .20: early >= .15 -> 50; middle >= .20 -> 100
    assert r["ok"] and r["early"]["step"] == 50 and r["middle"]["step"] == 100 and r["final"]["step"] == 125


def test_choose_no_gain():
    r = choose({0: 0.2, 25: 0.25, 50: 0.19}, 0.25, 0.5)
    assert not r["ok"] and "gain" in r["reason"]


def test_labels_round_trip():
    assert ckpt_label(0) == "step0" and ckpt_label(25) == "step_025" and ckpt_label(400) == "step_400"
    assert label_step("step_025") == 25 and label_step("step0") == 0


def test_choose_refuses_a_missing_step():
    """A checkpoint deleted (e.g. exported off the server) before its monitor row exists must not drop out silently."""
    acc = {0: 0.1, 25: 0.2, 75: 0.3}
    with pytest.raises(ValueError, match=r"missing \[50\]"):
        choose(acc, 0.25, 0.5, expected_steps=[0, 25, 50, 75])
    assert choose({**acc, 50: 0.25}, 0.25, 0.5, expected_steps=[0, 25, 50, 75])["ok"]
