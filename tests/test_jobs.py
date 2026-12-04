"""Checkpoint labels -> model paths; seed specs."""

from __future__ import annotations

import pytest

from daa import jobs as J


def test_model_paths(cfg):
    assert J.model_path(cfg, "local", "step_025") == "work/ckpts/grpo/checkpoint-25"
    assert J.model_path(cfg, "local", "sft_epoch_2") == "work/ckpts/sft/sft_epoch_2"
    assert J.model_path(cfg, "local", "interp_0.5") == "work/models/interp_0.5"
    with pytest.raises(ValueError):
        J.model_path(cfg, "local", "bogus")
    with pytest.raises(ValueError):
        J.server_paths(cfg, "nowhere")


def test_parse_seeds():
    assert J.parse_seeds("0-3") == [0, 1, 2, 3]
    assert J.parse_seeds("0,5,9") == [0, 5, 9]
    assert J.parse_seeds("7") == [7]
