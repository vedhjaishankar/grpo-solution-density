"""SFT control: data from STRICT-correct samples, a 2-step CPU smoke run, the matched-epoch pick."""

from __future__ import annotations

import gzip
import json

import pandas as pd
import pytest

from daa import prompt as PR
from daa import train_sft as S


def test_build_data_keeps_strict_correct(cfg, tokenizer, tmp_path):
    items = {"q1": {"question_id": "q1", "numbers": [44, 19, 35], "target": 98},
             "q2": {"question_id": "q2", "numbers": [1, 2, 3], "target": 6}}
    texts = [("q1", "<answer> 44 + 19 + 35 </answer>"), ("q1", "<answer> 1 </answer>"),
             ("q2", "<answer> 1 + 2 + 3 </answer>"), ("q2", "<answer>1*2*3</answer>")]
    path = tmp_path / "c.jsonl.gz"
    with gzip.open(path, "wt") as fh:
        for q, t in texts:
            fh.write(json.dumps({"question_id": q, "text": t}) + "\n")
    from daa.scoring import strict

    scored = pd.DataFrame([{"question_id": q, "sample_idx": i % 2, "correct_strict": strict(t, items[q]["numbers"],
                                                                                              items[q]["target"])}
                           for i, (q, t) in enumerate(texts)])
    df = S.build_data(cfg, path, scored, items, tokenizer)
    assert list(zip(df["question_id"], df["sample_idx"])) == [("q1", 0), ("q2", 0), ("q2", 1)]
    assert df["prompt"].iloc[0] == PR.render(cfg, items["q1"], tokenizer)


def test_pick_matched():
    assert S.pick_matched({"sft_epoch_1": 0.20, "sft_epoch_2": 0.31, "sft_epoch_3": 0.29}, 0.30) == "sft_epoch_2"
    assert S.pick_matched({"sft_epoch_1": 0.28, "sft_epoch_2": 0.32}, 0.30) == "sft_epoch_1"     # tie -> earlier
    with pytest.raises(ValueError):
        S.pick_matched({}, 0.3)


@pytest.mark.slow
def test_sft_smoke(cfg_tmp, tiny_model_dir, tmp_path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    it = {"numbers": [44, 19, 35], "target": 98}
    data = pd.DataFrame([{"prompt": PR.render(cfg_tmp, it, tok), "completion": "<answer> 44 + 19 + 35 </answer>"}] * 4)
    cfg_tmp["sft"].update({"per_device_train_batch_size": 2, "gradient_accumulation_steps": 1})
    out = S.train(cfg_tmp, str(tiny_model_dir), data, tmp_path / "sft", cpu=True, max_steps=2)
    assert (out / "checkpoint-2" / "model.safetensors").exists()
