"""SFT control (spec section 6): match GRPO's monitor accuracy with supervised fine-tuning on its own successes.

1. ``build_data``: 4 responses per pool item sampled from theta_final at T = 1.0 (``evaluate.sample_call``, run by
   run_pipeline.sh stage sft on GPU), keep the STRICT-correct ones -> prompt-completion rows (the frozen rendered prompt and
   the completion text; TRL appends the EOS token).
2. ``train``: full-parameter SFT from theta_0 with TRL's SFTTrainer, loss on the completion only, ``sft.*``
   (lr, epochs CONFIG), a checkpoint each epoch.
3. ``pick_matched``: the epoch whose monitor-slice greedy accuracy (TOLERANT, from the monitor table) is closest
   to theta_final's; ties go to the earlier epoch.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from daa import prompt as PR


def build_data(cfg: dict, completions_path: Path, scored: "pd.DataFrame", items_by_id: dict, tokenizer):
    """SFT rows from one sampled-pool part: keep completions with correct_strict."""
    import pandas as pd

    keep = set(zip(scored.loc[scored["correct_strict"], "question_id"],
                   scored.loc[scored["correct_strict"], "sample_idx"]))
    rows = []
    with gzip.open(completions_path, "rt") as fh:
        texts = [json.loads(line) for line in fh]
    by_q: dict = {}
    for r in texts:
        k = by_q.setdefault(r["question_id"], 0)
        by_q[r["question_id"]] = k + 1
        if (r["question_id"], k) in keep:
            it = items_by_id[r["question_id"]]
            rows.append({"prompt": PR.render(cfg, it, tokenizer), "completion": r["text"],
                         "question_id": r["question_id"], "sample_idx": k})
    return pd.DataFrame(rows)


def train(cfg: dict, model_path: str, data, out_dir: str | Path, cpu: bool = False, max_steps: int | None = None) -> Path:
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    s = cfg["sft"]
    out_dir = Path(out_dir)
    tok = AutoTokenizer.from_pretrained(model_path)
    ds = Dataset.from_pandas(data[["prompt", "completion"]].reset_index(drop=True))
    kw = dict(output_dir=str(out_dir), learning_rate=float(s["learning_rate"]), num_train_epochs=float(s["epochs"]),
              per_device_train_batch_size=int(s["per_device_train_batch_size"]),
              gradient_accumulation_steps=int(s["gradient_accumulation_steps"]), save_strategy="epoch",
              save_only_model=True, save_total_limit=None, logging_steps=1, seed=int(s["seed"]),
              data_seed=int(s["seed"]), completion_only_loss=True,
              max_length=int(cfg["generation"]["max_total_tokens"]), report_to="none", bf16=not cpu, use_cpu=cpu,
              model_init_kwargs={"dtype": getattr(torch, cfg["grpo"]["policy_dtype"])})
    if max_steps is not None:
        kw["max_steps"] = int(max_steps)
        kw["save_strategy"] = "steps"
        kw["save_steps"] = int(max_steps)
    trainer = SFTTrainer(model=model_path, args=SFTConfig(**kw), train_dataset=ds, processing_class=tok)
    trainer.train()
    return out_dir


def pick_matched(monitor_acc: dict[str, float], target: float) -> str:
    """The checkpoint label whose accuracy is closest to ``target``; ties to the first in the given order."""
    if not monitor_acc:
        raise ValueError("No SFT checkpoints with monitor accuracy.")
    return min(monitor_acc, key=lambda k: (abs(monitor_acc[k] - target), list(monitor_acc).index(k)))
