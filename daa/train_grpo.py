"""GRPO on Countdown with TRL (README: why TRL), full-parameter, from theta_0 = Qwen2.5-3B-Instruct.

* Prompts: the frozen paper prompt rendered by ``daa.prompt.render`` and passed to TRL as a plain string, so
  rollouts see exactly the evaluation prompt (TRL 1.17 tokenizes a string prompt as
  ``processing_class(text=prompts)``, which for Qwen adds no special tokens; ``tests/test_train_grpo.py`` records
  the ids TRL generates from during a run and checks they equal ``daa.prompt.token_ids``).
* Data: the fixed pool; TRL's sampler draws prompts without replacement within an epoch (about 5 epochs).
* Reward: STRICT, binary (``daa.scoring.reward_strict``), wrapped by ``RewardLogger``, which also writes
    - per step (``step_rewards.jsonl``): mean reward, ACR (share of groups all-correct or all-wrong), n groups;
    - per train-probe appearance (``probe_appearances.jsonl``): step, question_id, n_correct of G, collapsed.
  TRL's own per-step metrics (entropy, mean completion length, clipped ratio = truncation, KL, ...) go to
  ``trl_log.jsonl``; ``‖theta_t - theta_0‖_2`` at every save to ``norms.jsonl`` (from the frozen reference model).
  ``finalize_logs`` writes the parquet tables.
* Zero-variance groups: TRL computes advantages as (r - group mean) / (group std + 1e-4), so a collapsed group
  has advantage exactly 0 and nothing is NaN (``check_advantages`` re-checks the logged loss is finite).
* Monitor-slice greedy accuracy every 25 steps is measured from the saved checkpoints by
  ``scripts/monitor_eval.py`` (batch-invariant vLLM, like every evaluation), not inside the training process.
* Rollout cap (``grpo.cap_mode``): see configs/base.yaml.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from daa import prompt as PR
from daa.io import append_jsonl, read_jsonl, write_parquet_atomic
from daa.scoring import reward_strict


def ckpt_label(step: int) -> str:
    return "step0" if step == 0 else f"step_{step:03d}"


def label_step(label: str) -> int:
    return 0 if label == "step0" else int(label.split("_")[1])


class RewardLogger:
    """Reward function for TRL: base reward per completion, plus the group logs."""

    def __init__(self, log_dir: Path, G: int, probe_ids: set[str], base=None):
        self.__name__ = "strict"
        self.log_dir, self.G, self.probe = Path(log_dir), int(G), set(probe_ids)
        self.base = base or (lambda c, numbers, target: reward_strict(c, numbers, target))

    def __call__(self, prompts, completions, question_id, numbers, target, trainer_state=None, **kw):
        if len(completions) % self.G:
            raise ValueError(f"{len(completions)} completions is not a multiple of G={self.G}")
        rewards = [float(self.base(c, n, t)) for c, n, t in zip(completions, numbers, target)]
        step = (trainer_state.global_step if trainer_state is not None else -1) + 1
        groups = []
        for g in range(0, len(rewards), self.G):
            qs = set(question_id[g:g + self.G])
            if len(qs) != 1:
                raise ValueError(f"A group mixes prompts: {sorted(qs)[:3]} (TRL's sampler repeats each prompt G times)")
            k = int(sum(r > 0.5 for r in rewards[g:g + self.G]))
            groups.append((question_id[g], k, k in (0, self.G)))
        for q, k, col in groups:
            if q in self.probe:
                append_jsonl(self.log_dir / "probe_appearances.jsonl",
                             {"step": step, "question_id": q, "n_correct": k, "G": self.G, "collapsed": col})
        append_jsonl(self.log_dir / "step_rewards.jsonl",
                     {"step": step, "mean_reward": sum(rewards) / len(rewards), "n_groups": len(groups),
                      "acr": sum(c for _, _, c in groups) / len(groups)})
        return rewards


def completion_cap(cfg: dict, prompt_lengths: list[int]) -> tuple[int, int | None]:
    """(max_completion_length, vllm_max_model_length) for ``grpo.cap_mode``."""
    total = int(cfg["generation"]["max_total_tokens"])
    mode = cfg["grpo"]["cap_mode"]
    if mode == "total":
        return total - min(prompt_lengths), total
    if mode == "uniform":
        return total - max(prompt_lengths), total
    raise ValueError(f"Unknown grpo.cap_mode {mode!r}")


def build_dataset(cfg: dict, tokenizer, items: list[dict]):
    from datasets import Dataset

    rows = [{"prompt": PR.render(cfg, it, tokenizer), "question_id": it["question_id"],
             "numbers": list(it["numbers"]), "target": it["target"]} for it in items]
    lengths = [len(PR.token_ids(tokenizer, r["prompt"])) for r in rows]
    return Dataset.from_list(rows), lengths


def make_callbacks(log_dir: Path):
    from transformers import TrainerCallback

    class TRLLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                append_jsonl(log_dir / "trl_log.jsonl", {"step": state.global_step, **logs})
                loss = logs.get("loss")
                if loss is not None and not math.isfinite(float(loss)):
                    raise FloatingPointError(f"non-finite loss {loss} at step {state.global_step}")

    class NormLog(TrainerCallback):
        def __init__(self):
            self.ref = None

        def on_save(self, args, state, control, model=None, **kw):
            import torch

            if self.ref is None or model is None:
                return
            with torch.no_grad():
                ref = dict(self.ref.named_parameters())
                sq = sum(float((p.detach().double() - ref[n].detach().double().to(p.device)).pow(2).sum())
                         for n, p in model.named_parameters() if n in ref)
            append_jsonl(log_dir / "norms.jsonl", {"step": state.global_step, "norm": math.sqrt(sq)})

    return TRLLog(), NormLog()


def grpo_args(cfg: dict, out_dir: Path, max_completion_length: int, vllm_max_len: int | None, use_vllm: bool,
              cpu: bool = False):
    import torch
    from trl import GRPOConfig

    g = cfg["grpo"]
    per_step = int(g["prompts_per_step"]) * int(g["G"])
    if per_step % int(g["per_device_train_batch_size"]):
        raise ValueError("prompts_per_step * G must be a multiple of per_device_train_batch_size")
    kw = dict(output_dir=str(out_dir), max_steps=int(g["max_steps"]), save_strategy="steps",
              save_steps=int(g["save_every"]), save_total_limit=None, save_only_model=True, logging_steps=1,
              learning_rate=float(g["learning_rate"]), lr_scheduler_type=g["lr_scheduler_type"],
              warmup_steps=int(g["warmup_steps"]), per_device_train_batch_size=int(g["per_device_train_batch_size"]),
              gradient_accumulation_steps=per_step // int(g["per_device_train_batch_size"]),
              num_generations=int(g["G"]), temperature=float(g["temperature"]), top_p=float(g["top_p"]),
              top_k=int(cfg["generation"]["top_k"]), repetition_penalty=float(cfg["generation"]["repetition_penalty"]),
              beta=float(g["kl_coef"]), loss_type=g["loss_type"], scale_rewards=g["scale_rewards"],
              max_completion_length=int(max_completion_length), seed=int(g["seed"]), data_seed=int(g["seed"]),
              shuffle_dataset=True, remove_unused_columns=False, report_to="none",
              gradient_checkpointing=bool(g["gradient_checkpointing"]) and not cpu,
              model_init_kwargs={"dtype": getattr(torch, g["policy_dtype"])},
              bf16=not cpu, use_cpu=cpu, use_vllm=use_vllm)
    if use_vllm:
        kw.update(vllm_mode=g["vllm_mode"], vllm_gpu_memory_utilization=float(g["vllm_gpu_memory_utilization"]),
                  vllm_importance_sampling_correction=bool(g["vllm_importance_sampling_correction"]))
        if vllm_max_len:
            kw["vllm_max_model_length"] = int(vllm_max_len)
    return GRPOConfig(**kw)


def train(cfg: dict, model_path: str, out_dir: str | Path, items: list[dict], probe_ids: set[str],
          use_vllm: bool = True, cpu: bool = False, base_reward=None) -> Path:
    from transformers import AutoTokenizer
    from trl import GRPOTrainer

    if os.environ.get("VLLM_BATCH_INVARIANT") not in (None, "", "0"):
        raise RuntimeError("Unset VLLM_BATCH_INVARIANT for training (batch-invariant mode is for evaluations).")
    PR.check_frozen(cfg)
    out_dir = Path(out_dir)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    ds, lengths = build_dataset(cfg, tok, items)
    mcl, vlen = completion_cap(cfg, lengths)
    args = grpo_args(cfg, out_dir, mcl, vlen, use_vllm, cpu)
    (log_dir / "setup.json").write_text(json.dumps({
        "model": model_path, "n_pool": len(items), "n_probe": len(probe_ids), "prompt_tokens_min": min(lengths),
        "prompt_tokens_max": max(lengths), "max_completion_length": mcl, "vllm_max_model_length": vlen,
        "gradient_accumulation_steps": args.gradient_accumulation_steps, "cap_mode": cfg["grpo"]["cap_mode"]}, indent=1))
    reward = RewardLogger(log_dir, cfg["grpo"]["G"], probe_ids, base_reward)
    trl_log, norm_log = make_callbacks(log_dir)
    trainer = GRPOTrainer(model=model_path, reward_funcs=[reward], args=args, train_dataset=ds,
                          processing_class=tok, callbacks=[trl_log, norm_log])
    norm_log.ref = getattr(trainer, "ref_model", None)
    resume = any(out_dir.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if resume and not args.save_only_model else None)
    finalize_logs(log_dir)
    return out_dir


def finalize_logs(log_dir: Path) -> dict:
    """JSONL logs -> parquet: train_steps (our rewards + TRL metrics, one row per step), probe_appearances, norms."""
    import pandas as pd

    log_dir = Path(log_dir)
    out = {}
    rew = pd.DataFrame(list(read_jsonl(log_dir / "step_rewards.jsonl"))) if (log_dir / "step_rewards.jsonl").exists() else pd.DataFrame()
    trl = pd.DataFrame(list(read_jsonl(log_dir / "trl_log.jsonl"))) if (log_dir / "trl_log.jsonl").exists() else pd.DataFrame()
    if not rew.empty:
        rew = rew.drop_duplicates("step", keep="last")
        steps = rew
        if not trl.empty:
            keep = {"entropy": "entropy", "completions/mean_length": "mean_response_length",
                    "completions/clipped_ratio": "truncation_rate", "kl": "kl", "loss": "loss",
                    "frac_reward_zero_std": "trl_frac_reward_zero_std", "learning_rate": "learning_rate"}
            t = trl[["step"] + [k for k in keep if k in trl.columns]].rename(columns=keep)
            t = t.dropna(subset=[c for c in t.columns if c != "step"], how="all").drop_duplicates("step", keep="last")
            steps = rew.merge(t, on="step", how="left")
        write_parquet_atomic(steps, log_dir / "train_steps.parquet")
        out["train_steps"] = len(steps)
    for name in ("probe_appearances", "norms"):
        p = log_dir / f"{name}.jsonl"
        if p.exists():
            df = pd.DataFrame(list(read_jsonl(p)))
            write_parquet_atomic(df, log_dir / f"{name}.parquet")
            out[name] = len(df)
    return out
