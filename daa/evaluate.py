"""Per-question evaluation: one fixed call over the whole split, greedy, batch-invariant; rows to the tables.

For each (checkpoint, sigma_scheme, perturb_seed) the backend answers every item of the split in ONE generate
call, in the frozen order (the call composition is part of the result: batch composition changes greedy text,
so a call is never split or reordered; ``call_hash`` records the order). Each call is one parquet part plus a
gzip JSONL of its completions (for rescoring), both written atomically, so a killed job resumes by skipping
finished parts. Every evaluation asserts batch-invariant mode.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import subprocess
import time
import uuid
from pathlib import Path

from daa import prompt as PR
from daa import schema
from daa.config import config_hash, git_commit, resolve
from daa.io import write_parquet_atomic
from daa.perturb import sigma_scheme_label
from daa.scoring import score


def table_dir(cfg: dict, kind: str, eval_set: str) -> Path:
    return resolve(cfg, cfg["paths"]["results"]) / kind / eval_set


def part_path(cfg: dict, eval_set: str, checkpoint: str, scheme: str, seed: int) -> Path:
    s = "center" if seed == schema.CENTER else f"seed{seed:04d}"
    return table_dir(cfg, "table", eval_set) / checkpoint / scheme / f"{s}.parquet"


def call_hash(items: list[dict]) -> str:
    return hashlib.sha256("\n".join(it["question_id"] for it in items).encode()).hexdigest()[:16]


def assert_batch_invariant(cfg: dict, backend) -> None:
    if not cfg["vllm"]["batch_invariant"] or not getattr(backend, "batch_invariant", False):
        raise RuntimeError("Evaluation requires batch-invariant mode (vllm.batch_invariant and the backend).")


def prepare(cfg: dict, backend, items: list[dict]) -> tuple[list[list[int]], list[int]]:
    PR.check_frozen(cfg)
    ids = [PR.token_ids(backend.tokenizer, PR.render(cfg, it, backend.tokenizer)) for it in items]
    return ids, [PR.completion_budget(cfg, len(x)) for x in ids]


def rows_for(items, outs, checkpoint: str, scheme: str, seed: int) -> list[dict]:
    rows = []
    for it, o in zip(items, outs):
        sc = score(o["text"], o["finish_reason"], it["numbers"], it["target"])
        rows.append({"checkpoint": checkpoint, "perturb_seed": int(seed), "sigma_scheme": scheme,
                     "question_id": it["question_id"], "split_half": it["split_half"], **sc,
                     "n_tokens": int(o["n_tokens"])})
    return rows


def _write_completions(path: Path, items, outs, meta: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt") as fh:
        for it, o in zip(items, outs):
            fh.write(json.dumps({**meta, "question_id": it["question_id"], **o}) + "\n")
    os.replace(tmp, path)


def evaluate_call(cfg: dict, backend, items: list[dict], prepared, checkpoint: str, eval_set: str,
                  seed: int, scheme: str | None, sigma: float) -> dict:
    """One evaluation: perturb (or restore for the center), generate in one call, score, write. Skips if done."""
    import pandas as pd

    label = "center" if seed == schema.CENTER else sigma_scheme_label(scheme, sigma)
    out = part_path(cfg, eval_set, checkpoint, label, seed)
    if out.exists():
        return {"skipped": True, "path": str(out)}
    assert_batch_invariant(cfg, backend)
    t0 = time.time()
    if seed == schema.CENTER:
        if backend.setup:            # a perturbation engine: make sure it holds the center
            backend.restore()
    else:
        if not backend.setup:
            raise RuntimeError("This backend was built without the perturbation engine.")
        backend.perturb(seed, sigma, scheme)
        if backend.unchanged():
            raise RuntimeError(f"seed {seed}: sampled tensors unchanged by the perturbation")
    t1 = time.time()
    ids, budgets = prepared
    outs = backend.generate(ids, budgets)
    gen_s = time.time() - t1
    rows = rows_for(items, outs, checkpoint, label, seed)
    df = pd.DataFrame(rows)
    schema.validate_results(df, eval_set)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_completions(out.with_suffix(".completions.jsonl.gz"), items, outs,
                       {"checkpoint": checkpoint, "perturb_seed": seed, "sigma_scheme": label})
    write_parquet_atomic(df, out)
    return {"skipped": False, "path": str(out), "perturb_s": t1 - t0, "generate_s": gen_s,
            "n": len(rows), "acc_tolerant": float(df["correct_tolerant"].mean()),
            "acc_strict": float(df["correct_strict"].mean()), "call_hash": call_hash(items)}


def gpu_model() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i",
                               os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                              capture_output=True, text=True, timeout=30).stdout.strip() or "none"
    except (OSError, subprocess.SubprocessError):
        return "none"


def server_name(cfg: dict) -> str:
    host = platform.node()
    return next((k for k, v in cfg["servers"].items() if v["host_substring"] in host), host)


def write_run(cfg: dict, job: str, checkpoint: str, backend, wall_s: float, n_parts: int, extra: dict | None = None) -> Path:
    import pandas as pd

    model_path, weights_sha = getattr(backend, "model_path", None), getattr(backend, "weights_sha256", None)
    if not model_path or not weights_sha:
        raise ValueError(f"{job}: the backend has no model_path / weights_sha256; every run records which weights ran.")
    g = git_commit()
    run_id = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    row = {"run_id": run_id, "job": job, "config_hash": config_hash(cfg), "repo_commit": g["commit"] or "none",
           "repo_dirty": bool(g["dirty"]), "model_path": str(model_path), "weights_sha256": str(weights_sha),
           "vllm_version": getattr(backend, "version", "none"),
           "gpu_model": gpu_model(), "server": server_name(cfg), "wall_s": float(wall_s), "checkpoint": checkpoint,
           "n_parts": int(n_parts), "extra_json": json.dumps(extra or {}, default=str)}
    df = pd.DataFrame([row])
    schema.validate_runs(df)
    path = resolve(cfg, cfg["paths"]["results"]) / "runs" / f"{run_id}.parquet"
    write_parquet_atomic(df, path)
    return path


def sample_call(cfg: dict, backend, items: list[dict], prepared, checkpoint: str, eval_set: str, n_samples: int,
                temperature: float, top_p: float, tag: str) -> dict:
    """Sampled evaluation (center weights): n_samples per item, one call, a seed per (item, sample)."""
    import pandas as pd

    from daa.perturb import tensor_seed

    out = table_dir(cfg, "samples", eval_set) / checkpoint / f"{tag}.parquet"
    if out.exists():
        return {"skipped": True, "path": str(out)}
    assert_batch_invariant(cfg, backend)
    if backend.setup:
        backend.restore()
    ids, budgets = prepared
    root = cfg["evaluate"]["sample_seed_root"]
    reqs = [(i, k) for i in range(len(items)) for k in range(n_samples)]
    seeds = [tensor_seed(str(root), k, f"{tag}|{items[i]['question_id']}") % (2**63 - 1) for i, k in reqs]
    t0 = time.time()
    outs = backend.generate([ids[i] for i, _ in reqs], [budgets[i] for i, _ in reqs],
                            sampling={"temperature": temperature, "top_p": top_p}, seeds=seeds)
    rows = []
    for (i, k), s, o in zip(reqs, seeds, outs):
        it = items[i]
        rows.append({"checkpoint": checkpoint, "question_id": it["question_id"], "split_half": it["split_half"],
                     **score(o["text"], o["finish_reason"], it["numbers"], it["target"]),
                     "n_tokens": int(o["n_tokens"]), "sample_idx": k, "sample_seed": int(s),
                     "temperature": float(temperature)})
    df = pd.DataFrame(rows)
    schema.validate_samples(df, eval_set)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_completions(out.with_suffix(".completions.jsonl.gz"), [items[i] for i, _ in reqs], outs,
                       {"checkpoint": checkpoint, "tag": tag})
    write_parquet_atomic(df, out)
    return {"skipped": False, "path": str(out), "generate_s": time.time() - t0, "n": len(rows)}
