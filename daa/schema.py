"""Table schemas and validation. Every reported number is computed from these tables afterwards.

* results (``results/table/<eval_set>/...parquet``): one row per checkpoint x perturbation x question.
  ``perturb_seed`` -1 is the unperturbed center, whose ``sigma_scheme`` is ``center``.
* samples (``results/samples/...``): sampled evaluations (collapse labels, SFT data), one row per sample.
* runs (``results/runs/<run_id>.parquet``): one row per job.
"""

from __future__ import annotations

import re

RESULTS = {"checkpoint": "str", "perturb_seed": "int", "sigma_scheme": "str", "question_id": "str",
           "split_half": "str", "correct_strict": "bool", "correct_tolerant": "bool", "parse_ok": "bool",
           "truncated": "bool", "n_tokens": "int"}
SAMPLES = {**{k: v for k, v in RESULTS.items() if k not in ("perturb_seed", "sigma_scheme")},
           "sample_idx": "int", "sample_seed": "int", "temperature": "float"}
RUNS = {"run_id": "str", "job": "str", "config_hash": "str", "repo_commit": "str", "repo_dirty": "bool",
        "model_path": "str", "weights_sha256": "str", "vllm_version": "str", "gpu_model": "str", "server": "str", "wall_s": "float", "checkpoint": "str",
        "n_parts": "int"}
HALVES = {"eval": {"A", "B"}, "monitor": {"M"}, "stored_B": {"B"}, "pool": {"P"}}   # pool: SFT data (stage sft)
CHECKPOINT = re.compile(r"^[a-z][a-z0-9_.]*$")
SCHEME = re.compile(r"^(center|(iso|norm_aware)_[0-9.e+-]+)$")
CENTER = -1

_KINDS = {"str": ("object", "string", "str"), "int": ("int64", "int32", "Int64"), "bool": ("bool", "boolean"),
          "float": ("float64", "float32")}


def _check_columns(df, schema: dict) -> None:
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    for c, kind in schema.items():
        if str(df[c].dtype) not in _KINDS[kind]:
            raise ValueError(f"column {c}: dtype {df[c].dtype}, expected {kind}")
        if df[c].isna().any():
            raise ValueError(f"column {c} has nulls")


def validate_results(df, eval_set: str = "eval") -> None:
    _check_columns(df, RESULTS)
    bad = set(df["split_half"]) - HALVES[eval_set]
    if bad:
        raise ValueError(f"split_half values {bad} not allowed for {eval_set}")
    if not df["checkpoint"].map(lambda s: bool(CHECKPOINT.match(s))).all():
        raise ValueError("bad checkpoint label")
    if not df["sigma_scheme"].map(lambda s: bool(SCHEME.match(s))).all():
        raise ValueError("bad sigma_scheme label")
    center = df["perturb_seed"] == CENTER
    if ((df["sigma_scheme"] == "center") != center).any():
        raise ValueError("sigma_scheme 'center' must go with perturb_seed -1 and only with it")
    if (df["perturb_seed"] < CENTER).any():
        raise ValueError("perturb_seed below -1")
    if (df["n_tokens"] < 0).any():
        raise ValueError("negative n_tokens")
    dup = df.duplicated(["checkpoint", "perturb_seed", "sigma_scheme", "question_id"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate (checkpoint, perturb_seed, sigma_scheme, question_id) rows")


def validate_samples(df, eval_set: str = "eval") -> None:
    _check_columns(df, SAMPLES)
    if set(df["split_half"]) - (HALVES[eval_set] | {"P"}):
        raise ValueError("bad split_half in samples")
    if df.duplicated(["checkpoint", "question_id", "sample_idx", "temperature"]).any():
        raise ValueError("duplicate sample rows")


def validate_runs(df) -> None:
    _check_columns(df, RUNS)
    if df["run_id"].duplicated().any():
        raise ValueError("duplicate run_id")
