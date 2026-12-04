"""Job plumbing shared by the scripts: model paths per server and checkpoint label, and the evaluation loop.

``density_job`` is backend-agnostic, so the local tests run it on a tiny transformers model; on the servers the
scripts pass a ``VLLMBackend``. Order inside a job: the center first, then seeds in increasing order; every
``perturb.check_every`` perturbations the weights are restored and their sha256 compared with the pristine
snapshot (a drift stops the job). Finished parts are skipped, so rerunning the same command resumes.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import yaml

from daa import evaluate as E
from daa import schema
from daa.config import resolve
from daa.io import fingerprint_from_hashes, sha256_file_cached


def server_paths(cfg: dict, server: str) -> dict:
    if server not in cfg["servers"]:
        raise ValueError(f"Unknown server {server!r} (expected one of {sorted(cfg['servers'])})")
    s = cfg["servers"][server]
    d = cfg["paths"]["user_dir"]   # the folder name, not $USER (kept for configs that use {user_dir})
    return {k: (v.format(user_dir=d) if isinstance(v, str) else v) for k, v in s.items()}


def base_model_path(cfg: dict, weights: bool = True) -> str:
    """theta_0: the HF snapshot of ``model.name`` at ``model.revision``, every needed file checked by sha256.

    ``weights=False`` needs only ``model.tokenizer_files`` (CPU prompt checks, tests). A missing file is fetched at
    the pinned revision. Raises on any mismatch, and never falls back to the bare name, which would load whatever
    the cache's ``main`` happens to be.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    m = cfg["model"]
    rev = str(m["revision"])
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise ValueError(f"model.revision must be a full 40-hex commit sha, got {rev!r}.")
    pinned = dict(m["files_sha256"])
    want = pinned if weights else {f: pinned[f] for f in m["tokenizer_files"]}
    try:
        path = Path(snapshot_download(m["name"], revision=rev, local_files_only=True))
    except LocalEntryNotFoundError:
        path = None
    if path is None or any(not (path / f).is_file() for f in want):
        path = Path(snapshot_download(m["name"], revision=rev, allow_patterns=sorted(want)))
    if path.name != rev:
        raise RuntimeError(f"Snapshot {path} is not revision {rev}.")
    bad = {f: h for f, h in want.items() if not (path / f).is_file() or sha256_file_cached(path / f) != h}
    if bad:
        raise RuntimeError(f"theta_0 files differ from model.files_sha256 at {path}: {sorted(bad)}; refusing.")
    if weights:
        extra = sorted(f.name for f in path.glob("*.safetensors") if f.name not in pinned)
        if extra:
            raise RuntimeError(f"Unpinned weight files in {path}: {extra}; refusing.")
    return str(path)


def theta0_weights_sha256(cfg: dict) -> str:
    """What io.weights_fingerprint gives for the pinned theta_0, from the config alone (runs-table checks)."""
    return fingerprint_from_hashes(cfg["model"]["files_sha256"])


def checkpoints_file(cfg: dict) -> Path:
    return resolve(cfg, "configs/checkpoints.yaml")


def model_path(cfg: dict, server: str, label: str) -> str:
    sp = server_paths(cfg, server)
    if label == "step0":
        return base_model_path(cfg)
    if label.startswith("step_"):
        return str(Path(sp["ckpt_dir"]) / "grpo" / f"checkpoint-{int(label.split('_')[1])}")
    if label.startswith("sft_epoch_"):
        return str(Path(sp["ckpt_dir"]) / "sft" / label)
    if label == "sft_matched":
        chosen = yaml.safe_load(open(checkpoints_file(cfg)))
        return model_path(cfg, server, chosen["sft_matched"])
    if label.startswith("interp_"):
        return str(Path(sp["model_dir"]) / label)
    raise ValueError(f"Unknown checkpoint label {label!r}")


def parse_seeds(spec: str) -> list[int]:
    """'0-199', '0,5,9' or '3'."""
    out: list[int] = []
    for part in str(spec).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def density_job(cfg: dict, backend, items: list[dict], checkpoint: str, eval_set: str, seeds: list[int],
                scheme: str, sigma: float, log=print, max_parts: int | None = None) -> dict:
    """Center + every seed in ``seeds``: one fixed call each; pristine-hash check every ``check_every`` perturbations."""
    t0 = time.time()
    prepared = E.prepare(cfg, backend, items)
    pristine = backend.sha256("snapshot") if backend.setup else None
    done, timings, n_new = [], [], 0
    order = [schema.CENTER] + [s for s in seeds if s != schema.CENTER]
    for s in order:
        if max_parts is not None and n_new >= max_parts:
            break
        r = E.evaluate_call(cfg, backend, items, prepared, checkpoint, eval_set, s, scheme, sigma)
        done.append(s)
        if not r["skipped"]:
            n_new += 1
            timings.append({"seed": s, "perturb_s": r["perturb_s"], "generate_s": r["generate_s"]})
            log(f"{checkpoint} {eval_set} seed {s}: tolerant {r['acc_tolerant']:.4f} strict {r['acc_strict']:.4f} "
                f"({r['generate_s']:.1f} s)")
        if pristine and s != schema.CENTER and n_new and n_new % int(cfg["perturb"]["check_every"]) == 0:
            backend.restore()
            now = backend.sha256("model")
            if now != pristine:
                raise RuntimeError(f"Weights differ from the pristine snapshot after a restore: {now} vs {pristine}")
            log(f"hash check after {n_new} new parts: ok")
    if pristine:
        backend.restore()
        if backend.sha256("model") != pristine:
            raise RuntimeError("Weights differ from the pristine snapshot at the end of the job.")
    return {"n_parts": len(done), "n_new": n_new, "timings": timings, "wall_s": time.time() - t0,
            "call_hash": E.call_hash(items)}


def stored_slice_items(cfg: dict, slice_name: str = "B") -> list[dict]:
    """thicket-coverage's stored slice (file positions), in file order, as eval items with split_half = slice."""
    from daa.data import load_thicket_countdown

    a, b = cfg["stored_bank"]["slices"][slice_name]
    return [{**it, "split_half": slice_name} for it in load_thicket_countdown(cfg)[a:b]]


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")
