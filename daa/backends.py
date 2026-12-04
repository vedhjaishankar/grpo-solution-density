"""Generation backends with one interface (``generate``, ``perturb``, ``restore``, ``sha256``, ``unchanged``).

* ``VLLMBackend`` (GPU servers): vLLM 0.30.0 with batch-invariant mode ON (asserted), in-process scheduling,
  prefix caching off, eager mode, ``generation_config="vllm"`` and every decoding setting passed per request,
  both Qwen stop ids, per-request ``max_tokens = max_total_tokens - prompt length`` (the 1024-token TOTAL cap).
  Engine settings follow thicket-coverage ``src/generation/vllm_backend.py`` (PROVENANCE.md).
* ``HFBackend`` (local CPU tests only): transformers, one prompt at a time (so trivially batch invariant),
  greedy or seeded sampling, the same per-prompt budget.
"""

from __future__ import annotations

import os
import time

FINISH_REASONS = ("stop", "length")


def stop_token_ids(model_path: str, tokenizer) -> list[int]:
    from transformers import GenerationConfig

    try:
        eos = GenerationConfig.from_pretrained(model_path).eos_token_id
    except OSError:
        eos = None
    if eos is None:
        eos = tokenizer.eos_token_id
    ids = sorted(set(eos if isinstance(eos, (list, tuple)) else [eos])) if eos is not None else []
    if not ids:
        raise ValueError(f"No stop token ids for {model_path}.")
    return ids


def split_stop(token_ids, finish_reason: str, stops) -> tuple[int, int | None]:
    ids = list(token_ids)
    if finish_reason == "stop" and ids and ids[-1] in set(stops):
        return len(ids) - 1, ids[-1]
    return len(ids), None


def set_vllm_env(cfg: dict) -> None:
    """Batch-invariant mode and in-process scheduling, before vLLM is imported. Refuses a conflicting shell."""
    v = cfg["vllm"]
    if not v["batch_invariant"]:
        raise ValueError("vllm.batch_invariant must be true: every evaluation in this repo runs batch invariant.")
    for var, want in (("VLLM_BATCH_INVARIANT", "1"),
                      ("VLLM_ENABLE_V1_MULTIPROCESSING", "0" if v["deterministic_scheduling"] else "1")):
        cur = os.environ.get(var)
        if cur not in (None, "", want):
            raise ValueError(f"{var}={cur!r} in the environment, expected {want!r}; refusing.")
        os.environ[var] = want


class VLLMBackend:
    kind = "vllm"

    def __init__(self, cfg: dict, model_path: str, perturb: bool = True):
        set_vllm_env(cfg)
        import vllm
        import vllm.envs as venvs
        from transformers import AutoTokenizer

        if not venvs.VLLM_BATCH_INVARIANT:
            raise RuntimeError("vLLM does not read VLLM_BATCH_INVARIANT=1; refusing to evaluate.")
        from daa.io import weights_fingerprint

        self.cfg, self.model_path, self.version = cfg, model_path, vllm.__version__
        # The weights as stored, hashed before loading; every runs-table row records it (raises on a bare name).
        self.weights_sha256 = weights_fingerprint(model_path)
        self.batch_invariant = True
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.stops = stop_token_ids(model_path, self.tokenizer)
        v = cfg["vllm"]
        kw = dict(model=model_path, tokenizer=model_path, dtype=cfg["model"]["dtype"], generation_config="vllm",
                  max_model_len=int(cfg["generation"]["max_total_tokens"]),
                  gpu_memory_utilization=float(v["gpu_memory_utilization"]),
                  enable_prefix_caching=bool(v["enable_prefix_caching"]), enforce_eager=bool(v["enforce_eager"]),
                  seed=int(v["engine_seed"]))
        if perturb:
            kw["worker_extension_cls"] = "daa.vllm_worker.DAAWorkerExtension"
        t0 = time.time()
        self.llm = vllm.LLM(**kw)
        self.load_s = time.time() - t0
        self.engine_kwargs = kw
        self.setup = None
        if perturb:
            p = cfg["perturb"]
            self.setup = self._rpc("daa_setup", list(p["include"]), list(p["exclude"]), p["seed_namespace"],
                                   p["noise_device"], bool(cfg["model"]["tie_word_embeddings"]))
            if self._rpc("daa_sha256", "model") != self._rpc("daa_sha256", "snapshot"):
                raise RuntimeError("Snapshot differs from the loaded weights.")

    def _rpc(self, method: str, *args):
        out = self.llm.collective_rpc(method, args=args)
        if len(out) != 1:
            raise RuntimeError(f"Expected one vLLM worker (tensor_parallel_size 1), got {len(out)}.")
        return out[0]

    def set_rms(self, rms: dict) -> None:
        self._rpc("daa_set_rms", rms)

    def perturb(self, seed_i: int, sigma: float, scheme: str) -> None:
        self._rpc("daa_perturb", int(seed_i), float(sigma), scheme)

    def restore(self) -> None:
        self._rpc("daa_restore")

    def unchanged(self, k: int = 20) -> list:
        return self._rpc("daa_unchanged", k)

    def sha256(self, which: str = "model") -> dict:
        return self._rpc("daa_sha256", which)

    def tensor_digests(self, which: str = "model") -> dict:
        return self._rpc("daa_tensor_digests", which)

    def generate(self, prompt_ids: list[list[int]], budgets: list[int], sampling: dict | None = None,
                 seeds: list[int] | None = None) -> list[dict]:
        """ONE generate call over every request, in order. Greedy unless ``sampling`` = {temperature, top_p}."""
        from vllm import SamplingParams

        g = self.cfg["generation"]
        seeds = seeds if seeds is not None else [None] * len(prompt_ids)
        params = [SamplingParams(temperature=float(sampling["temperature"]) if sampling else 0.0,
                                 top_p=float(sampling["top_p"]) if sampling else 1.0,
                                 top_k=int(g["top_k"]), repetition_penalty=float(g["repetition_penalty"]),
                                 max_tokens=int(b), seed=s, stop_token_ids=list(self.stops), n=1)
                  for b, s in zip(budgets, seeds)]
        outs = self.llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], params, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            if c.finish_reason not in FINISH_REASONS:
                raise RuntimeError(f"vLLM finish_reason {c.finish_reason!r}; not scoring it.")
            n, stop = split_stop(c.token_ids, c.finish_reason, self.stops)
            res.append({"text": c.text, "finish_reason": c.finish_reason, "n_tokens": n, "stop_token_id": stop})
        return res


class HFBackend:
    """Local tests only: transformers on CPU, one request at a time (no batching, so nothing to vary)."""

    kind = "hf"

    def __init__(self, cfg: dict, model, tokenizer, perturb: bool = True, layout=None, model_path: str | None = None):
        from daa import perturb as P
        from daa.io import weights_fingerprint

        self.cfg, self.model, self.tokenizer, self.version = cfg, model, tokenizer, "hf"
        self.model_path = model_path
        self.weights_sha256 = weights_fingerprint(model_path) if model_path else None
        self.batch_invariant = True
        self.stops = [i for i in {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"),
                                  tokenizer.convert_tokens_to_ids("<|endoftext|>")}
                      if isinstance(i, int) and i >= 0]
        self.setup = None
        if perturb:
            named = P.named_params(model)
            P.tied_embedding_check(named, bool(getattr(model.config, "tie_word_embeddings", False)))
            p = cfg["perturb"]
            names = P.select(named, p["include"], p["exclude"])
            layout = layout or P.identity_layout({n: tuple(named[n].shape) for n in names})
            dev = None if p["noise_device"] == "cuda" else p["noise_device"]
            self._p = P.Perturber(named, names, layout, p["seed_namespace"], noise_device=dev)
            self.setup = {"n_tensors": len(names), "d": self._p.d}

    def set_rms(self, rms):
        self._p.set_reference_rms(rms)

    def perturb(self, seed_i, sigma, scheme):
        self._p.perturb(seed_i, sigma, scheme)

    def restore(self):
        self._p.restore()

    def unchanged(self, k=20):
        return self._p.unchanged(k)

    def sha256(self, which="model"):
        return self._p.sha256(which)

    def tensor_digests(self, which="model"):
        return self._p.tensor_digests(which)

    def generate(self, prompt_ids, budgets, sampling=None, seeds=None):
        import torch

        res = []
        seeds = seeds if seeds is not None else [None] * len(prompt_ids)
        for ids, b, s in zip(prompt_ids, budgets, seeds):
            x = torch.tensor([ids])
            kw = dict(max_new_tokens=int(b), eos_token_id=self.stops, pad_token_id=self.stops[0],
                      top_k=None, top_p=None, repetition_penalty=float(self.cfg["generation"]["repetition_penalty"]))
            if sampling:
                torch.manual_seed(int(s))
                kw.update(do_sample=True, temperature=float(sampling["temperature"]), top_p=float(sampling["top_p"]))
            else:
                kw.update(do_sample=False, temperature=None)
            with torch.no_grad():
                out = self.model.generate(x, attention_mask=torch.ones_like(x), **kw)[0, len(ids):].tolist()
            stopped = bool(out) and out[-1] in self.stops
            reason = "stop" if stopped else ("length" if len(out) >= b else "stop")
            n = len(out) - 1 if stopped else len(out)
            text = self.tokenizer.decode(out[:n] if stopped else out, skip_special_tokens=False)
            res.append({"text": text, "finish_reason": reason, "n_tokens": n, "stop_token_id": out[-1] if stopped else None})
        return res
