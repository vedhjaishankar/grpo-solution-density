"""Gaussian weight perturbation: theta + sigma * eps, keyed only on (seed_i, parameter name).

* **Parameter set**: every floating-point parameter (``perturb.include`` / ``exclude`` globs, default all), as
  thicket-coverage perturbs. Qwen2.5-3B ties the LM head to the input embedding: both transformers and vLLM
  expose the shared tensor once, as ``model.embed_tokens.weight``, so it is perturbed once and the head moves
  with it. ``tied_embedding_check`` refuses a model where ``lm_head.weight`` shows up as a separate tensor.
* **Noise**: for each tensor, a torch generator seeded with a 64-bit seed from hashlib (blake2b of
  ``namespace|seed_i|hf_name``; never Python's ``hash()``) draws N(0, 1) in fp32 on ``perturb.noise_device``.
  Keys are Hugging Face parameter names. vLLM fuses q/k/v into ``qkv_proj`` and gate/up into ``gate_up_proj``;
  their noise is the HF pieces' noise concatenated in vLLM's row order (``fused_layout``), so one seed is the
  same perturbation in transformers, in vLLM and in ``geometry.py``'s regeneration. Different tensors get
  different seeds, so the noise is independent across the whole vector (not RandOpt's same-seed-per-tensor).
* **Arithmetic**: add in fp32, then cast to the parameter dtype: ``p = (theta.float() + scale * eps).to(dtype)``.
* **Reset**: copy back from a pristine snapshot of the center, never subtract the noise.
* **Schemes**: ``iso`` (scale = sigma) and ``norm_aware`` (scale_t = sigma * c * rms_t, rms_t = RMS of the
  reference weights' tensor t, and c = sqrt(d / sum_t rms_t^2 n_t), so the expected squared noise norm equals the
  isotropic sigma^2 d). ``sigma_scheme`` labels are ``iso_<sigma>`` / ``norm_aware_<sigma>``.

The functions take dicts of tensors, so they run on CPU in tests; ``daa/vllm_worker.py`` wires them into vLLM.
"""

from __future__ import annotations

import fnmatch
import hashlib
import math
import random
from concurrent.futures import ThreadPoolExecutor

import torch

SCHEMES = ("iso", "norm_aware")


# ── parameter selection ─────────────────────────────────────────────────────────────────────────
def _matches(name: str, patterns) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def select(named: dict[str, torch.Tensor], include=("*",), exclude=()) -> list[str]:
    """Float parameters matching the globs, sorted (thicket-coverage ``select_parameters``)."""
    return sorted(n for n, t in named.items()
                  if t.dtype.is_floating_point and _matches(n, include) and not _matches(n, exclude))


def named_params(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """``named_parameters()`` (deduplicated by tensor, as torch does by default)."""
    return dict(model.named_parameters())


def tied_embedding_check(named: dict[str, torch.Tensor], tied: bool) -> dict:
    """With tied embeddings the head must not appear as its own tensor (it IS embed_tokens)."""
    heads = [n for n in named if n.startswith("lm_head.")]
    emb = [n for n in named if n.endswith("embed_tokens.weight")]
    if tied and heads:
        raise ValueError(f"tie_word_embeddings is set but {heads} is listed separately; it would be perturbed twice "
                         "or independently of the embedding.")
    if not tied and not heads:
        raise ValueError("tie_word_embeddings is false but no lm_head parameter was found.")
    return {"tied": tied, "embedding": emb, "lm_head_listed": heads}


# ── seeds and noise ─────────────────────────────────────────────────────────────────────────────
def tensor_seed(namespace: str, seed_i: int, name: str) -> int:
    """64-bit seed for one tensor of perturbation ``seed_i`` (blake2b, digest_size 8)."""
    digest = hashlib.blake2b(f"{namespace}|{int(seed_i)}|{name}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def piece_noise(namespace: str, seed_i: int, hf_name: str, shape, device) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(tensor_seed(namespace, seed_i, hf_name))
    return torch.randn(tuple(shape), generator=g, dtype=torch.float32, device=device)


# A layout maps an engine parameter name to its HF pieces [(hf_name, n_rows along dim 0)]. Unfused: itself.
Layout = dict[str, list[tuple[str, int]]]

_FUSED = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj")}


def fused_layout(names_shapes: dict[str, tuple], hf_config) -> Layout:
    """vLLM Qwen2 names -> HF pieces. qkv rows: heads*head_dim, kv*head_dim, kv*head_dim; gate/up: intermediate each."""
    head_dim = getattr(hf_config, "head_dim", None) or hf_config.hidden_size // hf_config.num_attention_heads
    rows = {"q_proj": hf_config.num_attention_heads * head_dim,
            "k_proj": hf_config.num_key_value_heads * head_dim,
            "v_proj": hf_config.num_key_value_heads * head_dim,
            "gate_proj": hf_config.intermediate_size, "up_proj": hf_config.intermediate_size}
    out: Layout = {}
    for name, shape in names_shapes.items():
        fused = next((f for f in _FUSED if f".{f}." in name), None)
        if fused is None:
            out[name] = [(name, int(shape[0]) if len(shape) else 1)]
            continue
        pieces = [(name.replace(f".{fused}.", f".{p}."), rows[p]) for p in _FUSED[fused]]
        if sum(r for _, r in pieces) != int(shape[0]):
            raise ValueError(f"{name}: {shape[0]} rows, pieces {pieces} (tensor parallel size must be 1)")
        out[name] = pieces
    return out


def engine_groups(hf_names) -> dict[str, list[str]]:
    """HF names grouped the way vLLM fuses them: {engine name: [HF pieces in fused row order]}; unfused: itself.

    The inverse of ``fused_layout``'s naming, for building the engine's tensors from an HF model (tests/test_gpu.py
    compares the two bit for bit). Refuses an incomplete group, e.g. a k_proj without its q_proj and v_proj."""
    hf = set(hf_names)
    out: dict[str, list[str]] = {}
    for n in sorted(hf):
        for fused, pieces in _FUSED.items():
            if f".{pieces[0]}." in n:
                group = [n.replace(f".{pieces[0]}.", f".{p}.") for p in pieces]
                missing = [g for g in group if g not in hf]
                if missing:
                    raise ValueError(f"{n}: fused group {fused} lacks {missing}")
                out[n.replace(f".{pieces[0]}.", f".{fused}.")] = group
                break
        else:
            if not any(f".{p}." in n for ps in _FUSED.values() for p in ps[1:]):
                out[n] = [n]
    covered = {g for grp in out.values() for g in grp}
    if covered != hf:
        raise ValueError(f"HF tensors outside any group: {sorted(hf - covered)[:3]}")
    return out


def identity_layout(names_shapes: dict[str, tuple]) -> Layout:
    return {n: [(n, int(s[0]) if len(s) else 1)] for n, s in names_shapes.items()}


def engine_noise(namespace: str, seed_i: int, pieces: list[tuple[str, int]], shape, device) -> torch.Tensor:
    """Standard-normal noise for one engine tensor: its HF pieces' noise stacked along dim 0."""
    shape = tuple(shape)
    if len(pieces) == 1:
        return piece_noise(namespace, seed_i, pieces[0][0], shape, device)
    parts = [piece_noise(namespace, seed_i, hf, (rows,) + shape[1:], device) for hf, rows in pieces]
    return torch.cat(parts, dim=0)


# ── scales ──────────────────────────────────────────────────────────────────────────────────────
def rms_table(hf_tensors: dict[str, torch.Tensor]) -> dict[str, dict]:
    """{hf_name: {rms, n}} of reference weights (fp64 accumulation)."""
    out = {}
    for n, t in hf_tensors.items():
        x = t.detach().double()
        out[n] = {"rms": float(x.pow(2).mean().sqrt()), "n": int(t.numel())}
    return out


def norm_aware_factor(rms: dict[str, dict]) -> float:
    """c with sum_t (c * rms_t)^2 n_t = d: the expected squared noise norm equals the isotropic one."""
    d = sum(v["n"] for v in rms.values())
    s = sum(v["rms"] ** 2 * v["n"] for v in rms.values())
    if s <= 0:
        raise ValueError("Reference weights have zero RMS everywhere.")
    return math.sqrt(d / s)


def piece_scales(scheme: str, sigma: float, pieces: list[tuple[str, int]], rms: dict | None, c: float | None):
    if scheme == "iso":
        return [sigma] * len(pieces)
    if scheme == "norm_aware":
        if rms is None or c is None:
            raise ValueError("norm_aware needs the reference RMS table.")
        return [sigma * c * rms[hf]["rms"] for hf, _ in pieces]
    raise ValueError(f"Unknown scheme {scheme!r} (expected one of {SCHEMES})")


def sigma_scheme_label(scheme: str, sigma: float) -> str:
    return f"{scheme}_{sigma:g}"


def scaled_noise(namespace, seed_i, pieces, shape, device, scheme, sigma, rms=None, c=None) -> torch.Tensor:
    eps = engine_noise(namespace, seed_i, pieces, shape, device)
    scales = piece_scales(scheme, sigma, pieces, rms, c)
    if len(set(scales)) == 1:
        return eps.mul_(scales[0])
    start = 0
    for (hf, rows), s in zip(pieces, scales):
        eps[start:start + rows].mul_(s)
        start += rows
    return eps


# ── apply / restore ─────────────────────────────────────────────────────────────────────────────
class Perturber:
    """Holds a pristine snapshot of the selected tensors; ``perturb`` always restores first."""

    def __init__(self, named: dict[str, torch.Tensor], names: list[str], layout: Layout, namespace: str,
                 noise_device: str | None = None, snapshot_device: str | None = None):
        self.named, self.names, self.layout, self.namespace = named, sorted(names), layout, namespace
        self.noise_device = noise_device
        with torch.no_grad():
            self.base = {n: named[n].detach().clone() if snapshot_device is None
                         else named[n].detach().to(snapshot_device, copy=True) for n in self.names}
        self.rms: dict | None = None
        self.c: float | None = None
        self.current: tuple | None = None

    @property
    def d(self) -> int:
        return sum(self.base[n].numel() for n in self.names)

    def set_reference_rms(self, rms: dict[str, dict]) -> None:
        missing = {hf for n in self.names for hf, _ in self.layout[n]} - set(rms)
        if missing:
            raise ValueError(f"RMS table lacks {sorted(missing)[:3]} ...")
        self.rms = rms
        self.c = norm_aware_factor({hf: rms[hf] for n in self.names for hf, _ in self.layout[n]})

    @torch.no_grad()
    def restore(self) -> None:
        for n in self.names:
            self.named[n].copy_(self.base[n])
        self.current = None

    @torch.no_grad()
    def perturb(self, seed_i: int, sigma: float, scheme: str = "iso") -> None:
        self.restore()
        if sigma == 0.0:
            return
        for n in self.names:
            p = self.named[n]
            dev = self.noise_device or p.device
            noise = scaled_noise(self.namespace, seed_i, self.layout[n], p.shape, dev, scheme, sigma, self.rms, self.c)
            p.copy_((self.base[n].to(noise.device).float() + noise).to(p.dtype))
            del noise
        self.current = (int(seed_i), float(sigma), scheme)

    @torch.no_grad()
    def unchanged(self, sample_size: int = 20, rng_seed: int = 0) -> list[str]:
        """Sampled tensors still bit-identical to the snapshot (a perturbation that rounded away)."""
        sample = self.names if len(self.names) <= sample_size else random.Random(rng_seed).sample(self.names, sample_size)
        return [n for n in sample if torch.equal(self.named[n], self.base[n].to(self.named[n].device))]

    def sha256(self, which: str = "model") -> dict:
        return weights_sha256(self._tensors(which))

    def tensor_digests(self, which: str = "model") -> dict[str, str]:
        """sha256 of each selected tensor (read only), keyed by its name in this model."""
        return tensor_digests(self._tensors(which))

    def _tensors(self, which: str) -> dict[str, torch.Tensor]:
        return self.base if which == "snapshot" else {n: self.named[n] for n in self.names}


# ── hashing (thicket-coverage src/models/vllm_perturb.py) ───────────────────────────────────────
def tensor_sha256(t: torch.Tensor) -> str:
    host = t.detach().contiguous().reshape(-1)
    if host.device.type != "cpu":
        host = host.cpu()
    return hashlib.sha256(host.view(torch.uint8).numpy()).hexdigest()


@torch.no_grad()
def tensor_digests(tensors: dict[str, torch.Tensor], n_threads: int = 8) -> dict[str, str]:
    names = sorted(tensors)
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        return dict(zip(names, pool.map(lambda n: tensor_sha256(tensors[n]), names)))


@torch.no_grad()
def weights_sha256(tensors: dict[str, torch.Tensor], n_threads: int = 8) -> dict:
    names = sorted(tensors)
    per = tensor_digests(tensors, n_threads)
    combined = hashlib.sha256()
    for name, digest in ((n, per[n]) for n in names):
        t = tensors[name]
        combined.update(f"{name}|{t.dtype}|{list(t.shape)}|{digest}\n".encode())
    return {"sha256": combined.hexdigest(), "n_tensors": len(names),
            "n_bytes": sum(tensors[n].numel() * tensors[n].element_size() for n in names)}


def noise_digest(namespace: str, seed_i: int, layout: Layout, shapes: dict[str, tuple], device="cpu") -> str:
    """sha256 over one perturbation's fp32 noise (for cross-process and cross-checkpoint tests)."""
    h = hashlib.sha256()
    for n in sorted(layout):
        h.update(tensor_sha256(engine_noise(namespace, seed_i, layout[n], shapes[n], device)).encode())
    return h.hexdigest()
