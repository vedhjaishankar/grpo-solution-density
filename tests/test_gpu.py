"""GPU tests (--gpu, CUDA GPU with vLLM): vLLM's own tensors equal transformers', pristine and after one perturbation, for
every tensor; batch-invariant mode on; restore bit-identical inside the engine. Skipped locally."""

from __future__ import annotations

import gc

import pytest
import torch

pytestmark = pytest.mark.gpu

SEED = 0


@pytest.fixture(scope="module")
def hf_digests(cfg):
    """sha256 of every engine tensor as transformers builds it: HF pieces concatenated in vLLM's fused order
    (``perturb.engine_groups``), pristine and after seed ``SEED``. Noise on the same GPU as the engine.

    Built and freed BEFORE the engine fixture (which depends on this one): with the engine alive, vLLM holds 80% of
    the card and this transformers copy cannot fit (OOM with 0.55 GB free on an H100)."""
    from transformers import AutoModelForCausalLM

    from daa import jobs as J
    from daa import perturb as P

    p = cfg["perturb"]
    m = AutoModelForCausalLM.from_pretrained(J.base_model_path(cfg), dtype=torch.bfloat16).cuda()
    named = P.named_params(m)
    names = P.select(named, p["include"], p["exclude"])
    groups = P.engine_groups(names)
    pt = P.Perturber(named, names, P.identity_layout({n: tuple(named[n].shape) for n in names}),
                     p["seed_namespace"], noise_device="cuda")

    def engine_view() -> dict[str, str]:
        out = {}
        for eng, pieces in groups.items():
            t = named[pieces[0]] if len(pieces) == 1 else torch.cat([named[x] for x in pieces], dim=0)
            out[eng] = P.tensor_sha256(t)
            del t
        return out

    with torch.no_grad():
        pristine = engine_view()
        pt.perturb(SEED, float(p["sigma"]), "iso")
        perturbed = engine_view()
    del m, named, pt
    gc.collect()
    torch.cuda.empty_cache()   # hand the GPU back before the engine fixture reserves 80% of it
    return {"pristine": pristine, "perturbed": perturbed, "n_fused": sum(len(v) > 1 for v in groups.values())}


@pytest.fixture(scope="module")
def engine(cfg, hf_digests):
    from daa import jobs as J
    from daa.backends import VLLMBackend

    return VLLMBackend(cfg, J.base_model_path(cfg), perturb=True)


def _mismatch(got: dict, want: dict) -> str:
    if set(got) != set(want):
        return f"names differ: engine only {sorted(set(got) - set(want))[:3]}, HF only {sorted(set(want) - set(got))[:3]}"
    bad = sorted(n for n in got if got[n] != want[n])
    return f"{len(bad)}/{len(got)} tensors differ, e.g. {bad[:4]}" if bad else ""


def test_engine_weights_equal_hf_concatenation(engine, hf_digests):
    """vLLM stores each fused tensor as [q; k; v] and [gate; up] exactly, and every other tensor as loaded."""
    assert hf_digests["n_fused"] > 0
    msg = _mismatch(engine.tensor_digests("model"), hf_digests["pristine"])
    assert not msg, msg


def test_engine_noise_equals_hf_noise(engine, hf_digests, cfg):
    """The perturbed engine tensors (read back from vLLM) equal transformers' perturbed pieces, concatenated."""
    engine.perturb(SEED, float(cfg["perturb"]["sigma"]), "iso")
    try:
        got = engine.tensor_digests("model")
    finally:
        engine.restore()
    msg = _mismatch(got, hf_digests["perturbed"])
    assert not msg, msg
    assert got != hf_digests["pristine"]


def test_batch_invariant_on(engine):
    import vllm.envs as venvs

    assert venvs.VLLM_BATCH_INVARIANT and engine.batch_invariant


def test_restore_bit_identical(engine, cfg):
    snap = engine.sha256("snapshot")
    engine.perturb(0, float(cfg["perturb"]["sigma"]), "iso")
    assert engine.sha256("model") != snap and not engine.unchanged()
    engine.restore()
    assert engine.sha256("model") == snap
