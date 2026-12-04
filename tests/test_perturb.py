"""Perturbation: keyed noise, fp32 add, restore by copy, schemes, fused-layout equivalence, tied embeddings."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from daa import perturb as P
from tests.conftest import tiny_qwen2

NS = "test-ns"
VOCAB = 512


def perturber(model, layout=None, exclude=()):
    named = P.named_params(model)
    names = P.select(named, ["*"], list(exclude))
    layout = layout or P.identity_layout({n: tuple(named[n].shape) for n in names})
    return P.Perturber(named, names, layout, NS)


def deltas(model, pt):
    named = P.named_params(model)
    return {n: named[n].detach().double() - pt.base[n].double() for n in pt.names}


def test_seed_is_64_bit_and_keyed_on_name():
    a, b = P.tensor_seed(NS, 3, "x.weight"), P.tensor_seed(NS, 3, "y.weight")
    assert a != b and 0 <= a < 2 ** 64
    assert P.tensor_seed(NS, 3, "x.weight") == a and P.tensor_seed(NS, 4, "x.weight") != a
    assert max(P.tensor_seed(NS, i, "w") for i in range(64)) >= 2 ** 63      # full range reaches the generator
    torch.Generator().manual_seed(max(P.tensor_seed(NS, i, "w") for i in range(64)))


def test_same_seed_same_direction_on_two_models():
    m1, m2 = tiny_qwen2(VOCAB, seed=1), tiny_qwen2(VOCAB, seed=2)
    p1, p2 = perturber(m1), perturber(m2)
    p1.perturb(7, 1e-3)
    p2.perturb(7, 1e-3)
    d1, d2 = deltas(m1, p1), deltas(m2, p2)
    for n in d1:
        assert torch.allclose(d1[n], d2[n], rtol=1e-3, atol=1e-7), n
    p2.perturb(8, 1e-3)
    d3 = deltas(m2, p2)
    assert not torch.allclose(d1["model.layers.0.mlp.down_proj.weight"], d3["model.layers.0.mlp.down_proj.weight"])


def test_same_noise_in_another_process():
    m = tiny_qwen2(VOCAB)
    named = P.named_params(m)
    shapes = {n: tuple(t.shape) for n, t in named.items()}
    layout = P.identity_layout(shapes)
    here = P.noise_digest(NS, 11, layout, shapes)
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from daa import perturb as P; "
            "shapes = {k: tuple(v) for k, v in json.loads(sys.argv[2]).items()}; "
            "print(P.noise_digest('%s', 11, P.identity_layout(shapes), shapes))" % NS)
    import json

    out = subprocess.run([sys.executable, "-c", code, str(Path(__file__).resolve().parents[1]),
                          json.dumps({k: list(v) for k, v in shapes.items()})],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == here


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_apply_restore_bit_identical(dtype):
    m = tiny_qwen2(VOCAB, dtype=dtype)
    pt = perturber(m)
    before = pt.sha256("model")
    assert before == pt.sha256("snapshot")
    for s in range(3):
        pt.perturb(s, 1e-2)
        assert pt.sha256("model") != before
        assert not pt.unchanged()
    pt.restore()
    assert pt.sha256("model") == before
    pt.perturb(0, 1e-2)
    once = pt.sha256("model")
    pt.perturb(1, 1e-2)
    pt.perturb(0, 1e-2)                  # perturb restores first: no accumulation
    assert pt.sha256("model") == once


def test_fp32_add_then_cast():
    m = tiny_qwen2(VOCAB, dtype=torch.bfloat16)
    pt = perturber(m)
    pt.perturb(5, 1e-2)
    n = "model.layers.1.self_attn.o_proj.weight"
    eps = P.piece_noise(NS, 5, n, pt.base[n].shape, "cpu")
    expect = (pt.base[n].float() + 1e-2 * eps).to(torch.bfloat16)
    assert torch.equal(P.named_params(m)[n], expect)


def test_std_within_one_percent():
    lin = torch.nn.Linear(1000, 1000, bias=False)
    named = {"w": lin.weight}
    pt = P.Perturber(named, ["w"], P.identity_layout({"w": (1000, 1000)}), NS)
    sigma = 1e-3
    pt.perturb(0, sigma)
    d = (lin.weight.detach().double() - pt.base["w"].double())
    assert abs(float(d.std()) / sigma - 1) < 0.01
    assert abs(float(d.mean())) < 0.01 * sigma


def test_norm_aware_matches_isotropic_norm():
    torch.manual_seed(0)
    named = {"a": torch.nn.Parameter(torch.randn(600, 500) * 0.02), "b": torch.nn.Parameter(torch.randn(400, 500) * 0.5),
             "g": torch.nn.Parameter(torch.ones(500))}
    names = sorted(named)
    rms = P.rms_table(named)
    c = P.norm_aware_factor(rms)
    d = sum(v["n"] for v in rms.values())
    assert sum((c * v["rms"]) ** 2 * v["n"] for v in rms.values()) == pytest.approx(d, rel=1e-12)
    pt = P.Perturber(named, names, P.identity_layout({n: tuple(t.shape) for n, t in named.items()}), NS)
    pt.set_reference_rms(rms)
    sigma = 1e-3
    pt.perturb(0, sigma, "norm_aware")
    sq = sum(float((named[n].detach().double() - pt.base[n].double()).pow(2).sum()) for n in names)
    assert sq / (sigma ** 2 * d) == pytest.approx(1, rel=0.01)
    # per-tensor scale proportional to the tensor's RMS
    sa = float((named["a"].detach() - pt.base["a"]).std())
    sb = float((named["b"].detach() - pt.base["b"]).std())
    assert sb / sa == pytest.approx(rms["b"]["rms"] / rms["a"]["rms"], rel=0.02)


def fuse(model):
    """vLLM's Qwen2 tensors from the HF ones: qkv_proj = cat(q, k, v), gate_up_proj = cat(gate, up)."""
    hf = {n: t.detach().clone() for n, t in model.named_parameters()}
    out = {}
    for n, t in hf.items():
        if ".q_proj." in n:
            out[n.replace(".q_proj.", ".qkv_proj.")] = torch.cat(
                [t, hf[n.replace(".q_proj.", ".k_proj.")], hf[n.replace(".q_proj.", ".v_proj.")]])
        elif ".gate_proj." in n:
            out[n.replace(".gate_proj.", ".gate_up_proj.")] = torch.cat([t, hf[n.replace(".gate_proj.", ".up_proj.")]])
        elif not any(f".{x}." in n for x in ("k_proj", "v_proj", "up_proj")):
            out[n] = t
    return {k: torch.nn.Parameter(v) for k, v in out.items()}


@pytest.mark.parametrize("scheme", ["iso", "norm_aware"])
def test_fused_equals_hf(scheme):
    m = tiny_qwen2(VOCAB)
    fused = fuse(m)
    lay = P.fused_layout({n: tuple(t.shape) for n, t in fused.items()}, m.config)
    assert lay["model.layers.0.self_attn.qkv_proj.bias"][1][0] == "model.layers.0.self_attn.k_proj.bias"
    rms = P.rms_table(dict(m.named_parameters()))
    p_hf = perturber(m)
    p_v = P.Perturber(fused, sorted(fused), lay, NS)
    if scheme == "norm_aware":
        p_hf.set_reference_rms(rms)
        p_v.set_reference_rms(rms)
    assert p_hf.c == p_v.c and p_hf.d == p_v.d
    p_hf.perturb(3, 1e-2, scheme)
    p_v.perturb(3, 1e-2, scheme)
    assert torch.equal(fuse(m)["model.layers.1.self_attn.qkv_proj.weight"],
                       fused["model.layers.1.self_attn.qkv_proj.weight"])
    want = fuse(m)
    for n in fused:
        assert torch.equal(want[n], fused[n]), n


def test_engine_groups_inverts_fused_layout():
    """engine_groups (HF -> vLLM names, used by the GPU test) names and orders the pieces exactly as fused_layout does."""
    m = tiny_qwen2(VOCAB)
    fused = fuse(m)
    groups = P.engine_groups([n for n, _ in m.named_parameters()])
    assert sorted(groups) == sorted(fused)
    lay = P.fused_layout({n: tuple(t.shape) for n, t in fused.items()}, m.config)
    assert all(groups[n] == [hf for hf, _ in lay[n]] for n in fused)
    assert groups["model.layers.0.mlp.gate_up_proj.weight"] == ["model.layers.0.mlp.gate_proj.weight",
                                                                 "model.layers.0.mlp.up_proj.weight"]
    with pytest.raises(ValueError, match="lacks"):
        P.engine_groups([n for n, _ in m.named_parameters() if ".layers.0.self_attn.v_proj." not in n])


def test_tensor_digests_match_weights_sha256():
    m = tiny_qwen2(VOCAB)
    pt = perturber(m)
    per = pt.tensor_digests("model")
    assert sorted(per) == pt.names and per == pt.tensor_digests("snapshot")
    assert per == {n: P.tensor_sha256(t) for n, t in P.named_params(m).items() if n in per}
    before = pt.sha256("model")
    pt.perturb(1, 1e-2)
    assert pt.tensor_digests("model") != per and pt.sha256("model") != before
    pt.restore()
    assert pt.tensor_digests("model") == per and pt.sha256("model") == before


def test_fused_layout_refuses_wrong_rows():
    m = tiny_qwen2(VOCAB)
    with pytest.raises(ValueError):
        P.fused_layout({"model.layers.0.self_attn.qkv_proj.weight": (10, 32)}, m.config)


def test_tied_embedding_perturbed_once():
    m = tiny_qwen2(VOCAB, tied=True)
    named = P.named_params(m)
    info = P.tied_embedding_check(named, True)
    assert info["lm_head_listed"] == [] and info["embedding"] == ["model.embed_tokens.weight"]
    pt = perturber(m)
    pt.perturb(1, 1e-2)
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
    assert torch.equal(m.lm_head.weight, m.model.embed_tokens.weight)
    with pytest.raises(ValueError):
        P.tied_embedding_check(named, False)
    untied = tiny_qwen2(VOCAB, tied=False)
    with pytest.raises(ValueError):
        P.tied_embedding_check(P.named_params(untied), True)
    P.tied_embedding_check(P.named_params(untied), False)


def test_exclude_glob_leaves_tensor_untouched():
    m = tiny_qwen2(VOCAB)
    pt = perturber(m, exclude=["*norm*"])
    before = {n: t.detach().clone() for n, t in m.named_parameters()}
    pt.perturb(0, 1e-2)
    for n, t in m.named_parameters():
        assert torch.equal(t, before[n]) == ("norm" in n), n


def test_unchanged_flags_rounded_away():
    m = tiny_qwen2(VOCAB, dtype=torch.bfloat16)
    pt = perturber(m)
    pt.perturb(0, 1e-9)                          # far below bf16 resolution: nothing changes
    assert len(pt.unchanged()) > 0
