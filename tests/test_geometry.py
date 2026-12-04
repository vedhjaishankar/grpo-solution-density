"""Geometry with known answers: Delta norm, sparsity, modules, cosine with a seed's direction, interpolation."""

from __future__ import annotations

import math

import pytest
import torch
from safetensors.torch import save_file

from daa import geometry as G
from daa import perturb as P

NS = "geo-test"


def write(d, tensors):
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text("{}")
    return G.SafeDir(d)


def base_tensors():
    torch.manual_seed(0)
    return {"model.layers.0.mlp.down_proj.weight": torch.randn(64, 32),
            "model.layers.0.input_layernorm.weight": torch.ones(32),
            "model.norm.weight": torch.ones(32), "model.embed_tokens.weight": torch.randn(100, 32)}


def test_module_of():
    assert G.module_of("model.layers.3.self_attn.q_proj.bias") == "q_proj.bias"
    assert G.module_of("model.norm.weight") == "final_norm.weight"
    assert G.module_of("model.layers.1.input_layernorm.weight") == "input_layernorm.weight"
    assert G.module_of("weird") == "other"


def test_delta_stats_known(tmp_path):
    t0 = base_tensors()
    tt = {k: v.clone() for k, v in t0.items()}
    tt["model.norm.weight"][:4] += 0.5                  # 4 elements changed by 0.5
    a, b = write(tmp_path / "a", t0), write(tmp_path / "b", tt)
    names = G.common_names(a, b)
    s = G.delta_stats(a, b, names, 1e-3, 1e-3)
    d = sum(v.numel() for v in t0.values())
    assert s["d"] == d and s["norm"] == pytest.approx(1.0)
    assert s["sigma_sqrt_d"] == pytest.approx(1e-3 * math.sqrt(d))
    assert s["sparsity_share"] == pytest.approx(4 / d)
    assert s["per_module"]["final_norm.weight"]["norm"] == pytest.approx(1.0)
    assert s["per_module"]["down_proj.weight"]["norm"] == 0


def test_cosine_with_own_direction_is_one(tmp_path):
    t0 = base_tensors()
    shapes = {k: tuple(v.shape) for k, v in t0.items()}
    lay = P.identity_layout(shapes)
    tt = {k: v + 0.37 * P.scaled_noise(NS, 5, lay[k], v.shape, "cpu", "iso", 1.0) for k, v in t0.items()}
    a, b = write(tmp_path / "a", t0), write(tmp_path / "b", tt)
    names = G.common_names(a, b)
    cos = G.cosines(a, b, names, [5, 6, 7], NS, "iso", 1e-3, "cpu")
    assert cos[5] == pytest.approx(1.0, abs=1e-5)
    d = sum(v.numel() for v in t0.values())
    assert abs(cos[6]) < 5 * math.sqrt(1 / d) and abs(cos[7]) < 5 * math.sqrt(1 / d)
    summ = G.cosine_summary(cos, [5], [5, 6, 7], d, 0, 200, 0.95)
    assert summ["n_improvers"] == 1 and summ["n_null"] == 1 and summ["mean_cos_improvers"] == pytest.approx(1, abs=1e-5)


def test_names_must_match(tmp_path):
    t0 = base_tensors()
    tt = {k: v for k, v in t0.items() if k != "model.norm.weight"}
    with pytest.raises(ValueError):
        G.common_names(write(tmp_path / "a", t0), write(tmp_path / "b", tt))


def test_interpolation(tmp_path):
    t0 = base_tensors()
    tt = {k: v + 1.0 for k, v in t0.items()}
    a, b = write(tmp_path / "a", t0), write(tmp_path / "b", tt)
    names = G.common_names(a, b)
    for alpha in (0.0, 0.5, 1.0, 1.25):
        out = G.write_interpolation(tmp_path / "a", b, names, alpha, tmp_path / f"i{alpha}", dtype=torch.float32)
        m = G.SafeDir(out)
        for n in names:
            assert torch.allclose(m.get(n), t0[n] + alpha, atol=1e-6)
        assert (out / "config.json").exists()
