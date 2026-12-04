"""Shared fixtures. GPU tests (``@pytest.mark.gpu``) are skipped unless ``--gpu`` is passed (needs a CUDA GPU with vLLM)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def pytest_addoption(parser):
    parser.addoption("--gpu", action="store_true", help="run @pytest.mark.gpu tests (needs CUDA + vLLM)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--gpu"):
        return
    skip = pytest.mark.skip(reason="GPU test: needs a CUDA GPU; run with --gpu")
    for it in items:
        if "gpu" in it.keywords:
            it.add_marker(skip)


@pytest.fixture(scope="session")
def cfg():
    from daa import config as C

    return C.load()


@pytest.fixture
def cfg_tmp(cfg, tmp_path):
    """The real config with results/logs redirected into a temp dir."""
    from daa import config as C

    c = C.deepcopy(cfg)
    c["paths"]["results"] = str(tmp_path / "results")
    c["paths"]["logs"] = str(tmp_path / "logs")
    return c


@pytest.fixture(scope="session")
def tokenizer(cfg):
    from transformers import AutoTokenizer

    from daa import jobs as J

    try:  # the pinned revision's tokenizer files, sha256-checked (model.files_sha256)
        path = J.base_model_path(cfg, weights=False)
    except Exception as e:  # not in the local HF cache and no network
        pytest.skip(f"Qwen2.5 tokenizer at the pinned revision not available: {e}")
    return AutoTokenizer.from_pretrained(path)


def tiny_qwen2(vocab_size: int, seed: int = 0, tied: bool = True, dtype=None):
    """A 2-layer Qwen2 with GQA (4 heads, 2 KV heads), random weights; the real tokenizer's vocab."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    c = Qwen2Config(vocab_size=vocab_size, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                    tie_word_embeddings=tied, use_sliding_window=False)
    m = Qwen2ForCausalLM(c).eval()
    return m.to(dtype) if dtype is not None else m


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory, tokenizer):
    """The tiny model saved as an HF dir (with the real tokenizer and its chat template)."""
    d = tmp_path_factory.mktemp("tiny_qwen2")
    m = tiny_qwen2(len(tokenizer))
    m.generation_config.eos_token_id = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    m.save_pretrained(d)
    tokenizer.save_pretrained(d)
    return d
