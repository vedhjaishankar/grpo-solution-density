"""theta_0 is pinned: base_model_path loads only model.revision with every file matching model.files_sha256, and
every runs-table row records the weights that ran (model_path, weights_sha256)."""

from __future__ import annotations

import hashlib
import os

import pandas as pd
import pytest

from daa import config as C
from daa import evaluate as E
from daa import io
from daa import jobs as J
from daa import schema

REV = "a" * 40


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def fake(cfg, tmp_path, monkeypatch):
    """A fake HF snapshot dir snapshots/<REV>/ and a cfg pinned to its files; snapshot_download is stubbed."""
    import huggingface_hub

    snap = tmp_path / "snapshots" / REV
    snap.mkdir(parents=True)
    files = {"config.json": b"{}", "tokenizer.json": b"tok", "w-1.safetensors": b"w1", "w-2.safetensors": b"w2"}
    for n, b in files.items():
        (snap / n).write_bytes(b)
    c = C.deepcopy(cfg)
    c["model"].update(revision=REV, files_sha256={n: _sha(b) for n, b in files.items()},
                      tokenizer_files=["config.json", "tokenizer.json"])
    calls = []

    def stub(repo_id, revision=None, local_files_only=False, allow_patterns=None, **kw):
        calls.append({"revision": revision, "local_files_only": local_files_only, "allow_patterns": allow_patterns})
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", stub)
    io._SHA_MEMO.clear()
    return c, snap, calls


def test_pinned_revision_loads_and_asks_for_that_revision(fake):
    c, snap, calls = fake
    assert J.base_model_path(c) == str(snap)
    assert calls == [{"revision": REV, "local_files_only": True, "allow_patterns": None}]


def test_revision_must_be_a_full_sha(fake):
    c, _, _ = fake
    for bad in ("main", "aa8e725", None):
        c["model"]["revision"] = bad
        with pytest.raises(ValueError):
            J.base_model_path(c)


def test_changed_weight_file_is_refused(fake):
    c, snap, _ = fake
    (snap / "w-2.safetensors").write_bytes(b"other weights")
    with pytest.raises(RuntimeError, match="w-2.safetensors"):
        J.base_model_path(c)
    # Tokenizer-only use does not read the weights, so it still loads.
    assert J.base_model_path(c, weights=False) == str(snap)


def test_snapshot_of_another_revision_is_refused(fake, monkeypatch):
    import huggingface_hub

    c, snap, _ = fake
    other = snap.parent / ("b" * 40)
    snap.rename(other)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(other))
    with pytest.raises(RuntimeError, match="is not revision"):
        J.base_model_path(c)


def test_unpinned_extra_weight_file_is_refused(fake):
    c, snap, _ = fake
    (snap / "w-3.safetensors").write_bytes(b"w3")
    with pytest.raises(RuntimeError, match="Unpinned"):
        J.base_model_path(c)


def test_missing_file_is_fetched_at_the_pinned_revision(fake):
    c, snap, calls = fake
    (snap / "w-1.safetensors").unlink()
    with pytest.raises(RuntimeError):  # the stub "downloads" nothing, so the file is still missing
        J.base_model_path(c)
    assert calls[-1] == {"revision": REV, "local_files_only": False, "allow_patterns": sorted(c["model"]["files_sha256"])}


def test_theta0_fingerprint_matches_the_files(fake):
    c, snap, _ = fake
    assert io.weights_fingerprint(snap) == J.theta0_weights_sha256(c)
    with pytest.raises(FileNotFoundError):
        io.weights_fingerprint("Qwen/Qwen2.5-3B-Instruct")  # a bare name has no files to fingerprint


def test_pinned_hashes_match_the_real_cached_files(cfg):
    """The config's tokenizer-file hashes against the real HF cache (the copy the CPU prompt check used)."""
    io._SHA_MEMO.clear()
    try:
        path = J.base_model_path(cfg, weights=False)
    except Exception as e:  # noqa: BLE001 - no cache and no network
        pytest.skip(f"pinned revision not available here: {e}")
    assert os.path.basename(path) == cfg["model"]["revision"]
    assert set(cfg["model"]["tokenizer_files"]) <= set(cfg["model"]["files_sha256"])
    assert sum(n.endswith(".safetensors") for n in cfg["model"]["files_sha256"]) == 2


def test_runs_row_records_the_weights_and_refuses_without_them(cfg_tmp, fake):
    c, snap, _ = fake

    class B:
        version, model_path, weights_sha256 = "x", str(snap), io.weights_fingerprint(snap)

    df = pd.read_parquet(E.write_run(cfg_tmp, "t", "step0", B(), 1.0, 1))
    schema.validate_runs(df)
    assert df.loc[0, "model_path"] == str(snap) and df.loc[0, "weights_sha256"] == J.theta0_weights_sha256(c)

    class NoWeights:
        version = "x"

    with pytest.raises(ValueError, match="weights_sha256"):
        E.write_run(cfg_tmp, "t", "step0", NoWeights(), 1.0, 1)
