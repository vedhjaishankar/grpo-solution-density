"""Files: sha256, append-only JSONL (partial-tail safe), atomic parquet parts, frozen JSON."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Iterator


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_SHA_MEMO: dict[tuple, str] = {}


def sha256_file_cached(path: Path) -> str:
    """sha256_file, remembered per process by (real path, size, mtime) so a job hashes a 6 GB model once."""
    p = Path(path).resolve()
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _SHA_MEMO:
        _SHA_MEMO[key] = sha256_file(p)
    return _SHA_MEMO[key]


def fingerprint_from_hashes(file_sha256: dict[str, str]) -> str:
    """One sha256 over sorted 'name<TAB>sha256' lines of the weight files (*.safetensors) in the mapping."""
    lines = "".join(f"{n}\t{h}\n" for n, h in sorted(file_sha256.items()) if n.endswith(".safetensors"))
    if not lines:
        raise ValueError("No .safetensors files to fingerprint.")
    return hashlib.sha256(lines.encode()).hexdigest()


def weights_fingerprint(model_dir: str | Path) -> str:
    """The weights as stored: fingerprint_from_hashes over every *.safetensors file in model_dir."""
    d = Path(model_dir)
    files = sorted(d.glob("*.safetensors")) if d.is_dir() else []
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {model_dir!r}: not a local model directory.")
    return fingerprint_from_hashes({f.name: sha256_file_cached(f) for f in files})


def trim_partial_tail(path: Path) -> int:
    """Drop a partial last line (a job killed mid-write) before appending; returns bytes dropped.

    Copied from thicket-coverage diagnostics/geometry_run.py (PROVENANCE.md).
    """
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return 0
    with open(path, "rb+") as fh:
        fh.seek(-1, 2)
        if fh.read(1) == b"\n":
            return 0
        fh.seek(0)
        data = fh.read()
        keep = data.rfind(b"\n") + 1
        fh.truncate(keep)
        return len(data) - keep


def append_jsonl(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(record) + "\n")


def read_jsonl(path: Path) -> Iterator[dict]:
    """Rows of a JSONL (or .jsonl.gz) file, skipping a truncated final line (thicket-coverage cache.read_jsonl)."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def write_json_atomic(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def write_frozen_json(path: Path, obj) -> str:
    """Write ``obj`` once. If the file exists it must hold exactly this content; it is never rewritten.

    Returns 'written' or 'unchanged'; raises FileExistsError on any difference.
    """
    path = Path(path)
    text = json.dumps(obj, indent=1, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(f"{path} is frozen and differs from what would be written; refusing to overwrite.")
        return "unchanged"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    return "written"


def write_parquet_atomic(df, path: Path) -> None:
    """One parquet part, written to a temp name and renamed, so a killed job never leaves a half part."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def read_parts(root: Path, pattern: str = "**/*.parquet"):
    """Concatenate every parquet part under ``root`` (empty frame if none)."""
    import pandas as pd

    parts = sorted(Path(root).glob(pattern))
    parts = [p for p in parts if not p.name.endswith(".tmp")]
    if not parts:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
