"""The copied scorers are thicket-coverage's files: strict byte-identical, tolerant with its one import line."""

from __future__ import annotations

import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STRICT_SHA = "a7697269"          # prefix; full value checked against the source below when it is present
TOLERANT_ORIGINAL_SHA = "8c22bfb8084e34d19953a0122964674e231f59776864ba253d6ace5e64435885"   # geometry manifest
NEW_IMPORT = "from daa._vendor.countdown_strict import TOLERANCE, safe_eval"
OLD_IMPORT = "from src.landscape.countdown import TOLERANCE, safe_eval"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_strict_is_a_byte_copy():
    ours = (REPO / "daa/_vendor/countdown_strict.py").read_bytes()
    assert sha(ours).startswith(STRICT_SHA)
    src = REPO.parent / "thicket-coverage/src/landscape/countdown.py"
    if src.exists():
        assert ours == src.read_bytes()


def test_tolerant_differs_only_in_its_import():
    ours = (REPO / "daa/_vendor/tolerant.py").read_text()
    assert ours.count(NEW_IMPORT) == 1 and OLD_IMPORT not in ours
    original = ours.replace(NEW_IMPORT, OLD_IMPORT).encode()
    assert sha(original) == TOLERANT_ORIGINAL_SHA


def test_provenance_lists_both():
    text = (REPO / "PROVENANCE.md").read_text()
    for f in ("countdown_strict.py", "tolerant.py", "b57e82ace5b116b110cb83b92bcc46a0ec1031e7"):
        assert f in text
