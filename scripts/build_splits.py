"""Build and freeze the eval / monitor / pool / train-probe ids (needs data/splits/exclusion.json)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from daa import config as C  # noqa: E402
from daa import splits  # noqa: E402


def main() -> None:
    a = C.add_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = C.from_args(a)
    res = splits.build(cfg)
    for name in splits.NAMES:
        print(f"{name}: {len(res[name]['ids'])}")
    print("meta:", res["_meta"])
    print(splits.write(cfg, res))


if __name__ == "__main__":
    main()
