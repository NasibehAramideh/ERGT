"""Locations. Data, checkpoints and results stay outside the package, under ERGT_HOME."""
from __future__ import annotations

import os
from pathlib import Path

CONFIGS = Path(__file__).resolve().parent / "configs"
WORK = Path(os.environ.get("ERGT_HOME") or Path.cwd() / "ergt_home").resolve()
A3_ROOT = WORK / "a3"        # a3_seeds/seed_<s>/<split>.jsonl and a3_fresh/
NT3_ROOT = WORK / "nt3"      # data/nt3/, data/word_vectors/, results/


def rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(WORK).as_posix()
    except ValueError:
        return Path(path).name
