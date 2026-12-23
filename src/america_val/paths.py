"""Where things live. Defaults are relative to the current working directory, which the documentation assumes is the
repository root; each can be moved with an environment variable."""

from __future__ import annotations

import os
from pathlib import Path

HF_REPO_ID = "micro1-inc/AmericaVal"
DEFAULT_REVISION = "v1.0"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def src_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def configs_dir() -> Path:
    return repo_root() / "configs"


def benchmark_dir() -> Path:
    return Path(os.environ.get("AMERICA_VAL_DIR") or "benchmark").expanduser().resolve()


def jobs_dir() -> Path:
    return Path(os.environ.get("AMERICA_VAL_JOBS_DIR") or "jobs").expanduser().resolve()
