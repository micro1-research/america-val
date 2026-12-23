"""The task dataset: fetch it from Hugging Face, list its tasks and check that a download is usable.

Resolution order for the dataset directory: an explicit path, then `$AMERICA_VAL_DIR`, then `./benchmark`.
"""

from __future__ import annotations

import fnmatch
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

from america_val import paths

REQUIRED_FILES = (
    "task.toml",
    "instruction.md",
    "environment/Dockerfile",
    "solution/solve.sh",
    "solution/reference_answer.md",
    "tests/test.sh",
    "tests/judge.py",
    "tests/scoring.py",
    "tests/rubric.json",
)
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


@dataclass(frozen=True)
class Task:
    name: str
    path: Path
    area: str
    area_id: str
    complexity: str
    capability: str
    n_criteria: int


def fetch(dest: Path | None = None, revision: str | None = None, patterns: list[str] | None = None) -> Path:
    from huggingface_hub import snapshot_download

    dest = (dest or paths.benchmark_dir()).resolve()
    snapshot_download(
        repo_id=paths.HF_REPO_ID,
        repo_type="dataset",
        revision=revision or paths.DEFAULT_REVISION,
        local_dir=dest,
        allow_patterns=patterns or None,
    )
    return dest


def tasks_dir(root: Path | None = None) -> Path:
    root = Path(root) if root else paths.benchmark_dir()
    return root / "tasks" if (root / "tasks").is_dir() else root


def load(root: Path | None = None, globs: list[str] | None = None) -> list[Task]:
    tdir = tasks_dir(root)
    if not tdir.is_dir():
        raise FileNotFoundError(f"no dataset at {tdir}; run `america-val fetch` first or set AMERICA_VAL_DIR")
    out = []
    for toml_path in sorted(tdir.glob("*/task.toml")):
        name = toml_path.parent.name
        if globs and not any(fnmatch.fnmatch(name, g) for g in globs):
            continue
        meta = tomllib.loads(toml_path.read_text()).get("metadata", {})
        out.append(Task(name, toml_path.parent, meta.get("area", ""), meta.get("area_id", ""), meta.get("complexity", ""),
                        meta.get("capability", ""), int(meta.get("n_criteria", 0))))
    return out


def validate(tasks: list[Task]) -> list[str]:
    """Problems that would stop a run: missing files, Git LFS pointers instead of content, rubric mismatches."""
    problems = []
    for t in tasks:
        for rel in REQUIRED_FILES:
            p = t.path / rel
            if not p.is_file():
                problems.append(f"{t.name}: missing {rel}")
            elif p.read_bytes()[: len(LFS_POINTER_PREFIX)] == LFS_POINTER_PREFIX:
                problems.append(f"{t.name}: {rel} is a Git LFS pointer, not the file")
        rubric_path = t.path / "tests" / "rubric.json"
        if rubric_path.is_file():
            try:
                rubric = json.loads(rubric_path.read_text())
            except json.JSONDecodeError as e:
                problems.append(f"{t.name}: rubric.json does not parse ({e})")
                continue
            criteria = rubric.get("criteria") or []
            if rubric.get("task") != t.name:
                problems.append(f"{t.name}: rubric.json names task {rubric.get('task')!r}")
            if len(criteria) != t.n_criteria:
                problems.append(f"{t.name}: rubric has {len(criteria)} criteria, task.toml says {t.n_criteria}")
            if not any(c.get("weight") == 3 for c in criteria):
                problems.append(f"{t.name}: rubric has no Critical criterion")
    return problems
