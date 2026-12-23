"""Shared fixtures: a synthetic task laid out like a dataset task, with the verifier files copied from src/."""

import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / "src" / "america_val" / "verifier"

RUBRIC = {
    "task": "passports-l2-00000000",
    "area": "Passports",
    "subtopic": "Renewals",
    "capability": "Conditional policy reasoning",
    "complexity": "L2",
    "mode": "fully_specified",
    "question": "Can I renew my passport by mail?",
    "reference_answer": "Yes, with Form DS-82, if your passport was issued when you were 16 or older.",
    "criteria": [
        {"id": "C1", "text": "States that Form DS-82 is used to renew by mail.", "weight": 3, "label": "critical", "source": ""},
        {"id": "C2", "text": "States that the old passport must have been issued at age 16 or older.", "weight": 2, "label": "required", "source": ""},
        {"id": "C3", "text": "Mentions the current routine processing time.", "weight": 1, "label": "nice_to_have", "source": ""},
    ],
    "sources": ["https://travel.state.gov/"],
}

TASK_TOML = """\
artifacts = ["/app/answer.md"]

[task]
name = "america-val/{name}"

[metadata]
area = "Passports"
area_id = "passports"
capability = "Conditional policy reasoning"
complexity = "L2"
n_criteria = 3
split = "public"
"""


def make_task(root: Path, name: str = RUBRIC["task"]) -> Path:
    d = root / "tasks" / name
    (d / "environment").mkdir(parents=True)
    (d / "solution").mkdir()
    (d / "tests").mkdir()
    (d / "task.toml").write_text(TASK_TOML.format(name=name))
    (d / "instruction.md").write_text(RUBRIC["question"] + "\n")
    (d / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (d / "solution" / "solve.sh").write_text("#!/bin/bash\n")
    (d / "solution" / "reference_answer.md").write_text(RUBRIC["reference_answer"] + "\n")
    (d / "tests" / "test.sh").write_text("#!/bin/bash\npython3 /tests/judge.py\n")
    shutil.copy(VERIFIER / "judge.py", d / "tests" / "judge.py")
    shutil.copy(VERIFIER / "scoring.py", d / "tests" / "scoring.py")
    (d / "tests" / "rubric.json").write_text(json.dumps({**RUBRIC, "task": name}))
    return d


@pytest.fixture
def dataset(tmp_path) -> Path:
    make_task(tmp_path)
    return tmp_path
