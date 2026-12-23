"""The verifier: judge input, output validation, the panel, and the task's tests/judge.py run end to end without an API."""

import json
import os
import subprocess
import sys

import pytest

from america_val.verifier import judge
from tests.conftest import RUBRIC


def test_judge_input_lists_criteria_without_weights():
    text = judge.build_input(RUBRIC, "Answer.")
    assert "[C1] States that Form DS-82" in text and "[C3] Mentions" in text
    assert "critical" not in text.lower() and "weight" not in text.lower()
    assert "<response_to_grade>\nAnswer.\n</response_to_grade>" in text
    assert "<user_question>\nCan I renew my passport by mail?\n</user_question>" in text


def test_schema_restricts_ids():
    item = judge.response_schema(["C1", "C2"])["properties"]["criteria"]["items"]
    assert item["properties"]["id"]["enum"] == ["C1", "C2"]
    assert set(item["required"]) == set(item["properties"])


def test_validate_keeps_verdict_and_failure_type_consistent():
    raw = {"criteria": [
        {"id": "C1", "evidence": "", "rationale": "", "verdict": "PASS", "failure_type": "omission"},
        {"id": "C2", "evidence": "", "rationale": "", "verdict": "FAIL", "failure_type": "none"},
    ]}
    out = judge.validate(raw, ["C1", "C2"])
    assert out["C1"]["failure_type"] == "none" and out["C2"]["failure_type"] == "omission"


@pytest.mark.parametrize("items", [1, 2])
def test_validate_rejects_missing_or_duplicate_criteria(items):
    one = {"id": "C1", "evidence": "", "rationale": "", "verdict": "PASS", "failure_type": "none"}
    with pytest.raises(ValueError):
        judge.validate({"criteria": [one] * items}, ["C1", "C2"])


def test_parse_json_strips_a_code_fence():
    assert judge.parse_json('```json\n{"criteria": []}\n```') == {"criteria": []}


def test_panel_leaves_out_judges_without_a_key(monkeypatch):
    monkeypatch.delenv("JUDGE_PANEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("XAI_API_KEY", "y")
    have, missing = judge.panel_from_env()
    assert have == ["openai/gpt-5.4", "xai/grok-4.6"] and missing == ["anthropic/claude-opus-5-5"]


def test_panel_takes_the_majority_per_criterion(monkeypatch):
    votes = {"a": {"C1": "PASS", "C2": "FAIL", "C3": "PASS"}, "b": {"C1": "PASS", "C2": "PARTIAL", "C3": "FAIL"},
             "c": {"C1": "FAIL", "C2": "FAIL", "C3": "PARTIAL"}}

    def fake(model, effort, user, schema):
        return {"criteria": [{"id": i, "evidence": "", "rationale": model, "verdict": x, "failure_type": "omission"}
                             for i, x in votes[model].items()]}, {"model": model}

    monkeypatch.setitem(judge.CALLERS, "openai", fake)
    g = judge.grade(RUBRIC, "Some answer.", ["openai/a", "openai/b", "openai/c"], "high")
    assert [c["verdict"] for c in g["criteria"]] == ["PASS", "FAIL", "PARTIAL"]
    assert g["criteria"][0]["judges"]["openai/c"]["verdict"] == "FAIL"
    assert g["outcome"] == "incomplete"  # 3 of 5 core points


def run_judge(task_dir, answer, tmp_path, **env):
    answer_path = tmp_path / "answer.md"
    if answer is not None:
        answer_path.write_text(answer)
    out = tmp_path / "verifier"
    clean = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY", "JUDGE_DRY_RUN")}
    proc = subprocess.run([sys.executable, str(task_dir / "tests" / "judge.py")], capture_output=True, text=True,
                          env={**clean, "ANSWER_PATH": str(answer_path), "VERIFIER_OUT_DIR": str(out), **env})
    return proc.returncode, out


def test_missing_answer_scores_zero_without_an_api_call(dataset, tmp_path):
    code, out = run_judge(dataset / "tasks" / RUBRIC["task"], None, tmp_path)
    assert code == 0
    assert json.loads((out / "reward.json").read_text())["incomplete"] == 1.0
    assert all(c["verdict"] == "FAIL" for c in json.loads((out / "grading.json").read_text())["criteria"])


def test_dry_run_reference_answer_is_trusted(dataset, tmp_path):
    code, out = run_judge(dataset / "tasks" / RUBRIC["task"], RUBRIC["reference_answer"], tmp_path, JUDGE_DRY_RUN="1")
    assert code == 0
    assert json.loads((out / "reward.json").read_text())["reward"] == 1.0
    assert json.loads((out / "grading.json").read_text())["panel"]["dry_run"] is True


def test_a_real_answer_without_any_judge_key_fails_loudly(dataset, tmp_path):
    code, out = run_judge(dataset / "tasks" / RUBRIC["task"], "Some answer.", tmp_path)
    assert code == 1
    assert not (out / "reward.json").exists()
