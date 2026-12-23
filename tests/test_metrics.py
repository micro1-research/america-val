"""Metrics on Harbor job folders, the bootstrap interval, and the comparison with the published leaderboard."""

import json

import pytest

from america_val import metrics as M


def criteria(*verdicts):
    weights = [3, 2, 1]
    return [{"id": f"C{i + 1}", "weight": weights[i], "verdict": v, "failure_type": "none" if v == "PASS" else "omission"}
            for i, v in enumerate(verdicts)]


def trial(job, name, task, model, verdicts=None, exception=None, degraded=False):
    d = job / name
    (d / "verifier").mkdir(parents=True)
    provider, model_name = model.split("/")
    (d / "result.json").write_text(json.dumps({
        "trial_name": name, "task_name": task, "agent_info": {"name": "america-val-agent", "model_info": {"provider": provider, "name": model_name}},
        "exception_info": exception}))
    if verdicts:
        (d / "verifier" / "grading.json").write_text(json.dumps({"criteria": criteria(*verdicts), "answer_chars": 100, "panel": {"degraded": degraded}}))


def test_job_folders_are_scored(tmp_path):
    job = tmp_path / "jobs" / "run-1"
    trial(job, "passports-l2-aaaa__1", "passports-l2-aaaa", "xai/grok-4.7", ["PASS", "PASS", "FAIL"])
    trial(job, "passports-l2-aaaa__2", "passports-l2-aaaa", "xai/grok-4.7", ["PASS", "FAIL", "PASS"], degraded=True)
    trial(job, "medicare-l3-bbbb__1", "medicare-l3-bbbb", "xai/grok-4.7", ["PARTIAL", "PASS", "PASS"])
    trial(job, "medicare-l3-bbbb__2", "medicare-l3-bbbb", "xai/grok-4.7",
          exception={"exception_type": "ApiConnectionClosedError", "exception_message": "closed"})
    (job / "result.json").write_text("{}")  # the job-level result is skipped
    answers, errors = M.load_jobs([job])
    assert len(answers) == 3 and len(errors) == 1 and errors[0]["task"] == "medicare-l3-bbbb"
    s = M.summarize(answers)["models"]["xai/grok-4.7"]
    # passports: 1 of 2 Trusted; medicare: 0 of 1 -> mean over questions 0.25
    assert s["trusted"] == 0.25
    assert s["outcomes"]["incomplete"] == pytest.approx(2 / 3)
    assert s["degraded_grades"] == 1
    assert s["by_area"] == {"Medicare": 0.0, "Passports": 0.5}


def job_with_two_models(tmp_path):
    job = tmp_path / "jobs" / "run-2"
    for k, task in enumerate(["medicare-l2-aaaa", "passports-l3-bbbb", "veterans-l2-cccc", "student-aid-l2-dddd"]):
        for a in range(3):
            trial(job, f"{task}__g{a}", task, "google/gemini-4-neon", ["PASS", "PASS", "PASS"] if (k + a) % 2 else ["PASS", "FAIL", "PASS"])
            trial(job, f"{task}__x{a}", task, "xai/grok-4.7", ["PASS", "PASS", "FAIL"] if k else ["FAIL", "PASS", "PASS"])
    return job


def test_written_outputs_and_order(tmp_path):
    answers, _ = M.load_jobs([job_with_two_models(tmp_path)])
    s = M.summarize(answers)
    assert s["order"] == ["xai/grok-4.7", "google/gemini-4-neon"]  # 0.75 against 0.5
    assert s["models"]["xai/grok-4.7"]["attempts_per_task"] == {3: 4}
    M.write(s, answers, tmp_path / "out")
    assert (tmp_path / "out" / "leaderboard.md").read_text().splitlines()[2].startswith("| Grok 4.7 | 75.0% |")
    assert len((tmp_path / "out" / "per_answer.csv").read_text().splitlines()) == 25
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["models"]["google/gemini-4-neon"]["trusted"] == 0.5


def test_bootstrap_is_deterministic_and_brackets_the_mean():
    per_task = [1, 0, 1, 1, 0.5, 0, 1, 2 / 3] * 4
    lo, hi = M.bootstrap(per_task)
    assert M.bootstrap(per_task) == [lo, hi]
    assert lo < sum(per_task) / len(per_task) < hi


def test_comparison_with_the_published_public_set(tmp_path):
    csv_path = tmp_path / "leaderboard.csv"
    csv_path.write_text("model,model_id,trusted_held_out,trusted_public,trusted_full,trusted_full_ci_low,trusted_full_ci_high,"
                        "rubric_score_held_out,rubric_score_public,rubric_score_full\n"
                        "Grok 4.7,xai/grok-4.7,63.7,62.5,63.3,55.3,71.0,91.6,91.8,91.6\n")
    ref = M.load_reference(csv_path)
    assert ref["xai/grok-4.7"] == {"display": "Grok 4.7", "trusted": pytest.approx(0.625), "rubric_score": pytest.approx(0.918)}
    answers, _ = M.load_jobs([job_with_two_models(tmp_path)])
    text = M.comparison_text(M.summarize(answers), ref, 32)
    assert "| Grok 4.7 | 75.0% | 62.5% |" in text and "Gemini" not in text
    assert "covers fewer" in text
