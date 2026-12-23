"""Metrics on Harbor job folders, the bootstrap interval, and the comparison with the published leaderboard."""

import csv
import json

import pytest

from america_val import metrics as M

TASKS = ["medicare-l2-aaaa", "passports-l3-bbbb", "veterans-l2-cccc", "student-aid-l2-dddd"]
REFERENCE = ("model,model_id,trusted_held_out,trusted_public,trusted_full,trusted_full_ci_low,trusted_full_ci_high,"
             "rubric_score_held_out,rubric_score_public,rubric_score_full\n"
             "Grok 4.7,xai/grok-4.7,63.7,62.5,63.3,55.3,71.0,91.6,91.8,91.6\n")


def criteria(*verdicts):
    weights = [3, 2, 1]
    return [{"id": f"C{i + 1}", "weight": weights[i], "verdict": v, "failure_type": "none" if v == "PASS" else "omission"}
            for i, v in enumerate(verdicts)]


def trial(job, name, task, model, verdicts=None, exception=None, degraded=False, dry_run=False, started_at=None):
    d = job / name
    (d / "verifier").mkdir(parents=True)
    provider, model_name = model.split("/")
    (d / "result.json").write_text(json.dumps({
        "trial_name": name, "task_name": task, "agent_info": {"name": "america-val-agent", "model_info": {"provider": provider, "name": model_name}},
        "exception_info": exception, "started_at": started_at}))
    if verdicts:
        (d / "verifier" / "grading.json").write_text(json.dumps({"criteria": criteria(*verdicts), "answer_chars": 100,
                                                                 "panel": {"degraded": degraded, "dry_run": dry_run}}))


def test_job_folders_are_scored(tmp_path):
    job = tmp_path / "jobs" / "run-1"
    trial(job, "passports-l2-aaaa__1", "passports-l2-aaaa", "xai/grok-4.7", ["PASS", "PASS", "FAIL"])
    trial(job, "passports-l2-aaaa__2", "passports-l2-aaaa", "xai/grok-4.7", ["PASS", "FAIL", "PASS"], degraded=True)
    trial(job, "medicare-l3-bbbb__1", "medicare-l3-bbbb", "xai/grok-4.7", ["PARTIAL", "PASS", "PASS"])
    trial(job, "medicare-l3-bbbb__2", "medicare-l3-bbbb", "xai/grok-4.7",
          exception={"exception_type": "ApiConnectionClosedError", "exception_message": "closed"})
    (job / "result.json").write_text("{}")  # the job-level result is skipped
    answers, left_out = M.load_jobs([job])
    assert len(answers) == 3 and len(left_out) == 1
    assert left_out[0]["task"] == "medicare-l3-bbbb" and left_out[0]["reason"] == "error"
    s = M.summarize(answers)["models"]["xai/grok-4.7"]
    # passports: 1 of 2 Trusted; medicare: 0 of 1 -> mean over questions 0.25
    assert s["trusted"] == 0.25
    # outcome shares are averaged per question first, like the Trusted Answer Rate: incomplete (1/2 + 1/1) / 2
    assert s["outcomes"]["incomplete"] == pytest.approx(0.75)
    assert s["outcomes"]["trusted"] == s["trusted"] and sum(s["outcomes"].values()) == pytest.approx(1)
    assert s["degraded_grades"] == 1
    assert s["by_area"] == {"Medicare": 0.0, "Passports": 0.5}


def test_dry_run_grades_are_left_out(tmp_path):
    job = tmp_path / "jobs" / "run-dry"
    trial(job, "medicare-l2-aaaa__1", "medicare-l2-aaaa", "xai/grok-4.7", ["PASS", "PASS", "PASS"], dry_run=True)
    trial(job, "medicare-l2-aaaa__2", "medicare-l2-aaaa", "xai/grok-4.7", ["FAIL", "PASS", "PASS"])
    answers, left_out = M.load_jobs([job])
    assert [a.attempt for a in answers] == ["medicare-l2-aaaa__2"]
    assert [(e["trial"], e["reason"]) for e in left_out] == [("medicare-l2-aaaa__1", "dry_run")]
    assert M.summarize(answers)["models"]["xai/grok-4.7"]["trusted"] == 0


def job_with_two_models(tmp_path, tasks=TASKS, name="run-2"):
    job = tmp_path / "jobs" / name
    for k, task in enumerate(tasks):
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


def test_leaderboard_csv_has_one_trusted_column_that_survives_missing_attempts(tmp_path):
    job = tmp_path / "jobs" / "run-3"
    trial(job, "medicare-l2-aaaa__1", "medicare-l2-aaaa", "xai/grok-4.7", ["PASS", "PASS", "PASS"])
    for a in range(3):  # three attempts here, one above: pooling answers would give 1/4, not (1 + 0) / 2
        trial(job, f"passports-l2-bbbb__{a}", "passports-l2-bbbb", "xai/grok-4.7", ["FAIL", "PASS", "PASS"])
    answers, _ = M.load_jobs([job])
    s = M.summarize(answers)
    M.write(s, answers, tmp_path / "out")
    with (tmp_path / "out" / "leaderboard.csv").open() as f:
        header = next(csv.reader(f))
        f.seek(0)
        row = next(csv.DictReader(f))
    assert len(header) == len(set(header)) and header.count("trusted") == 1
    assert float(row["trusted"]) == 0.5
    assert float(row["trusted"]) + sum(float(row[o]) for o in ("partial", "incomplete", "critical_error")) == pytest.approx(1)


def test_combined_jobs_keep_three_attempts_in_job_order(tmp_path):
    main = tmp_path / "jobs" / "run-main"
    for a in range(3):
        trial(main, f"medicare-l2-aaaa__m{a}", "medicare-l2-aaaa", "xai/grok-4.7", ["PASS", "PASS", "PASS"], started_at=f"2026-12-05T10:0{a}:00")
    trial(main, "passports-l2-bbbb__m0", "passports-l2-bbbb", "xai/grok-4.7", ["PASS", "PASS", "PASS"])
    rerun = tmp_path / "jobs" / "run-rerun"  # re-ran both questions with -k 3: only what is missing may count
    for a in range(3):
        trial(rerun, f"medicare-l2-aaaa__r{a}", "medicare-l2-aaaa", "xai/grok-4.7", ["FAIL", "PASS", "PASS"])
        trial(rerun, f"passports-l2-bbbb__r{a}", "passports-l2-bbbb", "xai/grok-4.7", ["FAIL", "PASS", "PASS"],
              started_at=f"2026-12-06T10:0{2 - a}:00")
    answers, _ = M.load_jobs([main, rerun, main])  # a job given twice is read once
    assert len(answers) == 10
    kept, dropped = M.cap_attempts(answers, 3)
    assert len(kept) == 6 and len(dropped) == 4
    assert {a.attempt for a in kept} == {"medicare-l2-aaaa__m0", "medicare-l2-aaaa__m1", "medicare-l2-aaaa__m2",
                                        "passports-l2-bbbb__m0", "passports-l2-bbbb__r2", "passports-l2-bbbb__r1"}
    s = M.summarize(kept)["models"]["xai/grok-4.7"]
    assert s["attempts_per_task"] == {3: 2} and s["trusted"] == pytest.approx((1 + 1 / 3) / 2)
    assert M.cap_attempts(answers, 0) == (answers, [])


def test_bootstrap_is_deterministic_and_brackets_the_mean():
    per_task = [1, 0, 1, 1, 0.5, 0, 1, 2 / 3] * 4
    lo, hi = M.bootstrap(per_task)
    assert M.bootstrap(per_task) == [lo, hi]
    assert lo < sum(per_task) / len(per_task) < hi


def test_published_reference_is_read(tmp_path):
    (tmp_path / "leaderboard.csv").write_text(REFERENCE)
    ref = M.load_reference(tmp_path / "leaderboard.csv")
    assert ref["xai/grok-4.7"] == {"display": "Grok 4.7", "trusted": pytest.approx(0.625), "rubric_score": pytest.approx(0.918)}


def test_comparison_only_for_three_attempts_on_every_public_question(tmp_path):
    (tmp_path / "leaderboard.csv").write_text(REFERENCE)
    ref = M.load_reference(tmp_path / "leaderboard.csv")
    answers, _ = M.load_jobs([job_with_two_models(tmp_path)])
    text = M.comparison_text(M.summarize(answers), ref, 4)
    assert "| Grok 4.7 | 75.0% | 62.5% |" in text and "Gemini" not in text and "Not compared" not in text
    # fewer questions than the public set: no comparison
    text = M.comparison_text(M.summarize(answers), ref, 32)
    assert "| Grok 4.7 |" not in text and "- Grok 4.7: 4 of 32 questions have 3 graded answers, 28 have none." in text
    # one question with two answers: no comparison
    short = [a for a in answers if a.attempt != "medicare-l2-aaaa__x2"]
    text = M.comparison_text(M.summarize(short), ref, 4)
    assert "| Grok 4.7 |" not in text and "- Grok 4.7: 3 of 4 questions have 3 graded answers, 1 has 2." in text


def test_metrics_command_applies_the_protocol(dataset, capsys):
    from america_val import cli

    (dataset / "leaderboard.csv").write_text(REFERENCE)
    task = "passports-l2-00000000"  # the one task of the `dataset` fixture, so the public set here is 1 question
    main, rerun = dataset / "jobs" / "run-main", dataset / "jobs" / "run-rerun"
    trial(main, f"{task}__1", task, "xai/grok-4.7", ["PASS", "PASS", "PASS"])
    trial(main, f"{task}__2", task, "xai/grok-4.7", ["PASS", "PASS", "PASS"], dry_run=True)
    for a in range(2):
        trial(rerun, f"{task}__r{a}", task, "xai/grok-4.7", ["PASS", "PASS", "PASS"])
    assert cli.main(["metrics", "--job", str(main), "--job", str(rerun), "--dataset", str(dataset), "--out", str(dataset / "m")]) == 0
    out = capsys.readouterr()
    text = out.out + out.err
    summary = json.loads((dataset / "m" / "summary.json").read_text())
    assert summary["models"]["xai/grok-4.7"]["n_answers"] == 3
    assert len(summary["dry_run_left_out"]) == 1 and summary["extra_attempts_left_out"] == []
    assert "1 dry-run grade(s) left out" in text and "| Grok 4.7 | 100.0% | 62.5% |" in text

    dry = dataset / "jobs" / "run-dry"
    trial(dry, f"{task}__d", task, "xai/grok-4.7", ["PASS", "PASS", "PASS"], dry_run=True)
    with pytest.raises(SystemExit, match="dry-run grade"):
        cli.main(["metrics", "--job", str(dry), "--dataset", str(dataset), "--no-compare"])
