"""Model-level metrics: the Trusted Answer Rate with its interval, rubric score, outcomes, every Critical point met,
consistency across attempts and results by service area.

The input is one or more Harbor job folders from `america-val run`: each trial's verifier/grading.json holds the
panel's verdict on every criterion. The published leaderboard (leaderboard.csv in the dataset) can be printed beside
the results for comparison.

Every rate, outcome shares and areas included, is first averaged over a model's attempts on a question and then over
questions, so each question counts once. Intervals are 95% bootstrap intervals that resample questions (10,000 draws,
seed 11), with questions in the benchmark's canonical order (service area, complexity, id).

Dry-run grades (JUDGE_DRY_RUN passes every criterion without a judge) are not real grades and are left out. When jobs
are combined (a main job and its re-run jobs), at most three graded answers per model and question are kept, the first
ones in job order, as in the published protocol; the published numbers are compared only with runs that have exactly
three graded answers on every public question.
"""

from __future__ import annotations

import csv
import json
import random
import statistics as st
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from america_val.verifier.scoring import OUTCOMES, score

AREAS = {"student-aid": "Federal student aid", "medicare": "Medicare", "passports": "Passports", "veterans": "Veterans' benefits"}
WEIGHTS = {"critical": 3, "required": 2, "nice_to_have": 1}
DISPLAY = {"google/gemini-4-neon": "Gemini 4 Neon", "xai/grok-4.7": "Grok 4.7", "anthropic/claude-fable-5-2": "Claude Fable 5.2",
           "openai/gpt-6.2-astra": "GPT-6.2 Astra"}
PROTOCOL_ATTEMPTS = 3  # the published leaderboard: three graded answers per model and question


@dataclass
class Answer:
    task: str
    model: str
    attempt: str
    outcome: str
    rubric_score: float
    critical_met: bool
    contradicts_critical: bool
    degraded: bool = False
    job: str = ""

    @property
    def area(self) -> str:
        return next(a for a in AREAS if self.task.startswith(a + "-"))


def task_order(task: str) -> tuple:
    area = next(a for a in AREAS if task.startswith(a + "-"))
    return (list(AREAS).index(area), task[len(area) + 1 :])


def from_criteria(task: str, model: str, attempt: str, criteria: list[dict], **extra) -> Answer:
    """criteria: dicts with `weight`, `verdict`, `failure_type` (and `id`)."""
    s = score(criteria)
    contradicts = any(c["weight"] == 3 and c["verdict"] != "PASS" and c["failure_type"] == "incorrect" for c in criteria)
    return Answer(task, model, attempt, s["outcome"], s["rubric_score"], s["critical_met"], contradicts, **extra)


def load_jobs(job_dirs: list[Path]) -> tuple[list[Answer], list[dict]]:
    """Graded answers from Harbor job folders, and the trials left out, each with a `reason`.

    Answers come in the order the jobs are given (a main job first, then its re-run jobs) and, within a job, in the
    order the trials started. Left out: trials that raised and left no grade (`error`), and dry-run grades (`dry_run`:
    with JUDGE_DRY_RUN every criterion passes without a judge, so the grade is not real). A job given twice is read once.
    """
    answers, left_out, seen = [], [], set()
    for job in map(Path, job_dirs):
        if job.resolve() in seen:
            continue
        seen.add(job.resolve())
        trials = []
        for result_path in job.glob("*/result.json"):
            r = json.loads(result_path.read_text())
            if "trial_name" in r:
                trials.append((str(r.get("started_at") or ""), r["trial_name"], result_path, r))
        for _, _, result_path, r in sorted(trials, key=lambda t: t[:2]):
            info = (r.get("agent_info") or {}).get("model_info") or {}
            model = f"{info['provider']}/{info['name']}" if info.get("provider") else info.get("name") or (r.get("agent_info") or {}).get("name")
            task = r["task_name"].split("/")[-1]
            where = {"job": job.name, "trial": r["trial_name"], "task": task, "model": model}
            grading_path = result_path.parent / "verifier" / "grading.json"
            grading = json.loads(grading_path.read_text()) if grading_path.exists() else None
            exc = r.get("exception_info")
            if exc and grading and grading.get("answer_chars") == 0:
                grading = None  # the run raised and left no answer: an infrastructure error, not a model answer
            if not grading:
                left_out.append({**where, "reason": "error",
                                 "error": f"{exc['exception_type']}: {exc['exception_message'][:200]}" if exc else "no grading.json"})
                continue
            panel = grading.get("panel") or {}
            if panel.get("dry_run"):
                left_out.append({**where, "reason": "dry_run", "error": "dry-run grade (JUDGE_DRY_RUN): no judge was called"})
                continue
            answers.append(from_criteria(task, model, r["trial_name"], grading["criteria"], degraded=bool(panel.get("degraded")), job=job.name))
    return answers, left_out


def cap_attempts(answers: list[Answer], k: int = PROTOCOL_ATTEMPTS) -> tuple[list[Answer], list[Answer]]:
    """Keep the first k graded answers of each model on each question, in load order; k = 0 keeps all.
    Returns (kept, dropped)."""
    if k <= 0:
        return answers, []
    seen: Counter = Counter()
    kept, dropped = [], []
    for a in answers:
        (kept if seen[a.model, a.task] < k else dropped).append(a)
        seen[a.model, a.task] += 1
    return kept, dropped


def bootstrap(per_task: list[float], n: int = 10_000, seed: int = 11) -> list[float]:
    """95% interval of the mean, resampling questions."""
    r = random.Random(seed)
    b = sorted(sum(r.choices(per_task, k=len(per_task))) / len(per_task) for _ in range(n))
    return [b[int(0.025 * n)], b[int(0.975 * n) - 1]]


def summarize(answers: list[Answer]) -> dict:
    by_model: dict[str, list[Answer]] = defaultdict(list)
    for a in answers:
        by_model[a.model].append(a)
    out: dict = {"models": {}, "pairs": {}}
    per_task_trusted = {}
    for model, rows in by_model.items():
        cells: dict[str, list[Answer]] = defaultdict(list)
        for a in rows:
            cells[a.task].append(a)
        tasks = sorted(cells, key=task_order)

        def per_task(f, tasks=tasks, cells=cells):
            return [st.mean(f(a) for a in cells[t]) for t in tasks]

        trusted = per_task(lambda a: a.outcome == "trusted")
        critical = per_task(lambda a: a.critical_met)
        per_task_trusted[model] = dict(zip(tasks, trusted, strict=True))
        verdicts = [[a.outcome == "trusted" for a in cells[t]] for t in tasks]
        out["models"][model] = {
            "display": DISPLAY.get(model, model),
            "n_tasks": len(tasks),
            "n_answers": len(rows),
            "attempts_per_task": dict(Counter(len(cells[t]) for t in tasks)),
            "trusted": st.mean(trusted),
            "trusted_ci": bootstrap(trusted),
            "rubric_score": st.mean(per_task(lambda a: a.rubric_score)),
            "critical_met": st.mean(critical),
            "critical_met_ci": bootstrap(critical),
            "outcomes": {o: st.mean(per_task(lambda a, o=o: a.outcome == o)) for o in OUTCOMES},
            "contradicts_critical": st.mean(per_task(lambda a: a.contradicts_critical)),
            "same_verdict_all_attempts": st.mean(len(set(v)) == 1 for v in verdicts),
            "trusted_every_attempt": st.mean(all(v) for v in verdicts),
            "trusted_at_least_once": st.mean(any(v) for v in verdicts),
            "by_area": {AREAS[ar]: st.mean(x for t, x in zip(tasks, trusted, strict=True) if t.startswith(ar + "-"))
                        for ar in AREAS if any(t.startswith(ar + "-") for t in tasks)},
            "degraded_grades": sum(a.degraded for a in rows),
        }
    models = sorted(out["models"], key=lambda m: -out["models"][m]["trusted"])
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            shared = sorted(set(per_task_trusted[a]) & set(per_task_trusted[b]), key=task_order)
            d = [per_task_trusted[a][t] - per_task_trusted[b][t] for t in shared]
            if d:
                ci = bootstrap(d)
                out["pairs"][f"{a} - {b}"] = {"diff": st.mean(d), "ci": ci, "significant": ci[0] > 0 or ci[1] < 0}
    out["order"] = models
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def leaderboard_md(summary: dict) -> str:
    lines = ["| Model | Trusted Answer Rate | 95% interval | Rubric score | Every Critical point met | Critical error | Answers |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for m in summary["order"]:
        s = summary["models"][m]
        lo, hi = s["trusted_ci"]
        lines.append(f"| {s['display']} | {pct(s['trusted'])} | {100 * lo:.1f} to {100 * hi:.1f} | {pct(s['rubric_score'])} | "
                     f"{pct(s['critical_met'])} | {pct(s['outcomes']['critical_error'])} | {s['n_answers']} |")
    return "\n".join(lines) + "\n"


def write(summary: dict, answers: list[Answer], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "leaderboard.md").write_text(leaderboard_md(summary))
    # `trusted` is the Trusted Answer Rate; with `partial`, `incomplete` and `critical_error` (averaged the same way,
    # per question first) it sums to 1. One column per measure, so no name appears twice.
    others = [o for o in OUTCOMES if o != "trusted"]
    with (out_dir / "leaderboard.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "trusted", "trusted_ci_low", "trusted_ci_high", "rubric_score", "critical_met", *others, "n_tasks", "n_answers"])
        for m in summary["order"]:
            s = summary["models"][m]
            w.writerow([m, round(s["trusted"], 4), round(s["trusted_ci"][0], 4), round(s["trusted_ci"][1], 4), round(s["rubric_score"], 4),
                        round(s["critical_met"], 4), *(round(s["outcomes"][o], 4) for o in others), s["n_tasks"], s["n_answers"]])
    with (out_dir / "per_answer.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(answers[0])) if answers else ["task"])
        w.writeheader()
        w.writerows(asdict(a) for a in sorted(answers, key=lambda a: (task_order(a.task), a.model, a.attempt)))


def report_text(summary: dict) -> str:
    """A short plain-text summary for the terminal."""
    out = [leaderboard_md(summary)]
    for m in summary["order"]:
        s = summary["models"][m]
        areas = ", ".join(f"{k} {pct(v)}" for k, v in s["by_area"].items())
        out.append(f"{s['display']}: same verdict on every attempt for {pct(s['same_verdict_all_attempts'])} of questions, "
                   f"Trusted every time {pct(s['trusted_every_attempt'])}, at least once {pct(s['trusted_at_least_once'])}. By area: {areas}."
                   + (f" Grades from an incomplete judge panel: {s['degraded_grades']}." if s["degraded_grades"] else ""))
    for k, p in summary["pairs"].items():
        a, b = k.split(" - ")
        out.append(f"{DISPLAY.get(a, a)} minus {DISPLAY.get(b, b)}: {100 * p['diff']:+.1f} points "
                   f"(95% interval {100 * p['ci'][0]:+.1f} to {100 * p['ci'][1]:+.1f}){', significant' if p['significant'] else ''}")
    return "\n".join(out)


def load_reference(path: Path) -> dict[str, dict]:
    """The published public-set numbers from the dataset's leaderboard.csv, keyed by provider/model id."""
    with path.open() as f:
        return {r["model_id"]: {"display": r["model"], "trusted": float(r["trusted_public"]) / 100,
                                "rubric_score": float(r["rubric_score_public"]) / 100} for r in csv.DictReader(f)}


def protocol_gap(s: dict, n_public: int, k: int = PROTOCOL_ATTEMPTS) -> str:
    """Why one model's results cannot be compared with the published ones ("" if they can): the published numbers have
    exactly k graded answers on each of the n_public questions."""
    full = s["attempts_per_task"].get(k, 0)
    if s["n_tasks"] == n_public and full == n_public:
        return ""
    parts = [f"{full} of {n_public} questions have {k} graded answers"]
    have = lambda c: f"{c} {'has' if c == 1 else 'have'}"  # noqa: E731
    parts += [f"{have(c)} {n}" for n, c in sorted(s["attempts_per_task"].items()) if n != k]
    if s["n_tasks"] < n_public:
        parts.append(f"{have(n_public - s['n_tasks'])} none")
    return ", ".join(parts)


def comparison_text(summary: dict, reference: dict[str, dict], n_public: int, k: int = PROTOCOL_ATTEMPTS) -> str:
    rows, gaps = [], []
    for m in summary["order"]:
        s, ref = summary["models"][m], reference.get(m)
        if not ref:
            continue
        gap = protocol_gap(s, n_public, k)
        if gap:
            gaps.append(f"- {s['display']}: {gap}.")
        else:
            rows.append(f"| {s['display']} | {pct(s['trusted'])} | {pct(ref['trusted'])} | {pct(s['rubric_score'])} | {pct(ref['rubric_score'])} |")
    out = []
    if rows:
        out += ["", f"Published results on the public set ({n_public} questions, {k} attempts each, December 2026):",
                "| Model | Trusted Answer Rate: this run | published | Rubric score: this run | published |",
                "| --- | ---: | ---: | ---: | ---: |", *rows]
    if gaps:
        out += ["", f"Not compared with the published numbers, which have {k} graded answers on each of the {n_public} public "
                "questions:", *gaps,
                "Re-run the missing questions (america-val run --model <id> --tasks <name>) and pass the main job first and the "
                f"re-run job after it: metrics keeps the first {k} graded answers per question."]
    return "\n".join(out)
