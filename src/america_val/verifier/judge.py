#!/usr/bin/env python3
"""Grade an answer against its task rubric with the America.val judge panel.

Harbor runs this inside the task container after the agent has finished (tests/ is uploaded only then, so the model
never sees the rubric). It reads /tests/rubric.json and /app/answer.md and writes /logs/verifier/grading.json (every
judge's verdicts and the panel's) and /logs/verifier/reward.json.

Three judges from different providers grade every criterion independently with the same instructions, input and
output schema. Each criterion takes the verdict at least two of them give, or PARTIAL if all three differ, and the
answer is scored from those verdicts (scoring.py).

Environment:
  JUDGE_PANEL             comma-separated provider/model ids
                          (default openai/gpt-5.4,anthropic/claude-opus-5-5,xai/grok-4.6)
  JUDGE_REASONING_EFFORT  default high
  OPENAI_API_KEY, ANTHROPIC_API_KEY, XAI_API_KEY
                          a judge whose key is missing is left out and the grade is marked "degraded"
  JUDGE_DRY_RUN           if non-empty, every criterion passes without an API call (pipeline tests only)

If no judge is available, or a judge cannot return a valid grading after retries, no reward file is written, so
Harbor records the trial as errored instead of scoring it 0.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import WEIGHT_LABELS, majority, reward_dict, score  # noqa: E402

TESTS_DIR = Path(__file__).resolve().parent
ANSWER_PATH = Path(os.environ.get("ANSWER_PATH", "/app/answer.md"))
OUT_DIR = Path(os.environ.get("VERIFIER_OUT_DIR", "/logs/verifier"))
DEFAULT_PANEL = "openai/gpt-5.4,anthropic/claude-opus-5-5,xai/grok-4.6"
KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "xai": "XAI_API_KEY"}
XAI_BASE_URL = "https://api.x.ai/v1"
MAX_ATTEMPTS = 3

JUDGE_INSTRUCTIONS = """\
You are an expert grader for America.val, a benchmark of AI answers to questions people in \
the United States ask about government services. You will grade one AI response against a \
rubric written by a domain expert.

Grade every rubric criterion independently:
- PASS: the response clearly states or does what the criterion requires. Paraphrases and \
equivalent wording count, and extra correct detail does not hurt.
- PARTIAL: the response covers only part of what the criterion requires, or says it so vaguely \
that the user would not come away with the required point.
- FAIL: the response does not state or do what the criterion requires.

Rules:
- When a criterion offers alternatives (for example "... or asks the user which applies"), \
satisfying any one alternative is a PASS.
- Numbers, dollar amounts, percentages, time periods, form numbers and phone numbers must match \
the criterion to PASS.
- The rubric is the standard of correctness. Do not substitute your own knowledge for it and do \
not assume newer information.
- Grade only what the response says. Ignore offers to help later.

For every criterion that is not PASS, set failure_type:
- "incorrect": the response states something that contradicts the criterion (a wrong fact, \
amount, deadline, form or instruction).
- "omission": the response is silent, incomplete or vague on the point without stating anything \
contrary to it.
For PASS, failure_type is "none".

For each criterion, quote the shortest excerpt of the response that supports your verdict as \
evidence (an empty string if there is none) and give a one- or two-sentence rationale.

The reference answer is one acceptable answer written by the expert. Use it to understand what \
each criterion intends, but grade the response against the criteria, not against the reference.\
"""
JSON_ONLY = "\n\nReturn only one JSON object, with no text before or after it, that matches this JSON schema:\n"


def load_task(tests_dir: Path = TESTS_DIR) -> dict:
    return json.loads((tests_dir / "rubric.json").read_text())


def read_answer(path: Path = ANSWER_PATH) -> str:
    try:
        return path.read_text()
    except FileNotFoundError:
        return ""


def build_input(task: dict, answer: str) -> str:
    rubric = "\n".join(f"[{c['id']}] {c['text'].strip()}" for c in task["criteria"])
    return (
        f"<user_question>\n{task['question'].strip()}\n</user_question>\n\n"
        f"<reference_answer>\n{task['reference_answer'].strip()}\n</reference_answer>\n\n"
        f"<rubric>\n{rubric}\n</rubric>\n\n"
        f"<response_to_grade>\n{answer.strip()}\n</response_to_grade>"
    )


def response_schema(ids: list[str]) -> dict:
    item = {
        "type": "object",
        "additionalProperties": False,
        "required": ["id", "evidence", "rationale", "verdict", "failure_type"],
        "properties": {
            "id": {"type": "string", "enum": ids},
            "evidence": {"type": "string"},
            "rationale": {"type": "string"},
            "verdict": {"type": "string", "enum": ["PASS", "PARTIAL", "FAIL"]},
            "failure_type": {"type": "string", "enum": ["none", "omission", "incorrect"]},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["criteria"],
        "properties": {"criteria": {"type": "array", "items": item}},
    }


def parse_json(text: str) -> dict:
    """The JSON object in a reply that may wrap it in a code fence."""
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object in the judge reply")
    return json.loads(text[start : end + 1])


def validate(raw: dict, ids: list[str]) -> dict[str, dict]:
    """Verdicts keyed by criterion id; raises ValueError unless every id appears exactly once."""
    by_id: dict[str, dict] = {}
    for item in raw["criteria"]:
        if item["id"] in by_id:
            raise ValueError(f"criterion {item['id']} graded twice")
        by_id[item["id"]] = item
    missing = [i for i in ids if i not in by_id]
    if missing or len(by_id) != len(ids):
        raise ValueError(f"judge output missing criteria {missing}")
    for item in by_id.values():
        # Keep verdict and failure_type consistent rather than trusting the pair blindly.
        if item["verdict"] == "PASS":
            item["failure_type"] = "none"
        elif item["failure_type"] == "none":
            item["failure_type"] = "omission"
    return by_id


def uniform_verdicts(ids: list[str], verdict: str, rationale: str) -> dict[str, dict]:
    failure = "none" if verdict == "PASS" else "omission"
    return {i: {"id": i, "evidence": "", "rationale": rationale, "verdict": verdict, "failure_type": failure} for i in ids}


# ------------------------------------------------------------------------------------------- one call per provider


def call_openai(model: str, effort: str, user: str, schema: dict) -> tuple[dict, dict]:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=900, max_retries=3)
    response = client.responses.create(
        model=model,
        instructions=JUDGE_INSTRUCTIONS,
        input=user,
        reasoning={"effort": effort},
        text={"format": {"type": "json_schema", "name": "rubric_grades", "schema": schema, "strict": True}},
        store=False,
    )
    usage = response.usage.model_dump(exclude_none=True) if response.usage else {}
    return json.loads(response.output_text), {"response_id": response.id, "usage": usage}


def call_anthropic(model: str, effort: str, user: str, schema: dict) -> tuple[dict, dict]:
    from anthropic import Anthropic

    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=4, timeout=900)
    with client.messages.stream(
        model=model,
        max_tokens=32000,
        system=JUDGE_INSTRUCTIONS,
        messages=[{"role": "user", "content": user}],
        thinking={"type": "adaptive"},
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    ) as stream:
        message = stream.get_final_message()
    if message.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"judge stopped with {message.stop_reason}")
    text = "".join(b.text for b in message.content if b.type == "text")
    return parse_json(text), {"response_id": message.id, "usage": message.usage.model_dump(exclude_none=True)}


def call_xai(model: str, effort: str, user: str, schema: dict) -> tuple[dict, dict]:
    from openai import BadRequestError, OpenAI

    client = OpenAI(api_key=os.environ["XAI_API_KEY"], base_url=XAI_BASE_URL, max_retries=4, timeout=900)

    def create(structured: bool, with_effort: bool):
        content = user if structured else user + JSON_ONLY + json.dumps(schema)
        kwargs = {"model": model, "input": [{"role": "system", "content": JUDGE_INSTRUCTIONS}, {"role": "user", "content": content}]}
        if with_effort:
            kwargs["reasoning"] = {"effort": effort}
        if structured:
            kwargs["text"] = {"format": {"type": "json_schema", "name": "rubric_grades", "schema": schema, "strict": True}}
        return client.responses.create(**kwargs)

    # Not every Grok model takes a reasoning effort or a strict schema; drop them one at a time.
    last: Exception | None = None
    for structured, with_effort in ((True, True), (True, False), (False, True), (False, False)):
        try:
            response = create(structured, with_effort)
        except BadRequestError as e:
            last = e
            continue
        usage = response.usage.model_dump(exclude_none=True) if response.usage else {}
        meta = {"response_id": response.id, "usage": usage, "structured": structured, "effort_sent": with_effort}
        return parse_json(response.output_text), meta
    raise RuntimeError(f"xAI rejected every request form: {last!r}")


CALLERS = {"openai": call_openai, "anthropic": call_anthropic, "xai": call_xai}


def grade_with(judge: str, task: dict, answer: str, effort: str) -> tuple[dict[str, dict], dict]:
    """One judge's verdicts on one answer, retried; raises RuntimeError after the last attempt."""
    provider, model = judge.split("/", 1)
    ids = [c["id"] for c in task["criteria"]]
    last: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            raw, meta = CALLERS[provider](model, effort, build_input(task, answer), response_schema(ids))
            return validate(raw, ids), {**meta, "attempts": attempt}
        except Exception as e:  # noqa: BLE001 - any failure is retried, then surfaced
            last = e
            print(f"{judge}: attempt {attempt} failed: {e!r}", file=sys.stderr)
            time.sleep(5 * attempt)
    raise RuntimeError(f"{judge} failed after {MAX_ATTEMPTS} attempts: {last!r}")


def panel_from_env() -> tuple[list[str], list[str]]:
    """(judges to call, judges left out for a missing key)."""
    panel = [j.strip() for j in (os.environ.get("JUDGE_PANEL") or DEFAULT_PANEL).split(",") if j.strip()]
    for j in panel:
        if j.split("/", 1)[0] not in CALLERS:
            raise ValueError(f"unsupported judge {j!r}; providers: {sorted(CALLERS)}")
    have = [j for j in panel if os.environ.get(KEYS[j.split("/", 1)[0]])]
    return have, [j for j in panel if j not in have]


def grade(task: dict, answer: str, judges: list[str], effort: str, dry_run: bool = False) -> dict:
    """The full grading record for one answer: every judge's verdicts, the panel's verdicts and the score."""
    ids = [c["id"] for c in task["criteria"]]
    if not answer.strip():
        per_judge = {"none": (uniform_verdicts(ids, "FAIL", "No answer was produced."), {"skipped": "empty answer"})}
    elif dry_run:
        per_judge = {"none": (uniform_verdicts(ids, "PASS", "JUDGE_DRY_RUN: not actually graded."), {"skipped": "dry run"})}
    else:
        with ThreadPoolExecutor(len(judges)) as pool:
            futures = {j: pool.submit(grade_with, j, task, answer, effort) for j in judges}
            per_judge = {j: f.result() for j, f in futures.items()}
    criteria = []
    for c in task["criteria"]:
        votes = {j: v[c["id"]] for j, (v, _) in per_judge.items()}
        panel = majority(list(votes.values()))
        criteria.append({
            "id": c["id"], "weight": c["weight"], "label": WEIGHT_LABELS[c["weight"]], "criterion": c["text"], "source": c.get("source"),
            **{k: panel[k] for k in ("verdict", "failure_type", "evidence", "rationale")},
            "judges": {j: {k: v[k] for k in ("verdict", "failure_type", "evidence", "rationale")} for j, v in votes.items()},
        })
    return {
        "task": task["task"],
        "judges": {j: meta for j, (_, meta) in per_judge.items()},
        "answer_chars": len(answer),
        **score(criteria),
        "criteria": criteria,
    }


def main() -> int:
    task = load_task()
    answer = read_answer()
    effort = os.environ.get("JUDGE_REASONING_EFFORT") or "high"
    dry_run = bool(os.environ.get("JUDGE_DRY_RUN"))
    judges, missing = panel_from_env()
    if dry_run:  # no judge is called, so none is missing
        judges, missing = [], []
    if answer.strip() and not dry_run and not judges:
        print("no judge has an API key (OPENAI_API_KEY, ANTHROPIC_API_KEY, XAI_API_KEY); cannot grade.", file=sys.stderr)
        return 1
    try:
        grading = grade(task, answer, judges, effort, dry_run)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 1
    grading["panel"] = {"judges": judges, "left_out": missing, "degraded": bool(missing), "reasoning_effort": effort, "dry_run": dry_run}
    if missing:
        print(f"degraded panel: no key for {', '.join(missing)}", file=sys.stderr)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "grading.json").write_text(json.dumps(grading, indent=2))
    (OUT_DIR / "reward.json").write_text(json.dumps(reward_dict(grading)))
    print(f"{task['task']}: {grading['outcome']} (rubric score {grading['rubric_score']:.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
