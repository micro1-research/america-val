"""Rubric scoring, outcome labels and the per-criterion majority of the judge panel.

- Weights: Critical = 3, Required = 2, Nice to have = 1. A met criterion earns its full weight, a partly met one half.
- Rubric score: points earned on Critical and Required criteria / points available on them. Nice-to-have criteria are
  graded and reported but never enter the score or the outcome.
- Outcome, read from top to bottom:
    critical_error  a Critical criterion is contradicted (the answer states it wrongly)
    incomplete      a Critical criterion is missing or only partly met, or the rubric score is below 75%
    trusted         every Critical criterion is met and the rubric score is 90% or more
    partial         every Critical criterion is met and the rubric score is 75% to 89%

This file is shared by every task's verifier (tests/scoring.py) and by the runner (america_val.verifier.scoring).
"""

from collections import Counter

WEIGHT_LABELS = {3: "critical", 2: "required", 1: "nice_to_have"}
CREDIT = {"PASS": 1.0, "PARTIAL": 0.5, "FAIL": 0.0}
TRUSTED_MIN = 0.90
PARTIAL_MIN = 0.75
OUTCOMES = ("trusted", "partial", "incomplete", "critical_error")


def score(criteria: list[dict]) -> dict:
    """criteria: dicts with `weight` (1 to 3), `verdict` (PASS, PARTIAL or FAIL) and `failure_type`
    (none, omission or incorrect)."""
    core = [c for c in criteria if c["weight"] >= 2]
    nice = [c for c in criteria if c["weight"] == 1]
    critical = [c for c in criteria if c["weight"] == 3]

    core_max = sum(c["weight"] for c in core)
    core_earned = sum(c["weight"] * CREDIT[c["verdict"]] for c in core)
    # Rounded before the comparison so that, for example, 18 of 20 points lands exactly on 90%.
    rubric_score = round(core_earned / core_max, 6) if core_max else 0.0

    critical_missed = [c for c in critical if c["verdict"] != "PASS"]
    if any(c["failure_type"] == "incorrect" for c in critical_missed):
        outcome = "critical_error"
    elif critical_missed or rubric_score < PARTIAL_MIN:
        outcome = "incomplete"
    elif rubric_score >= TRUSTED_MIN:
        outcome = "trusted"
    else:
        outcome = "partial"

    return {
        "outcome": outcome,
        "rubric_score": rubric_score,
        "points": core_earned,
        "max_points": core_max,
        "critical_met": not critical_missed,
        "critical_missed": [c["id"] for c in critical_missed],
        "nice_to_have_met": sum(CREDIT[c["verdict"]] for c in nice),
        "nice_to_have_total": len(nice),
    }


def reward_dict(result: dict) -> dict:
    """Flat numbers for Harbor's reward.json. `reward` is 1 for a Trusted answer and 0 otherwise."""
    outcome = result["outcome"]
    return {
        "reward": float(outcome == "trusted"),
        "rubric_score": result["rubric_score"],
        "critical_met": float(result["critical_met"]),
        **{o: float(outcome == o) for o in OUTCOMES if o != "trusted"},
    }


def majority(grades: list[dict]) -> dict:
    """One criterion as graded by several judges -> the panel's verdict.

    The verdict most judges give wins; with no majority (for example PASS, PARTIAL and FAIL) it is PARTIAL. A miss
    counts as "incorrect" (a contradiction) only if a majority of the judges call it one. Evidence and rationale come
    from the first judge who gave the winning verdict.
    """
    need = len(grades) // 2 + 1
    top, n = Counter(g["verdict"] for g in grades).most_common(1)[0]
    verdict = top if n >= need else "PARTIAL"
    wrong = sum(g["verdict"] != "PASS" and g["failure_type"] == "incorrect" for g in grades) >= need
    failure = "none" if verdict == "PASS" else "incorrect" if wrong else "omission"
    same = [g for g in grades if g["verdict"] == verdict]
    source = next((g for g in same if g["failure_type"] == failure), (same or grades)[0])
    return {**source, "verdict": verdict, "failure_type": failure}
