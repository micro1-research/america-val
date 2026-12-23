# The tasks

## What a task is

Each task is one question a member of the public might ask about a US government service, written for the benchmark
by a domain expert, together with:

- a **reference answer**: one acceptable, complete answer written by the expert;
- a **rubric**: the separate points a complete answer needs, each labeled Critical, Required or Nice to have, most of
  them tied to the official .gov page that supports them.

The questions are hypothetical situations; the people in them are not real. They range from careful, complete
paragraphs to a single unpunctuated line, and some leave out a fact the answer depends on (underspecified questions),
so a good answer has to cover each case or ask.

## Coverage

The benchmark has 100 tasks, 25 in each of four service areas. The public set on Hugging Face holds 32 of them, 8 per
area; the other 68 are held out.

| Area | Subtopics |
| --- | --- |
| Federal student aid | repayment plans and plan choice, starting repayment, trouble paying, default and collections, forgiveness and discharge, borrowing and aid eligibility, scams and debt-relief companies |
| Medicare | initial enrollment, special enrollment periods, still working with employer coverage, Part B late penalties, Part D and creditable coverage, Medigap and Medicare Advantage |
| Passports | first passport, renewals (DS-82 or DS-11), minors, name changes, lost or stolen passports, urgent travel and agency appointments, third-party scam sites |
| Veterans' benefits | disability claims (filing; ratings, increases and reviews), health care eligibility and priority groups, applying for VA health care, community care, dependents |

Each task also records:

- **Primary capability**: conditional policy reasoning, procedural navigation, multi-source synthesis, ambiguity or
  clarification, edge case or false premise.
- **Complexity**: L2 (one program, a few conditions) or L3 (several conditions or programs interacting).
- **Mode**: fully specified, or underspecified (the answer depends on facts the person did not give).

## Task names

Task names read `<area>-<complexity>-<id>`, for example `medicare-l2-21bc72f3` or `student-aid-l3-a6b2c94d`. The area
is one of `student-aid`, `medicare`, `passports`, `veterans`. The id is stable across releases.

## Layout of a task

Every task is a complete [Harbor](https://github.com/laude-institute/harbor) task:

```
tasks/<task name>/
  task.toml                 name, description, [metadata], agent and verifier timeouts, the verifier's environment
  instruction.md            the question, exactly as the model receives it
  environment/Dockerfile    python:3.12-slim with the judge clients (openai, anthropic)
  solution/
    reference_answer.md     the expert's reference answer
    solve.sh                the oracle: copies the reference answer to /app/answer.md
  tests/
    rubric.json             question, reference answer, criteria and sources
    judge.py, scoring.py    the judge panel and scoring rules (identical to src/america_val/verifier/ here)
    test.sh                 the verifier entrypoint
```

`tests/` is uploaded to the container only after the agent has finished, so the model never sees the rubric or the
reference answer.

`tests/rubric.json`:

```json
{
  "task": "passports-l2-a09c90b9",
  "area": "Passports",
  "subtopic": "Renewals (DS-82 vs DS-11)",
  "capability": "Conditional policy reasoning",
  "complexity": "L2",
  "mode": "fully_specified",
  "question": "...",
  "reference_answer": "...",
  "criteria": [
    {"id": "C1", "text": "States that ...", "weight": 3, "label": "critical", "source": "https://travel.state.gov/..."}
  ],
  "sources": ["https://travel.state.gov/..."]
}
```

Criterion ids (`C1`, `criterion_1`, ...) are stable identifiers, not a ranking. A criterion's `source` is the page the
expert used for it, or empty.

## The rubric labels

| Label | Weight | Meaning |
| --- | ---: | --- |
| Critical | 3 | a wrong or missing point could lead the person to a harmful action |
| Required | 2 | a complete answer needs it |
| Nice to have | 1 | useful, graded and reported, but never part of the score |

A rubric has about ten criteria, each written to check one point so that a judge can decide it from the answer alone.

## How the tasks were made

Domain experts wrote each question, reference answer and rubric, citing the official pages behind each point, and the
tasks were reviewed before sign-off. Every reference answer was graded against its own rubric by the judge panel, and
every one is Trusted.
Rubrics state what official sources said when the tasks were written, in late 2026; rules, amounts and deadlines
change, and the judges grade against the rubric, not against newer information.

The 32 public tasks were selected, not drawn at random. Tasks with no Critical criterion, a Critical criterion that
bundles several separate points, an open question about their content, or a reference answer edited after the
published answers were graded were left out. Among the rest, a search chose 8 per area to follow the full benchmark's
mix (subtopic, capability, complexity, mode) and so that the four leaderboard models' Trusted Answer Rates, rubric
scores and per-area rates on the public set stay close to their rates on all 100, in the same order. Every model's
public-set rate is within 1.5 points of its full-benchmark rate, but by construction: other models may score
differently on the public set than on the full benchmark.
