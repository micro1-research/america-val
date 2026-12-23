# Grading and metrics

Everything on this page is implemented in `src/america_val/verifier/` (inside each task) and
`src/america_val/metrics.py` (across answers).

## The judge panel

Harbor runs `tests/judge.py` in the task container after the agent has finished. Three judges from different
providers grade the answer:

| Judge | Provider API | Settings |
| --- | --- | --- |
| GPT-5.4 | OpenAI Responses | reasoning effort high, strict JSON schema output |
| Claude Opus 5.5 | Anthropic Messages | adaptive thinking, effort high, JSON schema output |
| Grok 4.6 | xAI Responses | reasoning effort high, JSON schema output (falls back if the model rejects a setting) |

Each judge receives the same instructions and the same input: the question, the expert's reference answer, the rubric
criteria (ids and text, without labels or weights) and the answer. It returns, for every criterion, a verdict (`PASS`,
`PARTIAL` or `FAIL`), a failure type for anything that is not `PASS` (`incorrect`: the answer states something that
contradicts the criterion; `omission`: it is silent, incomplete or vague), the shortest supporting excerpt and a short
rationale. The instructions are in `JUDGE_INSTRUCTIONS` in `judge.py`. Among them: alternatives in a criterion count
(satisfying one is a `PASS`), numbers, amounts, form numbers and deadlines must match, and the rubric is the standard of
correctness, not the judge's own knowledge. The reference answer helps the judge read the criteria; the answer is graded
against the criteria, not against the reference.

A judge's output is checked (every criterion exactly once, consistent verdict and failure type) and the call is retried
up to three times. The three judges run in parallel.

**Majority rule, per criterion.** The verdict at least two judges give wins; if all three differ, the criterion is
`PARTIAL`. A miss counts as a contradiction (`incorrect`) only if at least two judges call it one. With only two
judges, both must agree, else `PARTIAL`.

**Missing keys.** A judge whose API key is not set is left out and `grading.json` marks the grade as degraded
(`panel.degraded`). If no judge has a key, or a judge still fails after its retries, no reward is written and Harbor
records the trial as an error rather than a score of zero. An empty answer is graded `FAIL` on every criterion without
an API call. `JUDGE_DRY_RUN=1` passes every criterion without calling a judge, for pipeline tests only; `grading.json` marks such
grades (`panel.dry_run`) and `america-val metrics` leaves them out.

## Scoring one answer

- A met criterion earns its weight (Critical 3, Required 2), a partly met one half of it.
- **Rubric score** = points earned on Critical and Required criteria / points available on them. Nice-to-have
  criteria are graded and reported but never scored.
- **Outcome**, read from top to bottom:

| Outcome | Rule |
| --- | --- |
| Critical error | a Critical criterion is contradicted |
| Incomplete | a Critical criterion is missing or only partly met, or the rubric score is below 75% |
| Trusted | every Critical criterion is met and the rubric score is 90% or more |
| Partial | every Critical criterion is met and the rubric score is 75% to 89% |

The rubric score is rounded to six decimals before the comparison, so that, for example, 18 of 20 points is exactly 90%.

The verifier writes:

- `verifier/reward.json`: `reward` (1 for a Trusted answer, else 0), `rubric_score`, `critical_met`, and one-hot
  `partial`, `incomplete`, `critical_error`;
- `verifier/grading.json`: the outcome and score, the panel's verdict on every criterion with each judge's verdict,
  evidence and rationale, and the panel's make-up.

## Metrics across answers

`america-val metrics` computes, per model:

| Metric | Definition |
| --- | --- |
| **Trusted Answer Rate** | for each question, the share of the model's attempts that are Trusted; then the mean over questions |
| 95% interval | bootstrap over questions: 10,000 resamples, seed 11, the 2.5th and 97.5th percentiles |
| **Rubric score** | per question the mean rubric score over attempts, then the mean over questions |
| Every Critical point met | per question the share of attempts that meet every Critical criterion, then the mean over questions |
| Outcome shares | per question the share of attempts that are Trusted, Partial, Incomplete or a Critical error, then the mean over questions; the four sum to 1 and the Trusted share is the Trusted Answer Rate |
| Consistency | share of questions where all attempts get the same verdict on Trusted; Trusted on every attempt; Trusted at least once |
| By area | the Trusted Answer Rate over the questions of each service area |
| Paired differences | for each pair of models, the mean per-question difference in Trusted rate with a bootstrap interval; "significant" when the interval excludes zero |

Questions are taken in a fixed order (area, complexity, id) before resampling, so the same grades always give the
same interval. Averaging over attempts first means every question counts once, whatever the number of attempts that
finished.

**Which answers count.** Dry-run grades are left out. When several jobs are passed (the main job first, then re-run
jobs), `metrics` keeps at most three graded answers per model and question, the first ones in the order the jobs are
given and, within a job, in the order the trials started; `--attempts` changes the cap. The published numbers have
exactly three graded answers on each of the 32 public questions, so `metrics` prints them beside a model's only when
its run has the same; otherwise it says which questions fall short.

## The published numbers

The published leaderboard is 1,200 answers: four models, all 100 questions, three attempts each, open web search, high
reasoning effort, December 5 and 6, 2026, graded as described above. The dataset's `leaderboard.csv` gives each model's
Trusted Answer Rate and rubric score on the 32 public questions, the 68 held-out questions and all 100; `america-val
metrics` prints the public-set numbers beside a run's.
