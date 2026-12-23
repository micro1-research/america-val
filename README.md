# America.val

America.val measures how completely AI models answer the questions people in the United States ask about the
government services they rely on: Medicare, passports, veterans' benefits and federal student aid. Each task is a
question written the way a member of the public would ask it, a reference answer written by a domain expert, and a
weighted rubric that breaks a complete answer into separate points, most of them tied to an official .gov page. A model
answers in a single turn with web search, and a panel of three judge models from different providers grades the answer
against the rubric.

The headline metric is the **Trusted Answer Rate**: the share of answers that make every Critical point and earn at
least 90% of the rubric's points. Trusted is a completeness threshold on an expert-written rubric, graded by
model judges against official guidance as written in late 2026. It does not mean an answer has been verified or
is safe to act on without checking the official source.

This repository is the runner: it downloads the tasks from Hugging Face, has a model answer them with
[Harbor](https://github.com/laude-institute/harbor), grades the answers with the judge panel and computes the metrics
of the benchmark report. The tasks live in the dataset
[`micro1-inc/AmericaVal`](https://huggingface.co/datasets/micro1-inc/AmericaVal). The benchmark report: [www.micro1.ai/benchmarks/america-val](https://www.micro1.ai/benchmarks/america-val).

## Leaderboard

Trusted Answer Rate, open web search, three attempts per question, December 2026. The public set is the 32 tasks on
Hugging Face, the ones you can run; the full benchmark adds 68 held-out tasks.

| Model | Full benchmark (100) | 95% interval (full) | Public set (32) | Rubric score (public set) |
| --- | ---: | ---: | ---: | ---: |
| Gemini 4 Neon | 71.3% | 64.0 to 78.7 | 71.9% | 93.4% |
| Grok 4.7 | 63.3% | 55.3 to 71.0 | 62.5% | 91.8% |
| Claude Fable 5.2 | 54.3% | 46.3 to 62.3 | 55.2% | 89.3% |
| GPT-6.2 Astra | 47.3% | 38.3 to 56.0 | 45.8% | 86.6% |

The dataset's `leaderboard.csv` has the same numbers, with the held-out set as a separate column.

The public set was selected, not drawn at random: among tasks with clean rubrics, it was chosen to follow the full
benchmark's mix and so that these four models score on it as on all 100. Their close public-set scores are therefore
by construction, and other models may score differently on it; the dataset card's "How the public set was chosen"
gives the rules.

## Quick start

Prerequisites: Python 3.12 or later and Docker (or Colima), running.

```bash
git clone https://github.com/micro1-research/america-val && cd america-val
python -m venv .venv && source .venv/bin/activate
pip install -e .                      # the runner, Harbor 0.18 and the provider SDKs
cp .env.example .env                  # fill in the API keys you need
america-val fetch                     # the 32 public tasks (dataset tag v1.0) into ./benchmark
america-val preflight --leaderboard --build
```

`preflight` checks Harbor, Docker, the dataset and the keys; `--build` builds one task image and grades its reference
answer with the judges in dry-run mode (no API calls).

## Running the leaderboard models

```bash
america-val run --leaderboard                       # the four models x 32 tasks x 3 attempts, answered and graded
america-val metrics --job jobs/<job name>           # the metrics, beside the published public-set results
```

- `run` starts one Harbor job with the leaderboard settings: three attempts per task, open web search with an
  instruction to rely on official .gov websites, high reasoning effort. `--leaderboard` runs the four models in
  `configs/models.toml`; `--model` (repeatable) runs any one of them by alias, or any `provider/model` id from
  Anthropic, OpenAI, xAI or Google. `--no-search` and `--restrict` run the closed-book and .gov-allowlist conditions;
  `--oracle` grades the expert reference answers.
- Each answer is graded inside its task container by GPT-5.4, Claude Opus 5.5 and Grok 4.6, by majority per
  criterion. The model-under-test's key and the three judge keys go in `.env`.
- `metrics` writes `jobs/<job>/america_val_metrics/`: `leaderboard.md` and `.csv`, `summary.json` (every metric
  below) and `per_answer.csv`, and prints the published public-set results beside this run's. It keeps three graded
  answers per model and question (the first ones, when a main job and re-run jobs are combined), leaves out dry-run
  grades, and compares with the published numbers only for models with three graded answers on all 32 questions.

Runs are not deterministic (model sampling, live web search, judge models) and official pages change, so expect
results close to the published ones rather than identical: on 32 questions, the 95% interval of a Trusted Answer Rate
is about 25 to 30 points wide.

## Metrics

- **Rubric score** of an answer = points earned / points available on its Critical (3 points) and Required (2 points)
  criteria; a partly met criterion earns half. Nice-to-have criteria are graded but never scored.
- **Outcome** of an answer, read top to bottom: *Critical error* (a Critical point contradicted), *Incomplete* (a
  Critical point missing or partly met, or a rubric score under 75%), *Trusted* (every Critical point met and a rubric
  score of 90% or more), *Partial* (every Critical point met, 75% to 89%).
- **Trusted Answer Rate** of a model = for each question, the share of its attempts that are Trusted, averaged over
  questions, with a 95% bootstrap interval over questions.
- Also: the rubric score, the share of answers that meet every Critical point, the outcome shares and results by
  service area (all averaged over a question's attempts first, then over questions), consistency across attempts, and
  paired differences between models with bootstrap intervals.

[docs/scoring.md](docs/scoring.md) states every rule and formula.

## Benchmark coverage

100 questions, 25 in each of four service areas (federal student aid, Medicare, passports, veterans' benefits),
covering five capabilities: conditional policy reasoning, procedural navigation, multi-source synthesis, ambiguity
or clarification, and edge cases or false premises. Some questions leave out a fact the answer depends on. The public
set on Hugging Face holds 32 of them, 8 per area, selected to be diverse and, using the leaderboard models' results,
to score like the full set (see above); the other 68 are held out. The leaderboard in the dataset card reports both.

## The task dataset

Each entry of the dataset is a complete Harbor task:

| Path | Role |
| --- | --- |
| `task.toml` | Harbor task definition: metadata (area, subtopic, capability, complexity, criterion counts) and verifier settings |
| `instruction.md` | the question, exactly as the model receives it |
| `environment/Dockerfile` | the container the verifier runs in |
| `solution/reference_answer.md`, `solve.sh` | the expert's reference answer and the oracle that submits it |
| `tests/rubric.json` | the question, reference answer, criteria and sources |
| `tests/judge.py`, `scoring.py`, `test.sh` | the judge panel and scoring rules, identical to `src/america_val/verifier/` |

[docs/tasks.md](docs/tasks.md) describes the tasks, the rubric labels and the naming.

## Documentation

- [docs/tasks.md](docs/tasks.md): the questions, rubrics, coverage and task layout.
- [docs/scoring.md](docs/scoring.md): the judge panel, the scoring rules and every metric.
- [docs/running.md](docs/running.md): commands, keys, run conditions, the answering agent, a job's files.
- `configs/models.toml` and `configs/protocol.toml`: the leaderboard models and the protocol constants.

## Repository map

```
configs/              leaderboard models and protocol constants
docs/                 tasks, scoring and running guides
src/america_val/     agent.py and providers.py (answering), gov.py (.gov lists and audit), verifier/ (judge panel and
                      scoring, shipped in every task), metrics.py, dataset.py, cli.py
tests/                offline tests: no Docker, no API calls
benchmark/ jobs/ .env created locally, never committed
```

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset is released separately under
CC BY 4.0.
