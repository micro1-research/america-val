# Running America.val

## Prerequisites

- Python 3.12 or later
- Docker (or Colima), running: each task's verifier runs in a small container
- API keys for the models you run and for the judges (below)

```bash
git clone https://github.com/micro1-research/america-val && cd america-val
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # the runner, Harbor 0.18 and the provider SDKs
cp .env.example .env             # fill in the keys
america-val fetch                # the public tasks from Hugging Face (tag v1.0) into ./benchmark
america-val preflight --leaderboard --build
```

`preflight` checks Harbor, Docker, the dataset (every task complete, no Git LFS pointer files) and the keys; `--build`
also builds one task image and grades its reference answer with the judges in dry-run mode, which needs no API key.

**Keys.** The answering agent needs the key of the model's provider: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
`XAI_API_KEY`, or `GEMINI_API_KEY` (`GOOGLE_API_KEY` also works; `GOOGLE_GENAI_USE_VERTEXAI=true` uses Vertex AI with
your application default credentials). The judge panel needs `OPENAI_API_KEY` (GPT-5.4), `ANTHROPIC_API_KEY` (Claude
Opus 5.5) and `XAI_API_KEY` (Grok 4.6). Keys are read from `.env`, and the process environment wins over the file.

**Troubleshooting.** If `america-val` fails with `ModuleNotFoundError` right after a successful install on macOS, the
virtual environment's `.pth` files may carry the hidden flag (folders synced by iCloud get it) and Python 3.13 skips
hidden `.pth` files: `chflags -R nohidden .venv` fixes it. The runner also puts `src/` on `PYTHONPATH` for Harbor.

## Commands

| Command | What it does | Main options |
| --- | --- | --- |
| `america-val fetch` | downloads the dataset into `./benchmark` | `--revision v1.0`, `--dest DIR`, `--pattern GLOB` |
| `america-val preflight` | checks Harbor, Docker, the dataset and the keys | `--leaderboard`, `--model M`, `--build`, `--no-docker`, `--no-keys`, `--no-harbor` |
| `america-val run` | one Harbor job: answers every task with each model, then grades every answer | `--leaderboard`, `--model M` (repeatable), `--tasks GLOB`, `-k 3`, `-n 4`, `--no-search`, `--restrict`, `--oracle`, `--judge-dry-run`, `--job-name`, `--dry-run` |
| `america-val metrics` | the leaderboard and the other metrics of a run, beside the published results | `--job DIR` (repeatable), `--attempts 3`, `--no-compare`, `--out DIR` |

Every command that reads the dataset takes `--dataset DIR` (default `./benchmark`, or `$AMERICA_VAL_DIR`).

`--leaderboard` selects the four models in `configs/models.toml`. `--model` takes one of their aliases
(`gemini-4-neon`, `grok-4-7`, `claude-fable-5-2`, `gpt-6-2-astra`) or any `provider/model` id with a supported
provider: `anthropic`, `openai`, `xai`, `google`.

## Running the leaderboard models

```bash
america-val run --leaderboard
america-val metrics --job jobs/<job name>
```

`run` starts one Harbor job with the leaderboard settings: three attempts per task, open web search, high reasoning
effort, four trials at a time, and up to two retries of a trial that raised an error. `--dry-run` prints the Harbor
command without running it. `metrics` prints the run's leaderboard and then, from the dataset's `leaderboard.csv`, the
published Trusted Answer Rate and rubric score on the public set beside each model's.

The comparison needs the published protocol: three graded answers per model on each of the 32 public questions. If
some trials failed, re-run those questions in a second job and pass both, the main job first:
`america-val metrics --job jobs/<main job> --job jobs/<re-run job>`. `metrics` keeps the first three graded answers per
model and question in that order and leaves out the rest, so a re-run cannot add attempts.

Runs are not deterministic (model sampling, live web search, judge models), and official pages change, so expect
results close to the published ones rather than identical. The 95% intervals give the scale of run-to-run noise on this
many questions.

**Size of a run.** One model on the public set is 32 tasks × 3 attempts = 96 answers, each graded by three judges
(288 judge calls); `--leaderboard` is four times that.

## Other conditions

- `--no-search`: no web tools, with the same system prompt minus the sentence about them; the model answers from what
  it already knows.
- `--restrict`: web search limited to official sites where the provider supports a domain allowlist. Anthropic and
  OpenAI get a list of 51 federal .gov domains (`gov.py`); xAI accepts at most five domains, so Grok gets a five-domain
  list for the task's service area; Gemini's search takes no allowlist and always runs open. The system prompt then
  states the restriction as a property of the tools.
- `--oracle`: submits each task's expert reference answer instead of a model's; a check on the rubrics and the judges.
- `--judge-dry-run`: the verifier passes every criterion without calling a judge. It tests the pipeline with no judge
  cost, but the models still answer and their API calls are billed (use `--oracle` with it for a run with no API
  calls). Its grades are placeholders: `metrics` leaves them out.
- `--tasks 'medicare-*'`: a subset of tasks by name.

## The answering agent

`src/america_val/agent.py` is a Harbor agent that runs on the host and calls the provider's API directly, so every
model gets the same system prompt (`src/america_val/prompts/`) and the question as a single user turn. It uses the
provider's own web tools:

| Provider | API | Web tools |
| --- | --- | --- |
| Anthropic | Messages, adaptive thinking | `web_search_20260209` and `web_fetch_20260209` |
| OpenAI | Responses | `web_search` |
| xAI | Responses | `web_search` |
| Google | Gemini | Google Search grounding and URL context |

Limits (agent kwargs, `--ak key=value` in Harbor): `max_searches` 20, `max_fetches` 20, `max_continuations` 8 (Claude's paused
server-tool turns resumed), `max_tokens` 64000, `effort` high. The agent writes the final answer to `/app/answer.md` in the task
container; citations the provider returns are rendered as numbered links or a sources list. In the agent's log folder
it also writes `answer.md`, `trajectory.json` (the raw responses), `tool_log.jsonl` and `gov_audit.json` (every URL the
model consulted or cited, flagged when it is not a .gov page).

## A job's files

```
jobs/<job>/
  <task>__<id>/
    result.json                 Harbor's trial result: timings, tokens, exceptions
    agent/                      answer.md, trajectory.json, tool_log.jsonl, gov_audit.json
    verifier/grading.json       the panel's and every judge's verdicts, the score and outcome
    verifier/reward.json        reward (Trusted), rubric score, outcome
  america_val_metrics/         written by `america-val metrics`: leaderboard.md, leaderboard.csv, summary.json, per_answer.csv
```

A trial without a grade (a provider or judge error that outlasted the retries) is listed in `summary.json` under
`errors` and left out of the metrics. Re-run those tasks into a second job and pass both: `america-val metrics --job
jobs/<first> --job jobs/<second>`.

## Running the tasks with Harbor directly

```bash
harbor run -p benchmark/tasks -a america_val.agent:AmericaValAgent -m xai/grok-4.7 -k 3 --env-file .env
```

Harbor must run in the environment where this package is installed, so that it can import the agent. Any other Harbor
agent can answer the tasks as long as it leaves its final answer in `/app/answer.md`.
