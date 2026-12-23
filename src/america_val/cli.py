"""`america-val`: fetch, preflight, run, metrics."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from america_val import __version__, paths
from america_val import dataset as ds
from america_val import metrics as M

AGENT = "america_val.agent:AmericaValAgent"
JUDGE_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "xai": "XAI_API_KEY"}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_toml(name: str) -> dict:
    return tomllib.loads((paths.configs_dir() / name).read_text())


def load_env(env_file: Path | None) -> dict[str, str]:
    """The process environment plus KEY=value lines from .env (the file does not override what is already set)."""
    env = dict(os.environ)
    if env_file and env_file.is_file():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.split(" #", 1)[0].strip().strip('"').strip("'")
            if value and key.strip() not in env:
                env[key.strip()] = value
    return env


def resolve_model(name: str, registry: dict) -> tuple[str, str]:
    """(provider/model id, display name) for an alias or an id."""
    models = registry.get("models", {})
    if name in models:
        return models[name]["id"], models[name].get("display", name)
    for m in models.values():
        if m["id"] == name:
            return m["id"], m.get("display", name)
    if "/" not in name:
        raise SystemExit(f"unknown model {name!r}: use an alias from configs/models.toml ({', '.join(models)}) or provider/model")
    provider = name.split("/", 1)[0]
    if provider not in registry.get("providers", {}):
        raise SystemExit(f"unsupported provider {provider!r}; use one of {', '.join(registry.get('providers', {}))}")
    return name, name


def missing_model_keys(model_id: str, registry: dict, env: dict) -> list[str]:
    provider = model_id.split("/", 1)[0]
    if provider == "google" and env.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true"):
        return []
    keys = registry["providers"][provider]["env_keys"]
    return [] if any(env.get(k) for k in keys) else [" or ".join(keys)]


def missing_judge_keys(panel: str, env: dict) -> list[str]:
    return [JUDGE_KEYS[j.split("/", 1)[0]] for j in panel.split(",") if not env.get(JUDGE_KEYS[j.split("/", 1)[0]])]


def harbor_bin() -> str:
    """Harbor from the same environment as this package (so it can import the agent), else from the PATH."""
    local = Path(sys.executable).parent / "harbor"
    found = str(local) if local.exists() else (os.environ.get("HARBOR_BIN") or shutil.which("harbor"))
    if not found:
        raise SystemExit("harbor not found: `pip install -e .` installs it next to this package")
    return found


def harbor_env(env: dict) -> dict:
    """Harbor imports the agent on the host; put src/ on PYTHONPATH so it is found even without an install."""
    out = dict(env)
    out["PYTHONPATH"] = os.pathsep.join(p for p in (str(paths.src_dir()), env.get("PYTHONPATH", "")) if p)
    return out


# ---- commands ---------------------------------------------------------------------------------------------------- #
def cmd_fetch(args) -> int:
    dest = ds.fetch(Path(args.dest) if args.dest else None, args.revision, args.pattern)
    tasks = ds.load(dest)
    problems = ds.validate(tasks)
    log(f"fetched {len(tasks)} tasks into {dest}")
    for p in problems[:20]:
        log(f"problem: {p}")
    return 1 if problems else 0


def cmd_preflight(args) -> int:
    ok = True
    env = load_env(Path(args.env_file))
    protocol = load_toml("protocol.toml")
    registry = load_toml("models.toml")
    if not args.no_harbor:
        try:
            r = subprocess.run([harbor_bin(), "--version"], capture_output=True, text=True)
            log(f"harbor: {(r.stdout or r.stderr).strip() or 'found'}")
            ok &= r.returncode == 0
        except SystemExit as e:
            log(f"harbor: {e}")
            ok = False
    if not args.no_docker:
        docker = shutil.which("docker")
        r = subprocess.run([docker, "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True) if docker else None
        if r is not None and r.returncode == 0:
            log(f"docker: server {r.stdout.strip()} reachable")
        else:
            log("docker: not reachable (is Docker running? set DOCKER_HOST for a non-default socket)")
            ok = False
    try:
        tasks = ds.load(args.dataset)
        problems = ds.validate(tasks)
        log(f"dataset: {len(tasks)} tasks at {ds.tasks_dir(args.dataset)}" + (", ok" if not problems else f", {len(problems)} problem(s)"))
        for p in problems[:20]:
            log(f"  {p}")
        ok &= bool(tasks) and not problems
    except FileNotFoundError as e:
        log(f"dataset: {e}")
        tasks, ok = [], False
    if not args.no_keys:
        missing = missing_judge_keys(protocol["grading"]["panel"], env)
        log("judge panel keys: " + ("ok" if not missing else f"missing {', '.join(missing)} (that judge is left out and grades are marked degraded)"))
        ok &= len(missing) < 3
        for name in selected_models(args, registry):
            model_id, display = resolve_model(name, registry)
            miss = missing_model_keys(model_id, registry, env)
            log(f"model {display} ({model_id}): " + ("key ok" if not miss else f"missing {', '.join(miss)}"))
            ok &= not miss
    if args.build and tasks:
        job = f"preflight-oracle-{dt.datetime.now():%Y%m%d-%H%M%S}"
        argv = [harbor_bin(), "run", "-p", str(ds.tasks_dir(args.dataset)), "-a", "oracle", "-i", tasks[0].name,
                "--ve", "JUDGE_DRY_RUN=1", "-o", str(paths.jobs_dir()), "--job-name", job, "-y"]
        log("building one task image and grading the reference answer with the judges in dry-run (no API calls):")
        log("  " + shlex.join(argv))
        rc = subprocess.run(argv, env=harbor_env(env)).returncode
        graded = list((paths.jobs_dir() / job).glob("*/verifier/reward.json"))
        log(f"image build and dry-run grade: {'ok' if rc == 0 and graded else 'FAILED'}")
        ok &= rc == 0 and bool(graded)
    log("preflight: " + ("all checks passed" if ok else "problems found"))
    return 0 if ok else 1


def selected_models(args, registry: dict) -> list[str]:
    """--leaderboard adds every model in configs/models.toml to the --model list."""
    names = list(args.model or [])
    if getattr(args, "leaderboard", False):
        names += [m for m in registry.get("models", {}) if m not in names]
    return names


def run_argv(args, registry: dict, protocol: dict) -> tuple[list[str], str]:
    tasks_dir = ds.tasks_dir(args.dataset)
    job = args.job_name or f"run-{dt.datetime.now():%Y%m%d-%H%M%S}"
    defaults = registry.get("defaults", {})
    argv = [harbor_bin(), "run", "-p", str(tasks_dir), "-o", str(paths.jobs_dir()), "--job-name", job]
    if args.oracle:
        argv += ["-a", "oracle"]
    else:
        argv += ["-a", AGENT]
        for name in selected_models(args, registry):
            argv += ["-m", resolve_model(name, registry)[0]]
        kwargs = {"effort": args.effort or defaults.get("effort", "high"),
                  "restrict": "true" if args.restrict else str(defaults.get("restrict", False)).lower(),
                  "search": "false" if args.no_search else str(defaults.get("search", True)).lower()}
        for k, v in kwargs.items():
            argv += ["--ak", f"{k}={v}"]
    for t in ds.load(args.dataset, args.tasks or None) if args.tasks else []:
        argv += ["-i", t.name]
    k = args.k if args.k is not None else protocol["rollouts"]["attempts_per_task"]
    n = args.n if args.n is not None else protocol["rollouts"]["n_concurrent"]
    retries = args.retries if args.retries is not None else protocol["rollouts"]["max_retries"]
    argv += ["-k", str(k), "-n", str(n), "-r", str(retries)]
    if Path(args.env_file).is_file():
        argv += ["--env-file", str(Path(args.env_file).resolve())]
    if args.judge_dry_run:
        argv += ["--ve", "JUDGE_DRY_RUN=1"]
    argv += ["-y"]
    return argv, job


def cmd_run(args) -> int:
    env = load_env(Path(args.env_file))
    registry, protocol = load_toml("models.toml"), load_toml("protocol.toml")
    if not args.oracle and not selected_models(args, registry):
        raise SystemExit("pass --leaderboard (the four leaderboard models), --model (repeatable), or --oracle")
    tasks = ds.load(args.dataset, args.tasks or None)
    if not tasks:
        raise SystemExit("no tasks selected")
    problems = ds.validate(tasks)
    if problems:
        raise SystemExit(f"{len(problems)} dataset problem(s), first: {problems[0]}; run `america-val preflight`")
    if not args.judge_dry_run:
        missing = missing_judge_keys(protocol["grading"]["panel"], env)
        if len(missing) == 3:
            raise SystemExit("no judge key set (OPENAI_API_KEY, ANTHROPIC_API_KEY, XAI_API_KEY); see .env.example")
        if missing:
            log(f"warning: missing {', '.join(missing)}; grades will come from a smaller panel and be marked degraded")
    elif not args.oracle:
        log("judge dry run: no judge is called and every criterion passes, but the models still answer and their API calls "
            "are billed; metrics leaves these grades out")
    for name in [] if args.oracle else selected_models(args, registry):
        model_id, _ = resolve_model(name, registry)
        miss = missing_model_keys(model_id, registry, env)
        if miss:
            raise SystemExit(f"{model_id}: missing {', '.join(miss)} (see .env.example)")
    argv, job = run_argv(args, registry, protocol)
    log(f"{len(tasks)} tasks; job {paths.jobs_dir() / job}")
    log(shlex.join(argv))
    if args.dry_run:
        return 0
    rc = subprocess.run(argv, env=harbor_env(env)).returncode
    log(f"\nnext: america-val metrics --job {paths.jobs_dir() / job}")
    return rc


def cmd_metrics(args) -> int:
    answers, left_out = M.load_jobs([Path(j) for j in args.job])
    errors = [e for e in left_out if e["reason"] == "error"]
    dry = [e for e in left_out if e["reason"] == "dry_run"]
    answers, dropped = M.cap_attempts(answers, args.attempts)
    if not answers:
        raise SystemExit("no graded answers found in " + ", ".join(args.job)
                         + (f" ({len(dry)} dry-run grade(s) left out: they are not real grades)" if dry else ""))
    out = Path(args.out) if args.out else Path(args.job[0]) / "america_val_metrics"
    summary = M.summarize(answers)
    summary["errors"] = errors
    summary["dry_run_left_out"] = dry
    summary["extra_attempts_left_out"] = [{"job": a.job, "trial": a.attempt, "task": a.task, "model": a.model} for a in dropped]
    M.write(summary, answers, out)
    log(M.report_text(summary))
    if errors:
        log(f"\n{len(errors)} trial(s) without a grade (errors; re-run them): see {out / 'summary.json'}")
    if dry:
        log(f"\n{len(dry)} dry-run grade(s) left out: with --judge-dry-run no judge is called and every criterion passes.")
    if dropped:
        log(f"\n{len(dropped)} graded answer(s) beyond {args.attempts} per model and question left out (the later ones in job order; "
            "--attempts changes the cap): see summary.json")
    reference = ds.tasks_dir(args.dataset).parent / "leaderboard.csv"
    if not args.no_compare and reference.is_file():
        try:
            n_public = len(ds.load(args.dataset))
        except FileNotFoundError:
            n_public = 32
        text = M.comparison_text(summary, M.load_reference(reference), n_public)
        if text:
            log(text)
    log(f"\nwrote {out}/")
    return 0


# ---- parser ------------------------------------------------------------------------------------------------------ #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="america-val", description=__doc__)
    p.add_argument("--version", action="version", version=f"america-val {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="download the task dataset from Hugging Face")
    f.add_argument("--dest", help="target directory (default ./benchmark or $AMERICA_VAL_DIR)")
    f.add_argument("--revision", default=None, help=f"dataset revision (default {paths.DEFAULT_REVISION})")
    f.add_argument("--pattern", action="append", help="only files matching this glob (repeatable)")
    f.set_defaults(func=cmd_fetch)

    def common(sp):
        sp.add_argument("--dataset", type=Path, default=None, help="dataset directory (default ./benchmark or $AMERICA_VAL_DIR)")
        sp.add_argument("--env-file", default=".env", help="file with API keys (default .env)")

    pf = sub.add_parser("preflight", help="check Harbor, Docker, the dataset and the API keys")
    common(pf)
    pf.add_argument("--leaderboard", action="store_true", help="also check the keys of the four leaderboard models")
    pf.add_argument("--model", action="append", help="also check this model's key (alias or provider/model; repeatable)")
    pf.add_argument("--build", action="store_true", help="build one task image and grade its reference answer in dry-run")
    pf.add_argument("--no-docker", action="store_true")
    pf.add_argument("--no-keys", action="store_true")
    pf.add_argument("--no-harbor", action="store_true")
    pf.set_defaults(func=cmd_preflight)

    r = sub.add_parser("run", help="answer the tasks with one or more models and grade the answers (one Harbor job)")
    common(r)
    r.add_argument("--leaderboard", action="store_true", help="run the four leaderboard models in configs/models.toml")
    r.add_argument("--model", action="append", default=[], help="alias from configs/models.toml or provider/model (repeatable)")
    r.add_argument("--oracle", action="store_true", help="submit the expert reference answers instead of a model")
    r.add_argument("--tasks", action="append", help="only tasks whose name matches this glob (repeatable), e.g. 'medicare-*'")
    r.add_argument("-k", type=int, default=None, help="attempts per task (default 3)")
    r.add_argument("-n", type=int, default=None, help="concurrent trials (default 4)")
    r.add_argument("--retries", type=int, default=None, help="Harbor retries for trials that raised (default 2)")
    r.add_argument("--effort", default=None, help="reasoning effort sent to the model (default high)")
    r.add_argument("--no-search", action="store_true", help="no web tools: the closed-book condition")
    r.add_argument("--restrict", action="store_true", help="limit web search to the .gov allowlist where the provider supports it")
    r.add_argument("--judge-dry-run", action="store_true",
                   help="pipeline test: the verifier passes every criterion without calling a judge; the models still answer, "
                        "and their API calls are billed. metrics leaves these grades out")
    r.add_argument("--job-name", default=None, help="Harbor job name (default run-<timestamp>)")
    r.add_argument("--dry-run", action="store_true", help="print the Harbor command and stop")
    r.set_defaults(func=cmd_run)

    m = sub.add_parser("metrics", help="Trusted Answer Rate, rubric score and the other report metrics for a run")
    m.add_argument("--job", action="append", required=True, help="Harbor job folder (repeatable: the main job first, then its re-run jobs)")
    m.add_argument("--attempts", type=int, default=M.PROTOCOL_ATTEMPTS,
                   help="graded answers kept per model and question, the first ones in job order (default 3, the published "
                        "protocol; 0 keeps all). The published numbers are compared only with exactly 3 on every question")
    m.add_argument("--dataset", type=Path, default=None, help="dataset directory, for the published leaderboard (default ./benchmark)")
    m.add_argument("--no-compare", action="store_true", help="do not print the published public-set results beside this run's")
    m.add_argument("--out", default=None, help="output folder (default <job>/america_val_metrics)")
    m.set_defaults(func=cmd_metrics)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

