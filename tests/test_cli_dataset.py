"""The command line (Harbor command construction, model aliases) and dataset checks, offline."""

import shutil
from pathlib import Path

import pytest

from america_val import cli
from america_val import dataset as ds
from tests.conftest import ROOT, make_task


def args(dataset, **kw):
    base = dict(dataset=dataset, env_file="/nonexistent/.env", model=[], leaderboard=False, oracle=False, tasks=None, k=None, n=None, retries=None,
                effort=None, no_search=False, restrict=False, judge_dry_run=False, job_name="job-x", dry_run=True)
    return type("Args", (), {**base, **kw})()


def test_aliases_resolve_to_the_leaderboard_ids():
    reg = cli.load_toml("models.toml")
    assert cli.resolve_model("grok-4-7", reg) == ("xai/grok-4.7", "Grok 4.7")
    assert cli.resolve_model("openai/gpt-6.2-astra", reg) == ("openai/gpt-6.2-astra", "GPT-6.2 Astra")
    assert cli.resolve_model("anthropic/claude-opus-5-5", reg)[0] == "anthropic/claude-opus-5-5"
    with pytest.raises(SystemExit):
        cli.resolve_model("mistral/x", reg)


def test_run_builds_the_leaderboard_command(dataset):
    argv, job = cli.run_argv(args(dataset, model=["gemini-4-neon", "grok-4-7"]), cli.load_toml("models.toml"), cli.load_toml("protocol.toml"))
    s = " ".join(argv)
    assert job == "job-x"
    assert f"-p {dataset / 'tasks'}" in s and "-a america_val.agent:AmericaValAgent" in s
    assert "-m google/gemini-4-neon -m xai/grok-4.7" in s
    assert "--ak effort=high --ak restrict=false --ak search=true" in s
    assert "-k 3 -n 4 -r 2" in s and " -i " not in s and "JUDGE_DRY_RUN" not in s


def test_leaderboard_flag_runs_the_four_models(dataset):
    s = " ".join(cli.run_argv(args(dataset, leaderboard=True), cli.load_toml("models.toml"), cli.load_toml("protocol.toml"))[0])
    assert "-m google/gemini-4-neon -m xai/grok-4.7 -m anthropic/claude-fable-5-2 -m openai/gpt-6.2-astra" in s


def test_run_options(dataset):
    make_task(dataset, "medicare-l3-11111111")
    a = args(dataset, model=["claude-fable-5-2"], tasks=["medicare-*"], no_search=True, restrict=True, judge_dry_run=True, k=1)
    s = " ".join(cli.run_argv(a, cli.load_toml("models.toml"), cli.load_toml("protocol.toml"))[0])
    assert "-i medicare-l3-11111111" in s and "passports" not in s.split("-i ")[1]
    assert "--ak restrict=true --ak search=false" in s and "-k 1" in s and "--ve JUDGE_DRY_RUN=1" in s


def test_oracle_run(dataset):
    s = " ".join(cli.run_argv(args(dataset, oracle=True), cli.load_toml("models.toml"), cli.load_toml("protocol.toml"))[0])
    assert "-a oracle" in s and "--ak" not in s


def test_env_file_does_not_override_the_environment(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("OPENAI_API_KEY=from-file\nXAI_API_KEY=x  # comment\n# NOTE=1\n")
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    env = cli.load_env(f)
    assert env["OPENAI_API_KEY"] == "from-env" and env["XAI_API_KEY"] == "x" and "NOTE" not in env


def test_dataset_validation(dataset):
    tasks = ds.load(dataset)
    assert [t.name for t in tasks] == ["passports-l2-00000000"] and ds.validate(tasks) == []
    rubric = tasks[0].path / "tests" / "rubric.json"
    rubric.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\n")
    problems = ds.validate(ds.load(dataset))
    assert any("LFS pointer" in p for p in problems)
    shutil.rmtree(tasks[0].path / "solution")
    assert any("missing solution/solve.sh" in p for p in ds.validate(ds.load(dataset)))


FETCHED = Path(ROOT / "benchmark" / "tasks")


@pytest.mark.skipif(not FETCHED.is_dir(), reason="dataset not fetched (america-val fetch)")
def test_fetched_dataset_uses_this_repository_s_verifier():
    tasks = ds.load(ROOT / "benchmark")
    assert len(tasks) == 32 and ds.validate(tasks) == []
    for t in tasks:
        for f in ("judge.py", "scoring.py"):
            assert (t.path / "tests" / f).read_bytes() == (ROOT / "src" / "america_val" / "verifier" / f).read_bytes(), (t.name, f)
