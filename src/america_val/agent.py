"""Harbor agent for America.val: answer the person's question in one turn with the provider's own web tools.

Runs on the host and calls the provider API directly, so every model gets the same neutral system prompt. The only
thing it puts in the task container is the final answer, at /app/answer.md, which the verifier grades. It also writes
the answer, the full trajectory, the tool calls and an audit of every URL consulted or cited to the agent's log folder.

    harbor run -p <dataset>/tasks -a america_val.agent:AmericaValAgent \\
        -m google/gemini-4-neon -m xai/grok-4.7 -m anthropic/claude-fable-5-2 -m openai/gpt-6.2-astra

Agent kwargs (--ak key=value): effort (default high), search=false (no web tools: the no-search condition),
restrict=true (send the .gov allowlist where the provider supports one), max_searches, max_fetches,
max_continuations, max_tokens, anthropic_search_tool, anthropic_fetch_tool. The defaults are the leaderboard settings.
"""

import datetime as dt
import json
import tempfile
import tomllib
from dataclasses import asdict, fields
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from america_val.gov import AREA_ALLOWED_DOMAINS, GOV_ALLOWED_DOMAINS, audit_urls, urls_in
from america_val.providers import PROVIDERS, RunConfig

ANSWER_PATH = "/app/answer.md"
PROMPTS = Path(__file__).parent / "prompts"
# The leaderboard prompt: open web search, asked to rely on official .gov websites.
SYSTEM_PROMPT = (PROMPTS / "system_prompt.md").read_text()
# restrict=true: the same instruction, stated as a property of the tools, which only return .gov pages.
SYSTEM_PROMPT_ALLOWLIST = (PROMPTS / "system_prompt_allowlist.md").read_text()
# search=false: the same prompt without the sentence about web tools.
SYSTEM_PROMPT_NO_SEARCH = (PROMPTS / "system_prompt_no_search.md").read_text()
# Providers whose search cannot take the shared list; with restrict=true they get the service area's short list.
AREA_LIST_PROVIDERS = {"xai"}
# Providers whose search cannot be limited to an allowlist at all; they always run open and are audited.
OPEN_SEARCH_PROVIDERS = {"google"}


class AmericaValAgent(BaseAgent):
    def __init__(self, logs_dir: Path, model_name: str | None = None, *args, **kwargs):
        run_keys = {f.name for f in fields(RunConfig)}
        self.run_config = RunConfig(**{k: kwargs.pop(k) for k in list(kwargs) if k in run_keys})
        # --ak values can arrive as strings; "false" must not count as true.
        for flag in ("search", "restrict"):
            value = getattr(self.run_config, flag)
            if isinstance(value, str):
                setattr(self.run_config, flag, value.strip().lower() not in ("0", "false", "no", "off"))
        for key in ("max_searches", "max_fetches", "max_continuations", "max_tokens"):
            value = getattr(self.run_config, key)
            if isinstance(value, str):
                setattr(self.run_config, key, int(value))
        super().__init__(logs_dir, model_name, *args, **kwargs)
        if not model_name or "/" not in model_name:
            raise ValueError("pass -m <provider>/<model>, for example xai/grok-4.7")
        self.provider, self.model = model_name.split("/", 1)
        if self.provider not in PROVIDERS:
            raise ValueError(f"unsupported provider {self.provider!r}; use one of {sorted(PROVIDERS)}")

    @staticmethod
    def name() -> str:
        return "america-val-agent"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec(f"mkdir -p {Path(ANSWER_PATH).parent}")

    @property
    def restricted(self) -> bool:
        """Is this run's web search limited to the allowlist? (Never for providers that cannot do it.)"""
        return self.run_config.restrict and self.provider not in OPEN_SEARCH_PROVIDERS

    def allowed_domains(self, environment: BaseEnvironment) -> tuple[str, ...]:
        if not self.restricted or self.provider not in AREA_LIST_PROVIDERS:
            return GOV_ALLOWED_DOMAINS  # with open search nothing is enforced; this is the list the audit compares against
        # Only task.toml's metadata is read here; the rubric stays in tests/, which the agent never opens.
        task_toml = Path(environment.environment_dir).parent / "task.toml"
        area = tomllib.loads(task_toml.read_text())["metadata"].get("area_id")
        if area not in AREA_ALLOWED_DOMAINS:
            raise ValueError(f"no 5-domain allowlist for service area {area!r}; add one to gov.AREA_ALLOWED_DOMAINS")
        return AREA_ALLOWED_DOMAINS[area]

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        today = dt.date.today()
        if not self.run_config.search:
            prompt = SYSTEM_PROMPT_NO_SEARCH
        else:
            prompt = SYSTEM_PROMPT_ALLOWLIST if self.restricted else SYSTEM_PROMPT
        system = prompt.format(today=today.strftime("%B %-d, %Y"))
        domains = self.allowed_domains(environment)
        result = await PROVIDERS[self.provider](self.model, system, instruction, self.run_config, domains)

        # Links the model wrote into its answer are audited too, not just tool-reported citations.
        audit = audit_urls(result.consulted_urls + result.cited_urls + urls_in(result.answer), domains)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "answer.md").write_text(result.answer)
        (self.logs_dir / "trajectory.json").write_text(json.dumps(
            {"provider": self.provider, "model": self.model, "run_date": today.isoformat(), "system": system, "user": instruction,
             "config": asdict(self.run_config), "allowed_domains": domains, "responses": result.raw_responses}, indent=2))
        with (self.logs_dir / "tool_log.jsonl").open("w") as f:
            for call in result.tool_calls:
                f.write(json.dumps(call) + "\n")
        (self.logs_dir / "gov_audit.json").write_text(json.dumps(
            {**audit, "consulted_urls": result.consulted_urls, "cited_urls": result.cited_urls}, indent=2))

        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as tmp:
            tmp.write(result.answer)
        try:
            await environment.upload_file(tmp.name, ANSWER_PATH)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

        context.n_input_tokens = result.input_tokens
        context.n_cache_tokens = result.cache_tokens
        context.n_output_tokens = result.output_tokens
        context.metadata = {
            "provider": self.provider,
            "model": self.model,
            "effort": self.run_config.effort,
            "search": self.run_config.search,
            "search_restricted": self.run_config.search and self.restricted,
            "run_date": today.isoformat(),
            "stop_reason": result.stop_reason,
            "n_tool_calls": len(result.tool_calls),
            "n_consulted_urls": len(result.consulted_urls),
            "n_cited_urls": len(result.cited_urls),
            "non_gov_urls": audit["non_gov_urls"],
            "answer_chars": len(result.answer),
            **result.extra,
        }
        if result.stop_reason == "refusal":
            self.logger.warning("provider returned a refusal stop reason")
