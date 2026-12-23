"""AmericaValAgent with a canned provider, for a Docker end-to-end check that makes no API calls:

    PYTHONPATH=src:tests harbor run -p benchmark/tasks -a smoke_agent:SmokeAgent -m smoke/canned -i <task> --ve JUDGE_DRY_RUN=1
"""

from america_val import providers
from america_val.agent import AmericaValAgent
from america_val.providers import RunResult


async def canned(model, system, user, cfg, domains) -> RunResult:
    return RunResult(
        answer="Canned answer for a smoke test. See https://www.va.gov/health-care/eligibility/.",
        stop_reason="end_turn",
        tool_calls=[{"tool": "web_search", "input": {"query": "smoke"}}],
        consulted_urls=["https://www.va.gov/health-care/eligibility/", "https://example.com/not-gov"],
        cited_urls=["https://www.va.gov/health-care/eligibility/"],
        extra={"system_prompt_has_date": "Today's date is" in system},
    )


providers.PROVIDERS["smoke"] = canned


class SmokeAgent(AmericaValAgent):
    pass
