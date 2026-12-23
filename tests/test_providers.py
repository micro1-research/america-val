"""Answer extraction, citation rendering and the .gov audit on response-shaped fixtures."""

import asyncio
from types import SimpleNamespace

import pytest

from america_val.agent import AmericaValAgent
from america_val.gov import AREA_ALLOWED_DOMAINS, GOV_ALLOWED_DOMAINS, MAX_NARROW_DOMAINS, audit_urls, is_allowlisted, is_gov_url, urls_in
from america_val.providers import RunConfig, RunResult, parse_anthropic, parse_google, parse_openai, responses_result, run_xai
from tests.conftest import make_task


def test_allowlist_fits_provider_limits():
    assert len(GOV_ALLOWED_DOMAINS) <= 64
    assert len(set(GOV_ALLOWED_DOMAINS)) == len(GOV_ALLOWED_DOMAINS)
    assert all(d.endswith(".gov") and "/" not in d and "*" not in d for d in GOV_ALLOWED_DOMAINS)


def test_area_allowlists_fit_xai_and_stay_inside_the_shared_list():
    assert set(AREA_ALLOWED_DOMAINS) == {"student-aid", "medicare", "passports", "veterans"}
    for area, domains in AREA_ALLOWED_DOMAINS.items():
        assert len(domains) <= MAX_NARROW_DOMAINS, area
        assert len(set(domains)) == len(domains), area
        assert set(domains) <= set(GOV_ALLOWED_DOMAINS), area


def test_gov_checks():
    assert is_gov_url("https://travel.state.gov/en/passports.html")
    assert is_allowlisted("https://passportfacilitylocator.travel.state.gov/")
    assert is_gov_url("https://www.ca.gov/") and not is_allowlisted("https://www.ca.gov/")
    assert not is_gov_url("https://www.usps.com/manage/forward.htm")
    assert not is_gov_url("https://ssa.gov.evil.example/")
    audit = audit_urls(["https://www.ssa.gov/a", "https://example.com/x", "https://www.ca.gov/"])
    assert audit["non_gov_urls"] == ["https://example.com/x"]
    assert audit["gov_urls_outside_allowlist"] == ["https://www.ca.gov/"]
    narrow = audit_urls(["https://www.ssa.gov/a", "https://www.va.gov/b"], AREA_ALLOWED_DOMAINS["medicare"])
    assert narrow["gov_urls_outside_allowlist"] == ["https://www.va.gov/b"]


ANTHROPIC_BLOCKS = [
    {"type": "thinking", "thinking": "plan"},
    {"type": "text", "text": "Let me look that up."},
    {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "passport ssn"}},
    {"type": "web_search_tool_result", "tool_use_id": "s1", "content": [
        {"type": "web_search_result", "url": "https://travel.state.gov/en/faq.html", "title": "FAQ"},
        {"type": "web_search_result", "url": "https://www.ssa.gov/number-card", "title": "SSA"},
    ]},
    {"type": "server_tool_use", "id": "s2", "name": "web_fetch", "input": {"url": "https://www.ssa.gov/number-card"}},
    {"type": "web_fetch_tool_result", "tool_use_id": "s2", "content": {"type": "web_fetch_result",
                                                                       "url": "https://www.ssa.gov/number-card"}},
    {"type": "text", "text": "No, you must include your SSN.", "citations": [
        {"type": "web_search_result_location", "url": "https://travel.state.gov/en/faq.html", "title": "FAQ",
         "cited_text": "..."}]},
    {"type": "text", "text": " Find it on a W-2."},
]


def test_anthropic_answer_drops_narration_and_numbers_citations():
    r = RunResult(answer="", stop_reason="end_turn")
    parse_anthropic(ANTHROPIC_BLOCKS, r)
    assert "Let me look that up" not in r.answer
    assert r.answer.startswith("No, you must include your SSN. [1] Find it on a W-2.")
    assert "[1] [FAQ](https://travel.state.gov/en/faq.html)" in r.answer
    assert [c["tool"] for c in r.tool_calls] == ["web_search", "web_fetch"]
    assert set(r.consulted_urls) == {"https://travel.state.gov/en/faq.html", "https://www.ssa.gov/number-card"}
    assert r.cited_urls == ["https://travel.state.gov/en/faq.html"]


def test_anthropic_answer_without_tools_keeps_all_text():
    r = RunResult(answer="", stop_reason="end_turn")
    parse_anthropic([{"type": "text", "text": "Plain answer."}], r)
    assert r.answer == "Plain answer."


def test_anthropic_links_written_in_the_answer_count_as_cited():
    r = RunResult(answer="", stop_reason="end_turn")
    parse_anthropic([{"type": "text", "text": "Use DS-11.", "citations": []},
                     {"type": "text", "text": "\n\nSources: [Apply](https://travel.state.gov/en/apply.html)"}], r)
    assert r.cited_urls == ["https://travel.state.gov/en/apply.html"]


OPENAI_OUTPUT = {"output": [
    {"type": "reasoning", "summary": []},
    {"type": "message", "content": [{"type": "output_text", "text": "Checking medicare.gov.", "annotations": []}]},
    {"type": "web_search_call", "action": {"type": "search", "query": "part b sep",
                                           "sources": [{"type": "url", "url": "https://www.medicare.gov/a"}]}},
    {"type": "web_search_call", "action": {"type": "open_page", "url": "https://www.ssa.gov/b"}},
    {"type": "message", "content": [{"type": "output_text",
                                     "text": "You have 8 months ([medicare.gov](https://www.medicare.gov/a)).",
                                     "annotations": [
                                         {"type": "url_citation", "url": "https://www.medicare.gov/a", "title": "A"},
                                         {"type": "url_citation", "url": "https://www.ssa.gov/b", "title": "B"}]}]},
]}


def test_openai_answer_uses_final_message_and_lists_unlinked_citations():
    r = RunResult(answer="", stop_reason="completed")
    parse_openai(OPENAI_OUTPUT, r)
    assert "Checking medicare.gov" not in r.answer
    assert r.answer.startswith("You have 8 months")
    assert r.answer.endswith("Sources:\n- [B](https://www.ssa.gov/b)\n")
    assert r.consulted_urls == ["https://www.medicare.gov/a", "https://www.ssa.gov/b"]
    assert len(r.tool_calls) == 2


def test_openai_refusal_is_recorded():
    r = RunResult(answer="", stop_reason="completed")
    parse_openai({"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]}, r)
    assert r.stop_reason == "refusal" and r.answer == ""


# Shaped like a live grok-4.7 response: every search result comes back as a zero-length
# annotation titled with its URL, and the model writes its real citations as markdown links.
XAI_RESPONSE = {
    "status": "completed",
    "usage": {"input_tokens": 1200, "output_tokens": 300, "input_tokens_details": {"cached_tokens": 200}},
    "citations": ["https://www.medicare.gov/a"],
    "output": [
        {"type": "reasoning", "summary": [], "encrypted_content": "opaque"},
        {"type": "web_search_call", "status": "completed", "action": {"type": "search", "query": "part b sep"}},
        {"type": "web_search_call", "status": "completed",
         "action": {"type": "open_page", "url": "https://www.medicare.gov/a"}},
        {"type": "message", "content": [{"type": "output_text",
                                         "text": "You have 8 months [[1]](https://www.medicare.gov/a).",
                                         "annotations": [
                                             {"type": "url_citation", "url": "https://www.medicare.gov/a",
                                              "start_index": 18, "end_index": 50, "title": "1"},
                                             {"type": "url_citation", "url": "https://www.irs.gov/hsa",
                                              "start_index": 0, "end_index": 0, "title": "https://www.irs.gov/hsa"},
                                             {"type": "url_citation", "url": "https://fr.usembassy.gov/p/",
                                              "start_index": 0, "end_index": 0,
                                              "title": "https://fr.usembassy.gov/p/"}]}]},
    ],
}


def test_xai_search_results_are_consulted_not_cited():
    r = responses_result(XAI_RESPONSE)
    assert r.answer == "You have 8 months [[1]](https://www.medicare.gov/a)."  # no appended source dump
    assert [c["tool"] for c in r.tool_calls] == ["web_search", "web_search"]
    assert r.consulted_urls == ["https://www.medicare.gov/a", "https://www.irs.gov/hsa", "https://fr.usembassy.gov/p/"]
    assert r.cited_urls == ["https://www.medicare.gov/a"]
    assert (r.input_tokens, r.output_tokens, r.cache_tokens) == (1200, 300, 200)


def test_urls_written_in_text_are_found():
    assert urls_in("See [VA](https://www.va.gov/a). Or https://www.usps.com/x.") == [
        "https://www.va.gov/a", "https://www.usps.com/x"]


def test_xai_never_falls_back_to_the_openai_key(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-xai")
    with pytest.raises(RuntimeError, match="XAI_API_KEY"):
        asyncio.run(run_xai("grok-4.7", "s", "u", RunConfig(), AREA_ALLOWED_DOMAINS["medicare"]))
    with pytest.raises(ValueError, match="at most 5"):
        asyncio.run(run_xai("grok-4.7", "s", "u", RunConfig(restrict=True), GOV_ALLOWED_DOMAINS))


@pytest.mark.parametrize("model, restrict, expected", [("xai/grok-4.7", True, AREA_ALLOWED_DOMAINS["passports"]),
                                                       ("openai/gpt-6.2-astra", True, GOV_ALLOWED_DOMAINS),
                                                       ("xai/grok-4.7", False, GOV_ALLOWED_DOMAINS)])
def test_agent_picks_the_allowlist_by_provider(tmp_path, model, restrict, expected):
    task_dir = make_task(tmp_path)
    env = SimpleNamespace(environment_dir=task_dir / "environment")
    agent = AmericaValAgent(logs_dir=tmp_path / "logs", model_name=model, restrict=restrict)
    assert agent.allowed_domains(env) == expected


def test_agent_defaults_are_the_leaderboard_settings(tmp_path):
    agent = AmericaValAgent(logs_dir=tmp_path, model_name="anthropic/claude-fable-5-2")
    assert (agent.run_config.effort, agent.run_config.search, agent.run_config.restrict) == ("high", True, False)
    assert not agent.restricted


def test_agent_reads_string_kwargs(tmp_path):
    agent = AmericaValAgent(logs_dir=tmp_path, model_name="xai/grok-4.7", search="false", restrict="true", max_searches="5")
    assert (agent.run_config.search, agent.run_config.restrict, agent.run_config.max_searches) == (False, True, 5)
    assert not AmericaValAgent(logs_dir=tmp_path, model_name="google/gemini-4-neon", restrict="true").restricted


def test_parse_google_resolves_redirects_and_separates_cited_from_consulted():
    redirect = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc"
    unresolved = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/def"
    dumped = {
        "candidates": [{
            "finish_reason": "STOP",
            "content": {"parts": [{"text": "hidden reasoning", "thought": True}, {"text": "Enroll in the 7-month window."}]},
            "grounding_metadata": {
                "web_search_queries": ["medicare initial enrollment period"],
                "grounding_chunks": [{"web": {"uri": redirect, "title": "medicare.gov", "domain": "medicare.gov"}},
                                     {"web": {"uri": unresolved, "title": "example.com", "domain": "example.com"}}],
                "grounding_supports": [{"segment": {"text": "Enroll"}, "grounding_chunk_indices": [0]}],
            },
            "url_context_metadata": {"url_metadata": [{"retrieved_url": "https://www.ssa.gov/medicare/sign-up",
                                                       "url_retrieval_status": "URL_RETRIEVAL_STATUS_SUCCESS"}]},
        }],
        "usage_metadata": {"prompt_token_count": 100, "tool_use_prompt_token_count": 900, "candidates_token_count": 50,
                           "thoughts_token_count": 200},
    }
    result = RunResult(answer="", stop_reason=None)
    parse_google(dumped, result, {redirect: "https://www.medicare.gov/basics/get-started-with-medicare"})
    assert result.answer.startswith("Enroll in the 7-month window.") and "hidden reasoning" not in result.answer
    assert result.cited_urls == ["https://www.medicare.gov/basics/get-started-with-medicare"]
    # the unresolved redirect falls back to its site root, so the audit still sees the non-.gov site
    assert result.consulted_urls == ["https://www.medicare.gov/basics/get-started-with-medicare", "https://example.com/",
                                     "https://www.ssa.gov/medicare/sign-up"]
    assert [c["tool"] for c in result.tool_calls] == ["web_search", "web_fetch"]
    assert (result.input_tokens, result.output_tokens, result.stop_reason) == (1000, 250, "STOP")
