"""One answering run per provider: high reasoning effort, the provider's own web tools, a single user turn, and a full
record of what the model looked at. Search is open by default (the leaderboard condition); restrict=True locks the web
tools to a .gov allowlist where the provider supports one (Gemini's search does not, so it is audited instead)."""

import asyncio
import os
from dataclasses import dataclass, field
from typing import Any

from america_val.gov import MAX_NARROW_DOMAINS, urls_in


@dataclass
class RunConfig:
    effort: str = "high"
    max_searches: int = 20
    max_fetches: int = 20
    max_continuations: int = 8
    max_tokens: int = 64000
    anthropic_search_tool: str = "web_search_20260209"
    anthropic_fetch_tool: str = "web_fetch_20260209"
    request_timeout_sec: float = 1800.0
    # search=False is the closed-book ablation: no web tools are sent, so the model answers from
    # what it already knows. The agent pairs it with the no-search system prompt.
    search: bool = True
    # restrict=False is the open-search condition of the leaderboard: the provider's web tools get no domain allowlist,
    # and the agent uses the prompt that asks for official sources. It puts every provider on the footing Gemini has by
    # necessity (its search takes no allowlist). restrict=True sends the .gov allowlist where the provider takes one.
    restrict: bool = False


@dataclass
class RunResult:
    answer: str
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_tokens: int = 0
    tool_calls: list[dict] = field(default_factory=list)
    consulted_urls: list[str] = field(default_factory=list)
    cited_urls: list[str] = field(default_factory=list)
    raw_responses: list[dict] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def collect_urls(obj: Any, out: list[str]) -> None:
    """Every `url` value anywhere in a dumped response object."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "url" and isinstance(v, str):
                out.append(v)
            else:
                collect_urls(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_urls(v, out)


def append_sources(answer: str, cited: list[tuple[str, str]]) -> str:
    """Add a Sources list for cited pages whose URL is not already written in the answer."""
    missing = [(url, title) for url, title in cited if url not in answer]
    if not missing:
        return answer
    lines = [f"- [{title or url}]({url})" for url, title in missing]
    return answer.rstrip() + "\n\nSources:\n" + "\n".join(lines) + "\n"


def dedupe(items: list) -> list:
    return list(dict.fromkeys(items))


# ---------------------------------------------------------------- Anthropic

TOOL_BLOCK_TYPES = ("server_tool_use", "tool_use")


def is_tool_block(block: dict) -> bool:
    return block["type"] in TOOL_BLOCK_TYPES or block["type"].endswith("_tool_result")


def anthropic_answer(blocks: list[dict]) -> tuple[str, list[tuple[str, str]]]:
    """Answer text with numbered citation markers, from the text after the last tool activity.

    Text emitted before or between tool calls (e.g. "Let me search...") is narration, not the
    answer; it is kept in the trajectory log but not graded.
    """
    last_tool = max((i for i, b in enumerate(blocks) if is_tool_block(b)), default=-1)
    texts = [b for b in blocks[last_tool + 1:] if b["type"] == "text"]
    if not texts:
        texts = [b for b in blocks if b["type"] == "text"]

    numbers: dict[str, int] = {}
    titles: dict[str, str] = {}
    parts: list[str] = []
    for b in texts:
        text = b["text"]
        marks = []
        for c in b.get("citations") or []:
            url = c.get("url")
            if not url:
                continue
            numbers.setdefault(url, len(numbers) + 1)
            titles.setdefault(url, c.get("title") or "")
            if numbers[url] not in marks:
                marks.append(numbers[url])
        parts.append(text + "".join(f" [{n}]" for n in marks))
    answer = "".join(parts).strip()
    if numbers:
        answer += "\n\nSources:\n" + "\n".join(
            f"[{n}] [{titles[url] or url}]({url})" for url, n in numbers.items()
        )
    return answer, [(url, titles[url]) for url in numbers]


async def run_anthropic(model: str, system: str, user: str, cfg: RunConfig,
                        domains: tuple[str, ...]) -> RunResult:
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(max_retries=4, timeout=cfg.request_timeout_sec)
    only = {"allowed_domains": list(domains)} if cfg.restrict else {}
    tools = [
        {"type": cfg.anthropic_search_tool, "name": "web_search", **only, "max_uses": cfg.max_searches},
        {"type": cfg.anthropic_fetch_tool, "name": "web_fetch", **only, "max_uses": cfg.max_fetches,
         "citations": {"enabled": True}},
    ] if cfg.search else []
    # Server-side refusal fallbacks are deliberately not enabled: a fallback answer would be
    # credited to the wrong model. Refusals are recorded as the model's outcome.
    assistant_blocks: list[dict] = []
    result = RunResult(answer="", stop_reason=None)
    for _ in range(cfg.max_continuations + 1):
        messages: list[dict] = [{"role": "user", "content": user}]
        if assistant_blocks:
            # Resume a paused server-tool turn by re-sending it unchanged (append-only).
            messages.append({"role": "assistant", "content": assistant_blocks})
        async with client.messages.stream(
            model=model,
            max_tokens=cfg.max_tokens,
            system=system,
            messages=messages,
            **({"tools": tools} if tools else {}),
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": cfg.effort},
        ) as stream:
            message = await stream.get_final_message()

        dumped = message.model_dump(mode="json", exclude_none=True)
        result.raw_responses.append(dumped)
        assistant_blocks.extend(dumped["content"])
        usage = message.usage
        result.input_tokens += (usage.input_tokens or 0) + (usage.cache_read_input_tokens or 0) \
            + (usage.cache_creation_input_tokens or 0)
        result.cache_tokens += usage.cache_read_input_tokens or 0
        result.output_tokens += usage.output_tokens or 0
        result.stop_reason = message.stop_reason
        if message.stop_reason != "pause_turn":
            break
    result.extra["continuations"] = len(result.raw_responses) - 1
    if result.stop_reason == "refusal":
        result.extra["stop_details"] = result.raw_responses[-1].get("stop_details")
    parse_anthropic(assistant_blocks, result)
    return result


def parse_anthropic(blocks: list[dict], result: RunResult) -> None:
    """Fill answer, tool calls and URLs from the assistant turn's content blocks."""
    for b in blocks:
        if b["type"] in TOOL_BLOCK_TYPES:
            result.tool_calls.append({"tool": b.get("name"), "input": b.get("input")})
    consulted: list[str] = []
    collect_urls([b for b in blocks if b["type"] != "text"], consulted)
    consulted += [str(c["input"].get("url")) for c in result.tool_calls
                  if isinstance(c["input"], dict) and c["input"].get("url")]
    result.answer, cited = anthropic_answer(blocks)
    result.consulted_urls = dedupe(consulted)
    # Links written into the answer count as cited too: when Claude searches from code execution,
    # its text blocks can come back without citations even though the answer links its sources.
    result.cited_urls = dedupe([url for url, _ in cited] + urls_in(result.answer))


# ---------------------------------------------------------------- OpenAI


async def run_openai(model: str, system: str, user: str, cfg: RunConfig,
                     domains: tuple[str, ...]) -> RunResult:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(max_retries=4, timeout=cfg.request_timeout_sec)
    search_args = {
        "tools": [{"type": "web_search", **({"filters": {"allowed_domains": list(domains)}} if cfg.restrict else {})}],
        "include": ["web_search_call.action.sources"],
    } if cfg.search else {}
    async with client.responses.stream(
        model=model,
        instructions=system,
        input=user,
        reasoning={"effort": cfg.effort, "summary": "auto"},
        **search_args,
        store=False,
    ) as stream:
        response = await stream.get_final_response()
    return responses_result(response.model_dump(mode="json", exclude_none=True))


def responses_result(dumped: dict) -> RunResult:
    """RunResult from a finished Responses API response (OpenAI, or xAI's compatible API)."""
    usage = dumped.get("usage") or {}
    result = RunResult(
        answer="",
        stop_reason=dumped.get("status"),
        input_tokens=usage.get("input_tokens") or 0,
        output_tokens=usage.get("output_tokens") or 0,
        cache_tokens=(usage.get("input_tokens_details") or {}).get("cached_tokens") or 0,
        raw_responses=[dumped],
    )
    if dumped.get("incomplete_details"):
        result.extra["incomplete_reason"] = dumped["incomplete_details"].get("reason")
    parse_openai(dumped, result)
    return result


def parse_openai(dumped: dict, result: RunResult) -> None:
    """Fill answer, tool calls and URLs from a Responses API output list.

    As with Anthropic, only message text after the last tool call is the answer; earlier
    messages are progress narration. Tool calls are any `*_call` output item (OpenAI emits
    `web_search_call`; other item types are kept so xAI's server-side tools are logged too).
    """
    output = dumped.get("output", [])
    last_tool = max((i for i, item in enumerate(output) if item["type"].endswith("_call")), default=-1)
    final_messages = [item for item in output[last_tool + 1:] if item["type"] == "message"] \
        or [item for item in output if item["type"] == "message"]

    for item in output:
        if item["type"].endswith("_call"):
            action = item.get("action") or item.get("arguments") or item.get("input") or {}
            result.tool_calls.append({"tool": item["type"].removesuffix("_call"), "input": action})
            collect_urls({k: v for k, v in item.items() if k != "type"}, result.consulted_urls)
    # xAI also lists every source its tools gathered as top-level `citations` (plain URLs).
    result.consulted_urls += [u for u in dumped.get("citations") or [] if isinstance(u, str)]

    cited: list[tuple[str, str]] = []
    texts: list[str] = []
    for item in final_messages:
        for part in item.get("content", []):
            if part["type"] == "output_text":
                texts.append(part["text"])
                for a in part.get("annotations", []):
                    if a.get("type") != "url_citation":
                        continue
                    # xAI attaches every search result as a zero-length annotation; those pages
                    # were consulted, not cited. Only annotations that span answer text are citations.
                    if a.get("start_index") is not None and a.get("start_index") == a.get("end_index"):
                        result.consulted_urls.append(a["url"])
                        continue
                    # xAI may title a citation with its marker number ("1"), which is no title.
                    title = a.get("title") or ""
                    cited.append((a["url"], "" if title.isdigit() else title))
            elif part["type"] == "refusal":
                result.stop_reason = "refusal"
                result.extra["refusal"] = part.get("refusal")
    cited = dedupe(cited)
    result.answer = append_sources("\n\n".join(t.strip() for t in texts).strip(), cited)
    result.consulted_urls = dedupe(result.consulted_urls)
    result.cited_urls = dedupe([url for url, _ in cited] + urls_in(result.answer))


# ---------------------------------------------------------------- xAI

XAI_BASE_URL = "https://api.x.ai/v1"


async def run_xai(model: str, system: str, user: str, cfg: RunConfig,
                  domains: tuple[str, ...]) -> RunResult:
    """Grok through xAI's OpenAI-compatible Responses API, sending only documented parameters."""
    from openai import AsyncOpenAI

    if cfg.search and cfg.restrict and len(domains) > MAX_NARROW_DOMAINS:
        raise ValueError(f"xAI web search takes at most {MAX_NARROW_DOMAINS} domains, got {len(domains)}")
    # Checked here because AsyncOpenAI would otherwise fall back to OPENAI_API_KEY and send it to xAI.
    api_key = os.environ.get("XAI_API_KEY")
    if not api_key:
        raise RuntimeError("XAI_API_KEY is not set")
    client = AsyncOpenAI(api_key=api_key, base_url=XAI_BASE_URL, max_retries=4,
                         timeout=cfg.request_timeout_sec)
    # Read the raw event stream rather than the SDK's accumulator, which assumes OpenAI's events.
    stream = await client.responses.create(
        model=model,
        input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        reasoning={"effort": cfg.effort},
        **({"tools": [{"type": "web_search", **({"filters": {"allowed_domains": list(domains)}} if cfg.restrict else {})}]}
           if cfg.search else {}),
        stream=True,
    )
    final = None
    async for event in stream:
        if event.type in ("response.completed", "response.incomplete", "response.failed"):
            final = event.response
    if final is None:
        raise RuntimeError("xAI stream ended without a final response")
    result = responses_result(final.model_dump(mode="json", exclude_none=True))
    if result.stop_reason == "failed":
        raise RuntimeError(f"xAI response failed: {result.raw_responses[0].get('error')}")
    return result


# ---------------------------------------------------------------- Google (Gemini)

REDIRECT_MARK = "grounding-api-redirect"


def google_client():
    """Gemini client: GEMINI_API_KEY (or GOOGLE_API_KEY), or Vertex AI with application default credentials when
    GOOGLE_GENAI_USE_VERTEXAI is set (with GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION)."""
    from google import genai

    if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true"):
        return genai.Client()
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("no Gemini credentials: set GEMINI_API_KEY, or GOOGLE_GENAI_USE_VERTEXAI for Vertex AI")
    return genai.Client(api_key=api_key)


def resolve_redirects(uris: list[str]) -> dict[str, str]:
    """Real page URL for each Google grounding redirect link (best effort; unresolved links are left out)."""
    import httpx

    out: dict[str, str] = {}
    todo = [u for u in dict.fromkeys(uris) if REDIRECT_MARK in u]
    if not todo:
        return out
    with httpx.Client(timeout=15, follow_redirects=False) as client:
        for u in todo:
            try:
                location = client.head(u).headers.get("location")
            except httpx.HTTPError:
                location = None
            if location and location.startswith("http"):
                out[u] = location
    return out


async def run_google(model: str, system: str, user: str, cfg: RunConfig,
                     domains: tuple[str, ...]) -> RunResult:
    """Gemini with Google Search grounding and URL context. Google's search tool takes no allowlist,
    so `domains` is not enforced here: the agent's audit reports every page outside it."""
    from google.genai import types

    client = google_client()
    tools = [types.Tool(google_search=types.GoogleSearch()), types.Tool(url_context=types.UrlContext())] if cfg.search else None
    config = types.GenerateContentConfig(
        system_instruction=system,
        tools=tools,
        thinking_config=types.ThinkingConfig(thinking_level=cfg.effort),
        max_output_tokens=cfg.max_tokens,
    )
    # The sync client in a worker thread, so concurrent trials do not block each other.
    response = await asyncio.to_thread(client.models.generate_content, model=model, contents=user, config=config)
    dumped = response.model_dump(mode="json", exclude_none=True)
    chunks = [(c.get("web") or {}).get("uri") or "" for cand in dumped.get("candidates") or []
              for c in (cand.get("grounding_metadata") or {}).get("grounding_chunks") or []]
    resolved = await asyncio.to_thread(resolve_redirects, chunks)
    result = RunResult(answer="", stop_reason=None, raw_responses=[dumped])
    result.extra["resolved_redirects"] = len(resolved)
    parse_google(dumped, result, resolved)
    return result


def parse_google(dumped: dict, result: RunResult, resolved: dict[str, str] | None = None) -> None:
    """Fill answer, tool calls, URLs and token counts from a dumped generate_content response.

    Grounding sources arrive as redirect links. `resolved` maps them to real page URLs; a link that
    could not be resolved falls back to its site root (https://<domain>/), so the .gov audit still
    sees which site it was.
    """
    resolved = resolved or {}
    usage = dumped.get("usage_metadata") or {}
    result.input_tokens = (usage.get("prompt_token_count") or 0) + (usage.get("tool_use_prompt_token_count") or 0)
    result.output_tokens = (usage.get("candidates_token_count") or 0) + (usage.get("thoughts_token_count") or 0)
    result.cache_tokens = usage.get("cached_content_token_count") or 0
    cand = (dumped.get("candidates") or [{}])[0]
    result.stop_reason = cand.get("finish_reason")
    text = "".join(p.get("text") or "" for p in (cand.get("content") or {}).get("parts") or [] if not p.get("thought")).strip()

    gm = cand.get("grounding_metadata") or {}
    for q in gm.get("web_search_queries") or []:
        result.tool_calls.append({"tool": "web_search", "input": {"type": "search", "query": q}})
    pages: list[tuple[str, str]] = []
    for c in gm.get("grounding_chunks") or []:
        web = c.get("web") or {}
        uri, domain = web.get("uri") or "", web.get("domain") or ""
        if REDIRECT_MARK in uri:
            uri = resolved.get(uri) or (f"https://{domain}/" if domain else "")
        pages.append((uri, web.get("title") or domain))
    fetched = [(m.get("retrieved_url") or "", m.get("url_retrieval_status") or "")
               for m in (cand.get("url_context_metadata") or {}).get("url_metadata") or []]
    for url, status in fetched:
        result.tool_calls.append({"tool": "web_fetch", "input": {"url": url, "status": status}})
    # A source is cited when a grounding support ties a span of the answer to it.
    cited_idx = dict.fromkeys(i for s in gm.get("grounding_supports") or [] for i in s.get("grounding_chunk_indices") or [])
    cited = dedupe([pages[i] for i in cited_idx if i < len(pages) and pages[i][0]])
    result.answer = append_sources(text, cited)
    result.consulted_urls = dedupe([u for u, _ in pages if u] + [u for u, _ in fetched if u])
    result.cited_urls = dedupe([u for u, _ in cited] + urls_in(result.answer))


PROVIDERS = {"anthropic": run_anthropic, "openai": run_openai, "xai": run_xai, "google": run_google}
