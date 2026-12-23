"""Official .gov sources: the domain allowlist for the restricted-search condition and the audit of every URL a model
consulted or cited.

The leaderboard runs use open web search with an instruction to rely on official .gov websites; every URL is still
audited. With `--ak restrict=true`, provider web tools also get an explicit domain allowlist (a bare "gov" TLD or a
"*.gov" wildcard is rejected; subdomains are included automatically). Anthropic and OpenAI get the shared list. xAI
accepts at most 5 domains, so Grok gets 5 per service area. Gemini's search takes no allowlist.
"""

import re
from collections.abc import Iterable
from urllib.parse import urlsplit

# Kept at <= 64 entries (Anthropic's documented per-list ceiling; OpenAI allows 100).
GOV_ALLOWED_DOMAINS: tuple[str, ...] = (
    # Cross-government portals and law
    "usa.gov",
    "gsa.gov",
    "benefits.gov",
    "login.gov",
    "pay.gov",
    "ecfr.gov",
    "federalregister.gov",
    "govinfo.gov",
    "congress.gov",
    # Medicare enrollment (CMS, SSA, ACL runs SHIP)
    "medicare.gov",
    "cms.gov",
    "ssa.gov",
    "socialsecurity.gov",
    "hhs.gov",
    "acl.gov",
    "healthcare.gov",
    "medicaid.gov",
    "irs.gov",
    "treasury.gov",
    # Passports (travel.state.gov, passportfacilitylocator.travel.state.gov, embassies)
    "state.gov",
    "usembassy.gov",
    "uscis.gov",
    "dhs.gov",
    "tsa.gov",
    "cbp.gov",
    # Veterans
    "va.gov",
    "archives.gov",
    "opm.gov",
    "dol.gov",
    # Federal student aid, consumer protection, and other everyday federal services (usps.com is not .gov)
    "studentaid.gov",
    "ed.gov",
    "fafsa.gov",
    "consumerfinance.gov",
    "ftc.gov",
    "identitytheft.gov",
    "uspis.gov",
    "nps.gov",
    "recreation.gov",
    "doi.gov",
    "usgs.gov",
    "blm.gov",
    "fws.gov",
    "usda.gov",
    # Other frequently referenced federal services
    "hud.gov",
    "sba.gov",
    "fema.gov",
    "disasterassistance.gov",
    "cdc.gov",
    "nih.gov",
    "justice.gov",
    "uscourts.gov",
)

# For providers whose search takes at most 5 domains (xAI). Chosen per service area from the domains
# the rubric sources and reference answers use, plus the closest neighbours. Every entry is also
# in GOV_ALLOWED_DOMAINS.
MAX_NARROW_DOMAINS = 5
AREA_ALLOWED_DOMAINS: dict[str, tuple[str, ...]] = {
    # COBRA rules are at dol.gov, HSA contribution rules at irs.gov
    "medicare": ("medicare.gov", "ssa.gov", "cms.gov", "irs.gov", "dol.gov"),
    # SSN replacement at ssa.gov; citizenship evidence at uscis.gov; vital records index at cdc.gov
    "passports": ("state.gov", "ssa.gov", "uscis.gov", "cdc.gov", "usembassy.gov"),
    # Service records (DD-214) at archives.gov; USERRA and veterans' employment at dol.gov
    "veterans": ("va.gov", "ecfr.gov", "archives.gov", "dol.gov", "opm.gov"),
    # studentaid.gov and ed.gov for Federal Student Aid, consumerfinance.gov for debt-relief scams; nps.gov and
    # recreation.gov are kept from the wider list of everyday federal services the area started from
    "student-aid": ("studentaid.gov", "ed.gov", "consumerfinance.gov", "nps.gov", "recreation.gov"),
}


def host_of(url: str) -> str:
    try:
        return (urlsplit(url.strip()).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def is_gov_url(url: str) -> bool:
    host = host_of(url)
    return host == "gov" or host.endswith(".gov")


def is_allowlisted(url: str, domains: Iterable[str] = GOV_ALLOWED_DOMAINS) -> bool:
    host = host_of(url)
    return any(host == d or host.endswith("." + d) for d in domains)


def audit_urls(urls: Iterable[str], domains: Iterable[str] = GOV_ALLOWED_DOMAINS) -> dict:
    """Summarise consulted and cited URLs: pages off .gov, and .gov pages outside the allowlist."""
    unique = sorted({u for u in urls if u})
    domains = tuple(domains)
    return {
        "n_urls": len(unique),
        "non_gov_urls": [u for u in unique if not is_gov_url(u)],
        "gov_urls_outside_allowlist": [
            u for u in unique if is_gov_url(u) and not is_allowlisted(u, domains)
        ],
    }


def urls_in(text: str) -> list[str]:
    """URLs written in text (bare or as markdown links), in order, without trailing full stops."""
    return list(dict.fromkeys(u.rstrip(".") for u in re.findall(r"https?://[^\s)\]>,;\"']+", text)))


def rubric_source_urls(rubric: dict) -> list[str]:
    """Every URL a task's rubric criteria, task sources and reference answer point to."""
    return urls_in("\n".join([*(c["source"] or "" for c in rubric["criteria"]), *rubric["sources"],
                              rubric["reference_answer"]]))
