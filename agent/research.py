import json
import math
import re
from datetime import date
from urllib.request import Request, build_opener, HTTPRedirectHandler
from agent.debug_logger import debug_log, DebugTimer
from agent.time_budget import request_timeout

INDICATORS = {
    "inflation": ("FP.CPI.TOTL.ZG", "Consumer price inflation", "% annually"),
    "gdp growth": ("NY.GDP.MKTP.KD.ZG", "Real GDP growth", "% annually"),
    "unemployment": (
        "SL.UEM.TOTL.ZS",
        "Unemployment (modeled ILO estimate)",
        "% of labor force",
    ),
}
COUNTRIES = {
    "US": "United States",
    "GB": "United Kingdom",
    "CA": "Canada",
    "DE": "Germany",
    "FR": "France",
    "IN": "India",
    "JP": "Japan",
    "AU": "Australia",
    "MX": "Mexico",
    "BR": "Brazil",
}
MAX_BYTES = 256_000


class NoRedirect(HTTPRedirectHandler):
    # Prevent redirects when requesting external indicator data.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# Fetch and validate the selected World Bank indicator observation.
def fetch_indicator(country, indicator):
    # Raise `ValueError` when `country not in COUNTRIES or indicator not in INDICATORS`.
    if country not in COUNTRIES or indicator not in INDICATORS:
        raise ValueError("Unsupported research selection")
    code, _, _ = INDICATORS[indicator]
    url = f"https://api.worldbank.org/v2/country/{country}/indicator/{code}?format=json&per_page=20"
    timeout = request_timeout(8, reserve=5, minimum=1)
    debug_log("RESEARCH", f"Requesting World Bank indicator {code} for {country}")
    with build_opener(NoRedirect()).open(
        Request(url, headers={"Accept": "application/json"}), timeout=timeout
    ) as response:
        raw = response.read(MAX_BYTES + 1)
    # Raise `ValueError` when `len(raw) > MAX_BYTES`.
    if len(raw) > MAX_BYTES:
        raise ValueError("Research response too large")
    payload = json.loads(raw)
    # Raise `ValueError` when `not isinstance(payload, list) or len(payload) != 2 or (not isinstance(payload[1], list))`.
    if (
        not isinstance(payload, list)
        or len(payload) != 2
        or not isinstance(payload[1], list)
    ):
        raise ValueError("Unexpected research response")
    observations = []
    # Process each `row` from `payload[1]`.
    for row in payload[1]:
        # Skip the current item when `not isinstance(row, dict)`.
        if not isinstance(row, dict):
            continue
        # Skip the current item when `row.get('indicator', {}).get('id') != code or row.get('country', {}).get('id') != country`.
        if (
            row.get("indicator", {}).get("id") != code
            or row.get("country", {}).get("id") != country
        ):
            continue
        year, value = row.get("date"), row.get("value")
        # Skip the current item when `not isinstance(year, str) or not re.fullmatch('\\d{4}', year) or (not 1900 <=...`.
        if (
            not isinstance(year, str)
            or not re.fullmatch(r"\d{4}", year)
            or not 1900 <= int(year) <= date.today().year
        ):
            continue
        # Skip the current item when `type(value) not in (int, float) or not math.isfinite(value)`.
        if type(value) not in (int, float) or not math.isfinite(value):
            continue
        observations.append((int(year), float(value)))
    # Raise `ValueError` when `not observations`.
    if not observations:
        raise ValueError("No verified observation returned")
    year, value = max(observations)
    return year, value


# Recognize explicit natural-language requests for supported public indicators.
def public_selection(question):
    if not isinstance(question, str):
        return None
    q = question.strip().rstrip("?.!").strip()
    match = re.fullmatch(
        r"(?:please\s+)?(?:research|what is|show me|find|look up) "
        r"(?:the )?(?:latest |current )?(inflation|gdp growth|unemployment)"
        r"(?: rate)? (?:for|in) (.+)",
        q,
        re.I,
    )
    if not match:
        return None
    country = next(
        (
            code
            for code, name in COUNTRIES.items()
            if match[2].casefold() in (code.casefold(), name.casefold())
        ),
        None,
    )
    return (match[1].lower(), country) if country else None


# Return whether research request.
def is_research_request(question):
    return isinstance(question, str) and bool(
        public_selection(question)
        or re.match(r"^(?:please\s+)?research\s+", question.strip(), re.I)
    )


# Attempt to research.
def try_research(question):
    q = question.strip().rstrip("?.!").strip()
    q = re.sub(r"^please\s+", "", q, flags=re.I)
    # Return `None` when `not is_research_request(q)`.
    if not is_research_request(q):
        return None
    selection = public_selection(q)
    if not selection:
        return {
            "answer": "Supported research: Research inflation for US; Research GDP growth for US; Research unemployment for US. Country codes: "
            + ", ".join(COUNTRIES)
            + ".",
            "table": None,
            "error": None,
        }
    indicator, country = selection
    code, label, unit = INDICATORS[indicator]
    timer = DebugTimer("RESEARCH")
    try:
        year, value = fetch_indicator(country, indicator)
        answer = f"**External research — World Bank**\n\n{label}, {COUNTRIES[country]} ({year}): **{value:,.2f}{unit}**.\n\nSource: [World Bank indicator {code}](https://data.worldbank.org/indicator/{code}?locations={country}). Retrieved {date.today().isoformat()}.\n\nThis is a national indicator, not a finding from your uploaded dataset. The latest available observation may lag the current year."
        debug_log(
            "RESEARCH", "Validated indicator identity, country, year and numeric value"
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
    ) as exc:
        debug_log("RESEARCH", f"Research unavailable: {type(exc).__name__}")
        answer = "External research is unavailable or returned no valid observation. No external value has been estimated. Your dataset analysis remains available."
    finally:
        timer.finish("Research finished")
    return {"answer": answer, "table": None, "error": None}


def economic_context(question):
    # Only explicit economic context with a supported country; no raw data sent
    # using the supplied inputs and returning the appropriate result for the
    # calling code.
    if not re.search(
        r"\b(economic conditions|market conditions|inflation|gdp growth|unemployment)\b",
        question,
        re.I,
    ):
        return None
    countries = [
        code
        for code, name in COUNTRIES.items()
        if re.search(r"\b" + re.escape(name) + r"\b", question, re.I)
        or (code == "US" and re.search(r"\b(?:US|USA|U\.S\.A?\.?)\b", question))
    ]
    if len(countries) != 1:
        return "External context was not retrieved: specify one supported country."
    indicators = [name for name in INDICATORS if name in question.lower()] or [
        "inflation",
        "gdp growth",
    ]
    return "\n\n".join(
        try_research(f"Research {indicator} for {countries[0]}")["answer"]
        for indicator in indicators[:2]
    )
