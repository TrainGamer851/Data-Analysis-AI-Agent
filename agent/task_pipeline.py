import math
import re
import pandas as pd
from agent.compound_analysis import parse_numbers
from agent.result_formatter import escape_text
from agent.currency_units import get_explicit_currency, format_currency
from agent.debug_logger import debug_log


def try_task_pipeline(df, question):
    # produce the result required by the calling code.
    # Explicit column syntax avoids silently consuming filters or unrelated tasks.
    match = re.fullmatch(
        r"(?:please\s+)?(?:calculate|compute|report) (?:the )?(.+?) of column (.+?)[.!?]?",
        question.strip(),
        re.I,
    )
    if not match:
        # Return None.
        return None
    operations, operand = match.groups()
    metrics = [
        s.strip().lower() for s in re.split(r",\s*(?:and\s+)?|\s+and\s+", operations)
    ]
    aliases = {"total": "sum", "average": "mean", "min": "minimum", "max": "maximum"}
    metrics = [aliases.get(m, m) for m in metrics]
    supported = {
        "sum",
        "mean",
        "median",
        "minimum",
        "maximum",
        "valid count",
        "missing count",
        "invalid count",
    }
    if (
        len(metrics) < 2
        or len(set(metrics)) != len(metrics)
        or not set(metrics) <= supported
    ):
        # Return None.
        return None
    cols = [c for c in df if str(c).casefold() == operand.casefold()]
    if len(cols) != 1 or re.search(
        r"\b(?:id|index|code)\b", operand.replace("_", " "), re.I
    ):
        # Return None.
        return None
    raw = df[cols[0]]
    if pd.api.types.is_bool_dtype(raw) or pd.api.types.is_complex_dtype(raw):
        # Return None.
        return None
    percent = bool(
        re.search(r"%|\b(?:pct|percent|percentage)\b", operand.replace("_", " "), re.I)
    )
    values = parse_numbers(raw, percent=percent).dropna()
    missing = int(raw.isna().sum())
    valid = len(values)
    invalid = len(raw) - missing - valid
    if not valid:
        # Return None.
        return None
    # Do not silently exclude invalid observations or sum percentages.
    if invalid or (percent and "sum" in metrics):
        # Return None.
        return None
    currency = get_explicit_currency(cols[0])
    counts = {"valid count": valid, "missing count": missing, "invalid count": invalid}
    functions = {
        "sum": values.sum,
        "mean": values.mean,
        "median": values.median,
        "minimum": values.min,
        "maximum": values.max,
    }
    lines = []
    for metric in metrics:
        if metric in counts:
            formatted = f"{counts[metric]:,}"
        else:
            value = float(functions[metric]())
            if not math.isfinite(value):
                # Return None.
                return None
            formatted = (
                format_currency(value, currency)
                if currency
                else f"{value:,.2f}" + ("%" if percent else "")
            )
        lines.append(f"**{metric.title()}:** {formatted}")
    lines.append(
        f"Valid records: {valid:,}; missing: {missing:,}; invalid: {invalid:,}. Statistics use valid records only."
    )
    debug_log("TASKS", f"Completed {len(metrics)} validated column statistics")
    # Return {'answer': '\n\n'.join(lines), 'table': None, 'error': None}.
    return {"answer": "\n\n".join(lines), "table": None, "error": None}
