import math
import re

from agent.result_formatter import escape_text, readable_label
from agent.currency_units import get_explicit_currency, format_currency


def requested_deliverables(question):
    # to produce the result required by the calling code.
    patterns = {
        "interpretation": r"\b(?:explain\w*|interpret\w*|implications?|major changes|why|insights?)\b",
        "recommendations": r"\b(?:recommend\w*|suggest\w*|strateg\w*|staffing adjustments|should)\b",
        "evaluation": r"\b(?:evaluat\w*|assess\w*)\b",
        "summary": r"\b(?:executive summary|management report|summariz\w*)\b",
        "limitations": r"\blimitations?\b",
        "comparison": r"\b(?:compare|comparison|strongest|weakest|busiest)\b",
    }
    return tuple(
        name for name, pattern in patterns.items() if re.search(pattern, question, re.I)
    )


def _number(label, value):
    currency = get_explicit_currency(label)
    if currency:
        # Return format_currency(value, currency).
        return format_currency(value, currency)
    # Check whether re.search('%|\\b(?:pct|percentage|percent)\\b', label, re.I)
    # before applying this branch.
    if re.search(r"%|\b(?:pct|percentage|percent)\b", label, re.I):
        # Return f'{value:,.2f}%'.
        return f"{value:,.2f}%"
    if re.search(r"\b(?:count|records|rows)\b", label, re.I) and value == int(value):
        # Return f'{value:,.0f}'.
        return f"{value:,.0f}"
    # Return f'{value:,.2f}'.
    return f"{value:,.2f}"


def evidence_fallback(question, table, plain_answer):
    # Describe observed extrema, never infer causation or claim full completion
    # using the supplied inputs and returning the appropriate result for the
    # calling code.
    tasks = requested_deliverables(question)
    if not tasks:
        # Return plain_answer.
        return plain_answer
    paragraphs = []
    if (
        isinstance(table, list)
        and table
        and all(isinstance(row, dict) for row in table)
    ):
        columns = list(table[0])
        dimensions = [
            c for c in columns if all(isinstance(row.get(c), str) for row in table)
        ]
        if len(dimensions) == 1:
            dimension = dimensions[0]
            for column in columns:
                values = [row.get(column) for row in table]
                # Check whether the required conditions hold before
                # applying this branch.
                if column == dimension or not all(
                    type(v) in (int, float) and math.isfinite(v) for v in values
                ):
                    continue
                # Check whether the required conditions hold before
                # applying this branch.
                if re.search(
                    r"\b(?:id|index|year|month|hour|rank)\b",
                    str(column).replace("_", " "),
                    re.I,
                ):
                    continue
                high, low = max(values), min(values)
                label = escape_text(readable_label(column))
                if high == low:
                    paragraphs.append(
                        f"{label} is {_number(column, high)} for every returned group."
                    )
                else:
                    highs = ", ".join(
                        escape_text(row[dimension])
                        for row, v in zip(table, values)
                        if v == high
                    )
                    lows = ", ".join(
                        escape_text(row[dimension])
                        for row, v in zip(table, values)
                        if v == low
                    )
                    paragraphs.append(
                        f"Among the returned groups, {highs} has the highest observed {label.lower()} ({_number(column, high)}), while {lows} has the lowest ({_number(column, low)})."
                    )
                # Check whether len(paragraphs) == 5 before applying
                # this branch.
                if len(paragraphs) == 5:
                    break
    sections = [plain_answer]
    if paragraphs:
        sections.append("**Calculated observations**\n\n" + "\n\n".join(paragraphs))
    sections.append(
        "**Partial analysis:** The requested "
        + ", ".join(tasks)
        + " could not be fully verified or completed. The calculated results are retained; observed differences alone do not establish causes or justify a business decision."
    )
    # Return '\n\n'.join(sections).
    return "\n\n".join(sections)


def bounded_answer(text, limit):
    # Prefer complete sentences or lines when enforcing a display limit using the
    # supplied inputs and returning the appropriate result for the calling code.
    if len(text) <= limit:
        # Return text.
        return text
    prefix = text[:limit]
    boundaries = [m.end() for m in re.finditer(r"[.!?](?=\s|$)|\n", prefix)]
    # Check whether boundaries and boundaries[-1] >= limit // 2 before applying
    # this branch.
    if boundaries and boundaries[-1] >= limit // 2:
        prefix = prefix[: boundaries[-1]].rstrip()
    # Return prefix + '\n...[answer truncated]'.
    return prefix + "\n...[answer truncated]"
