import math
import re

from agent.calculation_library import CalculationError, divide, numeric, resolve_column
from agent.currency_units import get_explicit_currency
from agent.result_formatter import escape_text, format_formula, readable_label


def try_grouped_ratio(df, question):
    # Match a narrowly scoped ranking request; leave other questions to existing routes.
    match = re.fullmatch(
        r"Which (.+?) has the highest (.+?) per (.+?)\?\s*Show the ratio for each \1[.!]?",
        question.strip(),
        re.I,
    )
    if not match:
        return None
    dimension, numerator, denominator = match.groups()
    try:
        group = resolve_column(df, dimension)
        try:
            measure = resolve_column(df, numerator)
        except CalculationError:
            measure = resolve_column(df, numerator.lower(), concept=True)
        try:
            divisor = resolve_column(df, denominator)
        except CalculationError:
            divisor = resolve_column(df, denominator.rstrip("s") + "s")
        if len({group, measure, divisor}) != 3 or df[group].isna().any():
            raise CalculationError(
                "Distinct measures and complete group labels are required."
            )
        if get_explicit_currency(divisor):
            raise CalculationError("The denominator must be a nonmonetary quantity.")
        if df[group].astype(str).str.strip().eq("").any():
            raise CalculationError("Group labels must not be blank.")
        rows = []
        for label, records in df.groupby(group, observed=True, sort=False):
            value = float(
                divide(
                    numeric(records, measure).sum(),
                    numeric(records, divisor, True).sum(),
                )
            )
            if not math.isfinite(value):
                raise CalculationError("The ratio is not finite.")
            rows.append((str(label), value))
        if (
            not rows
            or len(rows) > 200
            or len({label for label, _ in rows}) != len(rows)
        ):
            raise CalculationError(
                "A complete, unambiguous table of up to 200 groups is required."
            )
        rows.sort(key=lambda item: item[1], reverse=True)
        winners = ", ".join(
            escape_text(label)
            for label, value in rows
            if math.isclose(value, rows[0][1], rel_tol=1e-12, abs_tol=0)
        )
        metric = f"{measure} per {divisor}"
        answer = f"Highest {escape_text(readable_label(metric))}: **{winners}** ({rows[0][1]:,.2f})."
        answer += f'\n\nCalculation: {format_formula(f"sum({measure}) / sum({divisor})")} within each group.'
        currency = get_explicit_currency(measure)
        answer += f' Numerator currency: {currency or "unspecified"}.'
        return {
            "answer": answer,
            "table": [{group: label, metric: value} for label, value in rows],
            "error": None,
        }
    except CalculationError as exc:
        return {"answer": f"Clarification needed: {exc}", "table": None, "error": None}
