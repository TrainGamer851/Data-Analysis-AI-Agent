import re

import numpy as np
import pandas as pd

from agent.calculation_library import CalculationError, numeric, resolve_column
from agent.result_formatter import escape_text, format_formula, readable_label


def try_revenue_ranking(df, question):
    match = re.fullmatch(
        r"(?:create a bar chart of (?:the )?)?top (\d+) (.+?) by revenue(?:, excluding (?:the )?(.+?))?[?.]?",
        question.strip(),
        re.I,
    )
    if match:
        limit, label, excluded = match.groups()
        limit = int(limit)
    else:
        match = re.fullmatch(
            r"which (five|ten|\d+) (.+?) generated the highest revenue[?.]?",
            question.strip(),
            re.I,
        )
        if not match:
            return None
        count, label = match.groups()
        limit = {"five": 5, "ten": 10}.get(count.lower()) or int(count)
        excluded = None
    if not 1 <= limit <= 100:
        return None
    from agent.dataset_schema import normalize_column_name

    aliases = {
        "countries": {"country"},
        "products": {
            "product",
            "product name",
            "stock code",
            "stockcode",
            "sku",
            "item name",
        },
    }
    name = normalize_column_name(label)
    names = aliases.get(name, {name, name.rstrip("s")})
    groups = [c for c in df.columns if normalize_column_name(c) in names]
    if len(groups) != 1:
        return None
    group = groups[0]
    if any(
        "revenue" in str(c).lower() or str(c).lower() == "sales" for c in df.columns
    ):
        return None
    if any(
        str(c).lower() in {"currency", "currency code", "currency_code"}
        for c in df.columns
    ):
        return None
    try:
        left = resolve_column(df, "Quantity")
        right = resolve_column(df, "UnitPrice")
        subset = df
        if excluded:
            mask = df[group].astype(str).str.casefold().eq(excluded.casefold())
            if not mask.any():
                return None
            subset = df.loc[~mask]
        if subset[group].isna().any():
            return None
        values = numeric(subset, left) * numeric(subset, right)
        if not np.isfinite(values).all():
            return None
        totals = (
            pd.Series(values, index=subset.index)
            .groupby(subset[group], observed=True)
            .sum()
            .nlargest(limit)
        )
        if not np.isfinite(totals).all():
            return None
        answer = f"Top {len(totals)} groups by net recorded revenue, ranked by {group}. Calculation: {left} × {right}, including negative quantities."
        if excluded:
            answer += f" Excluded: {escape_text(excluded)}."
        if name == "products":
            answer += (
                " All recorded codes are included; service charges may be present."
            )
        return {
            "answer": answer,
            "error": None,
            "table": [
                {str(group): str(key), "Revenue": float(value)}
                for key, value in totals.items()
            ],
        }
    except (CalculationError, ValueError, TypeError, OverflowError):
        return None


def try_derived_metrics(df, question, context=None):
    if not context:
        ranking = try_revenue_ranking(df, question)
        if ranking is not None:
            return ranking
    # Infer the standard quantity-times-unit-price formula only for a narrow,
    # unfiltered net-revenue request with unambiguous source columns.
    if re.fullmatch(
        r"(?:what is the |calculate )?(?:total )?net (?:recorded )?revenue(?: across the entire dataset)?[?.]?",
        question.strip(),
        re.I,
    ):
        if context and "across the entire dataset" not in question.lower():
            return None
        try:
            left = resolve_column(df, "Quantity")
            right = resolve_column(df, "UnitPrice")
        except CalculationError:
            return None
        if any(
            "revenue" in str(c).lower() or str(c).lower() == "sales" for c in df.columns
        ):
            return None
        question = f"Calculate net recorded revenue as {left} times {right} across all rows, including negative quantities."
        context = []

    # Only handle explicit formulas and supported filter instructions.
    reset = re.search(
        r"across the entire dataset|across all rows|ignoring previous filters",
        question,
        re.I,
    )
    missing = re.fullmatch(
        r"(?:Across the entire dataset, )?count records with missing (\w+)(?:, ignoring previous filters)?[.?]?",
        question,
        re.I,
    )
    if missing:
        try:
            column = resolve_column(df, missing[1])
        except CalculationError:
            return None
        if not reset:
            return None
        return {
            "answer": f"Records with missing {column}: **{df[column].isna().sum():,}**.",
            "error": None,
        }
    history = [m["content"] for m in (context or []) if m.get("role") == "user"]
    formula = None
    filters = []
    group = None
    metric = None
    for text in history + [question]:
        if re.search(
            r"across the entire dataset|across all rows|ignoring previous filters",
            text,
            re.I,
        ):
            filters = []
        match = re.search(
            r"^calculate (.+?) as (\w+) (?:times|multiplied by|\*) (\w+) across all rows(?:, including negative quantities)?[.]?$",
            text,
            re.I,
        )
        if match:
            metric, left, right = match.groups()
            formula = (left, right)
            filters = []
        elif re.fullmatch(
            r"Calculate .+? using the same formula for .+? only[.]?", text, re.I
        ):
            filters = [text]
        elif re.fullmatch(
            r"Now restrict that calculation to \w+ \d{4}, using day-month-year \w+ and retaining the .+? filter[.]?",
            text,
            re.I,
        ):
            filters.append(text)
        elif re.fullmatch(
            r"Now exclude cancelled invoices \(\w+ beginning with \w+\), retaining both filters[.]?",
            text,
            re.I,
        ):
            filters.append(text)
        elif text == question:
            match = re.fullmatch(
                r"Across the entire dataset, calculate (.+?) by (\w+) and identify the highest (\w+)[.]?",
                text,
                re.I,
            )
            if (
                not match
                or not metric
                or match[1].casefold() != metric.casefold()
                or match[2].casefold() != match[3].casefold()
            ):
                return None
            group = match[2]
        else:
            # An unrelated turn breaks the inherited filter chain.
            filters = []
    if not formula or (
        filters
        and not any(
            re.search(r"using the same formula", item, re.I) for item in filters
        )
    ):
        return None
    try:
        left, right = (resolve_column(df, name) for name in formula)
        subset = df
        descriptions = []
        for instruction in filters:
            match = re.search(
                r"using the same formula for (.+?) only", instruction, re.I
            )
            if match:
                label = match[1]
                candidates = [
                    c
                    for c in df.select_dtypes(
                        include=["object", "string", "category"]
                    ).columns
                    if df[c].eq(label).any()
                ]
                if len(candidates) != 1:
                    raise CalculationError(
                        "Please specify the filter column explicitly."
                    )
                subset = subset.loc[subset[candidates[0]].eq(label)]
                descriptions.append(f"{candidates[0]} = {label}")
                continue
            match = re.search(
                r"to (\w+ \d{4}), using day-month-year (\w+)", instruction, re.I
            )
            if match:
                column = resolve_column(df, match[2])
                month = pd.to_datetime(match[1], format="%B %Y").to_period("M")
                dates = pd.to_datetime(
                    subset[column], format="%d-%m-%Y %H:%M", errors="raise"
                )
                subset = subset.loc[dates.dt.to_period("M").eq(month)]
                descriptions.append(f"{column}: {month}")
                continue
            match = re.search(r"\((\w+) beginning with (\w+)\)", instruction)
            if match:
                column = resolve_column(df, match[1])
                if subset[column].isna().any():
                    raise CalculationError(
                        "Cancellation identifiers contain missing values."
                    )
                subset = subset.loc[
                    ~subset[column].astype(str).str.startswith(match[2])
                ]
                descriptions.append(f"{column} does not begin with {match[2]}")
        values = numeric(subset, left) * numeric(subset, right)
        if not np.isfinite(values).all():
            raise CalculationError("The derived values are not finite.")
        detail = f'Calculation: {format_formula(f"{left} × {right}")} summed over {len(subset):,} records. Filters: {"; ".join(descriptions) or "none"}.'
        if group:
            column = resolve_column(df, group)
            if subset[column].isna().any():
                raise CalculationError("Group labels contain missing values.")
            totals = (
                pd.Series(values, index=subset.index)
                .groupby(subset[column], observed=True)
                .sum()
                .sort_values(ascending=False)
            )
            if len(totals) > 200:
                return None
            winners = ", ".join(
                escape_text(x) for x in totals.index[totals.eq(totals.iloc[0])]
            )
            lines = [
                f"| {escape_text(readable_label(column))} | {escape_text(readable_label(metric))} |",
                "|---|---:|",
            ] + [
                f"| {escape_text(label)} | {value:,.2f} |"
                for label, value in totals.items()
            ]
            return {
                "answer": f"Highest {column}: **{winners}** ({totals.iloc[0]:,.2f}).\n\n"
                + "\n".join(lines)
                + "\n\n"
                + detail,
                "error": None,
            }
        return {
            "answer": f"{metric.capitalize()}: **{values.sum():,.2f}**.\n\n{detail}",
            "error": None,
        }
    except (CalculationError, ValueError, TypeError, OverflowError) as exc:
        return {"answer": f"Clarification needed: {exc}", "error": None}
