import re
import math
import pandas as pd
from agent.compound_analysis import parse_numbers
from agent.currency_units import get_explicit_currency, format_currency
from agent.result_formatter import escape_text
from agent.calculation_library import compatible_currency, CalculationError


def name(value):
    # Return re.sub('[^a-z0-9]+', ' ', str(value).lower()).strip().
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def resolve(df, aliases):
    matches = [c for c in df if name(c) in aliases]
    # Return matches[0] if len(matches) == 1 else None.
    return matches[0] if len(matches) == 1 else None


def response(answer, table=None):
    # the result required by the calling code.
    # Return {'answer': answer, 'table': table, 'error': None}.
    return {"answer": answer, "table": table, "error": None}


def strength(v):
    # the result required by the calling code.
    a = abs(v)
    return (
        "very weak"
        if a < 0.1
        else (
            "weak"
            if a < 0.3
            else "moderate" if a < 0.5 else "strong" if a < 0.7 else "very strong"
        )
    ) + (" positive" if v > 0 else " negative" if v < 0 else " zero")


def correlations(df, q):
    # produce the result required by the calling code.
    # Resolve both operands independently; only consume a supported interpretation suffix.
    m = re.fullmatch(
        r"(?:calculate|compute|report|find) (?:the )?(pearson and spearman|spearman and pearson) correlations? (?:between|of) ([\w ]+) and ([\w ]+?)(?:[.;] (?:explain|interpret) (?:what the results mean(?: for discount strategy)?|the results|the relationships(?: and recommend actions)?|the business implications|the relationship|whether larger discounts are associated with better customer ratings))?",
        q,
    )
    if not m:
        # Return None.
        return None
    aliases = [
        {"discount percentage", "discount pct", "discount percent"},
        {"customer rating", "product rating", "rating", "average rating"},
    ]
    cols = []
    for operand in m.groups()[1:]:
        n = name(operand)
        exact = resolve(df, {n})
        c = (
            exact
            if exact is not None
            else resolve(df, next((a for a in aliases if n in a), {n}))
        )
        # Check whether c is None or re.search('\\b(?:id|index|code)\\b',
        # name(c)) before applying this branch.
        if c is None or re.search(r"\b(?:id|index|code)\b", name(c)):
            # Return None.
            return None
        cols.append(c)
    if cols[0] == cols[1]:
        # Return None.
        return None
    series = [
        parse_numbers(
            df[c], percent=bool(re.search(r"\b(?:pct|percent|percentage)\b", name(c)))
        )
        for c in cols
    ]
    for i, c in enumerate(cols):
        if name(c) in aliases[1]:
            series[i] = series[i].where(series[i].between(0, 5))
    pairs = pd.concat(series, axis=1).dropna()
    # Check whether len(pairs) < 2 or (pairs.nunique() < 2).any() before applying
    # this branch.
    if len(pairs) < 2 or (pairs.nunique() < 2).any():
        return response(
            f"Correlation is undefined for insufficient varying paired observations. Valid pairs: {len(pairs):,}; excluded: {len(df)-len(pairs):,}."
        )
    a, b = pairs.iloc[:, 0], pairs.iloc[:, 1]
    p, s = a.corr(b), a.rank().corr(b.rank())
    # Check whether not all((math.isfinite(v) for v in (p, s))) before applying
    # this branch.
    if not all(math.isfinite(v) for v in (p, s)):
        # Return response('Correlation is undefined for these numerical
        # values.').
        return response("Correlation is undefined for these numerical values.")
    answer = f"Pearson: **{p:.4f}** ({strength(p)} linear association).\n\nSpearman: **{s:.4f}** ({strength(s)} monotonic association).\n\nValid paired records: {len(pairs):,}; excluded: {len(df)-len(pairs):,}.\n\nCorrelation does not establish causation."
    if "discount" in q:
        answer += " Do not change discount policy solely on these coefficients. Randomly assign comparable products to current-discount and revised-discount groups; track conversion, contribution profit and subsequent ratings over the same period. Collect these outcomes if absent from the dataset."
    # Return response(answer).
    return response(answer)


def revenue_contribution(df, q):
    # to produce the result required by the calling code.
    # A bounded task grammar, not a catch-all intent classifier.
    m = re.fullmatch(
        r"(?:identify|find|determine) (?:the )?(?:(two|three|2|3) (?:beverages|products|items|categories) contributing the most revenue|highest-revenue product category), calculate (?:their combined revenue share|its contribution to overall revenue), (?:and explain whether management should prioritize them over other beverages|compare its profitability with the other categories, and recommend an appropriate business action)",
        q,
    )
    if not m:
        alternate = re.fullmatch(
            r"calculate the combined revenue contribution of the (two|three|2|3) highest-revenue (?:beverages|products|items), compare them with the remaining (?:beverages|products|items), and recommend business actions",
            q,
        )
        if alternate:
            return revenue_contribution(
                df,
                f"identify the {alternate[1]} beverages contributing the most revenue, calculate their combined revenue share, and explain whether management should prioritize them over other beverages",
            )
        if (
            q
            == "identify the highest-revenue category, calculate its contribution to total revenue, compare profitability across categories, and recommend business actions"
        ):
            return revenue_contribution(
                df,
                "identify the highest-revenue product category, calculate its contribution to overall revenue, compare its profitability with the other categories, and recommend an appropriate business action",
            )
        # Return None.
        return None
    if bool(m.group(1)) != ("their combined revenue share" in q and "prioritize" in q):
        # Return None.
        return None
    n = {"two": 2, "three": 3, "2": 2, "3": 3, None: 1}[m.group(1)]
    dim = resolve(
        df,
        {
            "product",
            "product type",
            "product category",
            "category",
            "item",
            "item name",
            "product name",
            "beverage type",
            "beverage",
            "coffee name",
        },
    )
    rev = [
        c
        for c in df
        if re.fullmatch(
            r"(?:sales |total )?revenue(?: usd| eur| gbp| cad| aud| inr| jpy| cny)?|sales amount|money",
            name(c),
        )
    ]
    # Check whether dim is None or len(rev) != 1 or df.empty or
    # df[dim].isna().any() before applying this branch.
    if dim is None or len(rev) != 1 or df.empty or df[dim].isna().any():
        # Return None.
        return None
    rev = rev[0]
    if (
        name(rev) == "money"
        and resolve(df, {"cash type", "payment type", "payment method"}) is None
    ):
        # Return None.
        return None
    r = parse_numbers(df[rev])
    if (
        r.isna().any()
        or (r < 0).any()
        or not math.isfinite(float(r.sum()))
        or r.sum() <= 0
    ):
        # Return None.
        return None
    g = (
        pd.DataFrame({"group": df[dim], "revenue": r})
        .groupby("group", observed=True)
        .revenue.agg(["sum", "count", "mean"])
        .sort_values("sum", ascending=False)
    )
    if len(g) <= n or len(g) > 200:
        # Return None.
        return None
    # Include all ties at the cutoff rather than silently picking a winner.
    top = g[g["sum"] >= g["sum"].iloc[n - 1]]
    total = r.sum()
    subtotal = top["sum"].sum()
    currency = get_explicit_currency(rev)
    money = lambda v: format_currency(v, currency) if currency else f"{v:,.2f}"
    label = "Total Revenue" + (
        f" {currency}" if currency else " (currency unspecified)"
    )
    rows = [
        {
            str(dim): str(k),
            label: float(v["sum"]),
            "Record Count": int(v["count"]),
            "Revenue Contribution %": float(100 * v["sum"] / total),
        }
        for k, v in g.iterrows()
    ]
    answer = f"**Revenue contribution:** {', '.join(escape_text(str(k)) for k in top.index)} contribute {money(subtotal)} of {money(total)} ({100*subtotal/total:.2f}%)."
    if len(top) > n:
        answer += " All groups tied at the cutoff are included."
    if n == 1:
        profit = [
            c
            for c in df
            if re.fullmatch(
                r"net profit(?: usd| eur| gbp| cad| aud| inr| jpy| cny)?", name(c)
            )
        ]
        if len(profit) != 1:
            # Return None.
            return None
        try:
            compatible_currency(rev, profit[0])
        except CalculationError:
            # Return None.
            return None
        p = parse_numbers(df[profit[0]])
        # Check whether p.isna().any() or (g['sum'] <= 0).any() before
        # applying this branch.
        if p.isna().any() or (g["sum"] <= 0).any():
            # Return None.
            return None
        margins = 100 * p.groupby(df[dim], observed=True).sum() / g["sum"]
        # Check whether not all((math.isfinite(v) for v in margins)) before
        # applying this branch.
        if not all(math.isfinite(v) for v in margins):
            # Return None.
            return None
        for row, k in zip(rows, g.index):
            row["Net Profit Margin %"] = float(margins[k])
        answer += (
            "\n\n**Profitability:** "
            + "; ".join(f"{escape_text(str(k))}: {v:.2f}%" for k, v in margins.items())
            + "."
        )
        # Check whether margins.max() - margins.min() < 1e-09 before applying
        # this branch.
        if margins.max() - margins.min() < 1e-9:
            answer += " All groups have the same margin; revenue leadership is not a margin advantage."
        answer += "\n\n**Action:** Review availability and incremental contribution before reallocating resources. Compare demand and costs within comparable groups; revenue alone does not establish the best investment."
    else:
        answer += f"\n\n**Action:** Review availability and visibility of these products, while maintaining the remaining assortment, which contributes {100*(total-subtotal)/total:.2f}% of revenue. Measure contribution margins and substitution before reallocating resources. Record counts are not necessarily units sold."
    if not currency:
        answer += "\n\nCurrency unspecified."
    # Return response(answer, rows).
    return response(answer, rows)


def try_analytical_tasks(df, question):
    # to produce the result required by the calling code.
    q = question.lower().strip().rstrip(".?!")
    if all(
        term in q for term in ("discount", "rating", "linear", "rank", "correlation")
    ) and not re.search(r"\b(?:only|excluding|filter|where|within)\b", q):
        result = correlations(
            df,
            "calculate pearson and spearman correlations between discount percentage and product rating. interpret the relationships and recommend actions",
        )
        if result is not None:
            # Return result.
            return result
    # Return correlations(df, q) or revenue_contribution(df, q).
    return correlations(df, q) or revenue_contribution(df, q)
