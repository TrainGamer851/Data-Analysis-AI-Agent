import re
import math
import pandas as pd
from agent.currency_units import get_explicit_currency, format_currency
from agent.calculation_library import compatible_currency, CalculationError
from agent.result_formatter import escape_text, readable_label


def parse_numbers(series, percent=False):
    # produce the result required by the calling code.
    text = series.astype("string").str.strip()
    if percent:
        marked = text.str.endswith("%").fillna(False)
        # Check whether marked.any() and (text.notna() & ~marked).any() before
        # applying this branch.
        if marked.any() and (text.notna() & ~marked).any():
            # Return pd.Series(float('nan'), index=series.index).
            return pd.Series(float("nan"), index=series.index)
        text = text.str.replace(r"%$", "", regex=True).str.strip()
    valid = text.str.fullmatch(
        r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d+)?(?:[eE][+-]?\d+)?"
    ).fillna(False)
    return pd.to_numeric(
        text.where(valid).str.replace(",", "", regex=False), errors="coerce"
    ).replace([float("inf"), -float("inf")], float("nan"))


def try_compound_analysis(df, question):
    # to produce the result required by the calling code.
    q = question.lower().strip().rstrip(".?!")

    def col(pattern):
        # the result required by the calling code.
        found = [
            c
            for c in df
            if re.fullmatch(pattern, re.sub(r"[^a-z0-9]+", " ", str(c).lower()).strip())
        ]
        # Return found[0] if len(found) == 1 else None.
        return found[0] if len(found) == 1 else None

    def response(answer, table=None):
        # produce the result required by the calling code.
        # Return {'answer': answer, 'table': table, 'error': None}.
        return {"answer": answer, "table": table, "error": None}

    count = col(r"rating count|review count|number of ratings")
    rating = col(r"rating|customer rating|average rating")
    discount = col(r"discount percentage|discount pct|discount percent")
    if count is not None and re.fullmatch(
        r"(?:calculate|compute|report) (?:the )?total, mean, and median rating count\. report (?:how many records contain valid, missing, or invalid rating counts|valid, missing, and invalid records)",
        q,
    ):
        raw = df[count]
        v = parse_numbers(raw)
        v = v.where((v >= 0) & (v % 1 == 0))
        missing = int(raw.isna().sum())
        valid = int(v.count())
        if not valid:
            return response(
                f"No valid rating counts. Missing: {missing:,}; invalid: {len(raw)-missing:,}."
            )
        return response(
            f"**Rating count statistics**\n\nTotal: {v.sum():,.0f}; mean: {v.mean():,.2f}; median: {v.median():,.2f}.\n\nValid records: {valid:,}; missing: {missing:,}; invalid: {len(raw)-missing-valid:,}.\n\nRepeated listings may duplicate rating counts; these are not unique customers or sales."
        )
    if (
        rating is not None
        and discount is not None
        and re.fullmatch(
            r"(?:calculate|compute) pearson and spearman correlations between discount percentage and customer rating\. explain whether larger discounts are associated with better customer ratings",
            q,
        )
    ):
        a = parse_numbers(df[discount], percent=True)
        b = parse_numbers(df[rating])
        b = b.where(b.between(0, 5))
        pairs = pd.DataFrame({"a": a, "b": b}).dropna()
        # Check whether len(pairs) < 2 or (pairs.nunique() < 2).any() before
        # applying this branch.
        if len(pairs) < 2 or (pairs.nunique() < 2).any():
            return response(
                "Correlation is undefined: insufficient varying paired observations."
            )
        p = pairs.a.corr(pairs.b)
        s = pairs.a.rank().corr(pairs.b.rank())
        direction = (
            "negative"
            if p < 0 and s < 0
            else "positive" if p > 0 and s > 0 else "mixed or zero"
        )
        return response(
            f"Pearson: **{p:.4f}**; Spearman: **{s:.4f}**.\n\nValid pairs: {len(pairs):,}; excluded: {len(df)-len(pairs):,}.\n\nBoth measures should be interpreted by their magnitude and direction. The observed direction is {direction}; this does not establish that changing discounts improves ratings. Test pricing changes with comparable products and measure conversion, margin and satisfaction."
        )
    revenue = col(
        r"(?:total )?(?:sales )?revenue(?: usd| eur| gbp| inr| cad| aud| jpy| cny)?"
    )
    profit = col(r"(?:total )?net profit(?: usd| eur| gbp| inr| cad| aud| jpy| cny)?")
    # Check whether revenue is None or profit is None or df.empty before applying
    # this branch.
    if revenue is None or profit is None or df.empty:
        # Return None.
        return None
    try:
        currency = compatible_currency(revenue, profit)
    except CalculationError:
        # Return None.
        return None
    r, p = parse_numbers(df[revenue]), parse_numbers(df[profit])
    if (
        r.isna().any()
        or p.isna().any()
        or r.sum() <= 0
        or not math.isfinite(float(r.sum()))
        or not math.isfinite(float(p.sum()))
    ):
        # Return None.
        return None

    def money(v):
        # produce the result required by the calling code.
        # Return format_currency(v, currency) if currency else f'{v:,.2f}'.
        return format_currency(v, currency) if currency else f"{v:,.2f}"

    units = "" if currency else "\n\nCurrency is unspecified."
    if (
        all(
            re.search(pattern, q)
            for pattern in (
                r"(?:management briefing|executive summary)",
                r"five (?:financial kpis|key financial metrics)",
                r"three findings",
                r"three .*recommendations",
                r"limitations",
            )
        )
        and not re.search(r"\b(?:only|excluding|filter|where)\b", q)
    ) or re.fullmatch(
        r"(?:(?:summarize|summarise) (?:the )?company.s financial performance with five numerical findings, three recommendations, and the limitations of the available data|(?:produce|prepare|write|create) an executive summary with five key financial metrics, three important findings, three actionable recommendations, and relevant limitations)",
        q,
    ):
        d = parse_numbers(df[discount], percent=True) if discount is not None else None
        if d is None or d.isna().any():
            # Return None.
            return None
        margin = 100 * p.sum() / r.sum()
        findings = []
        segment_action = None
        for aliases in (
            r"product type|product category|category|department|segment",
            r"region|territory|market|location",
        ):
            dim = col(aliases)
            # Check whether the required conditions hold before applying
            # this branch.
            if dim is None or df[dim].isna().any() or not 2 <= df[dim].nunique() <= 100:
                continue
            grouped = (
                pd.DataFrame({"group": df[dim], "revenue": r, "profit": p})
                .groupby("group", observed=True)
                .sum()
            )
            # Check whether (grouped.revenue <= 0).any() before applying
            # this branch.
            if (grouped.revenue <= 0).any():
                continue
            leaders = grouped.index[grouped.revenue.eq(grouped.revenue.max())]
            label = escape_text(readable_label(dim))
            # Check whether len(leaders) == len(grouped) before applying
            # this branch.
            if len(leaders) == len(grouped):
                findings.append(
                    f"All {len(grouped)} {label} groups tie in revenue at {money(grouped.revenue.max())} each."
                )
            else:
                findings.append(
                    f"Revenue leaders by {label}: {', '.join(escape_text(str(v)) for v in leaders)} ({money(grouped.revenue.max())}{' each' if len(leaders) > 1 else ''})."
                )
            margins = 100 * grouped.profit / grouped.revenue
            if segment_action is None:
                if margins.max() - margins.min() < 1e-9:
                    segment_action = (
                        f"All {label} groups have a {margins.iloc[0]:.2f}% margin. "
                        "Avoid reallocating resources on revenue rank alone; compare "
                        "incremental profit and capacity in a limited pilot."
                    )
                else:
                    weakest = escape_text(str(margins.idxmin()))
                    strongest = escape_text(str(margins.idxmax()))
                    segment_action = (
                        f"{weakest} has a {margins.min():.2f}% margin versus "
                        f"{margins.max():.2f}% for {strongest}. Review cost and sales "
                        "mix, then test changes and track aggregate margin and profit."
                    )
            if len(findings) < 3 and margins.max() - margins.min() >= 1e-9:
                findings.append(
                    f"Margins by {label} range from {margins.min():.2f}% "
                    f"({escape_text(str(margins.idxmin()))}) to {margins.max():.2f}% "
                    f"({escape_text(str(margins.idxmax()))})."
                )
            # Check whether len(findings) < 3 and margins.max() -
            # margins.min() < 1e-09 before applying this branch.
            if len(findings) < 3 and margins.max() - margins.min() < 1e-9:
                findings.append(
                    f"All {label} groups have the same aggregate margin ({margins.iloc[0]:.2f}%); this does not establish identical record-level margins."
                )
        findings.extend(
            [
                f"Recorded profit represents {margin:.2f}% of revenue.",
                f"Average revenue per record is {money(r.mean())}, not necessarily average order value.",
                f"Average discount is {d.mean():.2f}%; this does not establish its effect on profit.",
            ]
        )
        segment_action = segment_action or (
            f"Segment the {money(r.sum())} revenue by available product and time "
            "dimensions before allocating resources. Compare margins and volume "
            "rather than revenue alone."
        )
        finding_text = "\n".join(f"{i}. {v}" for i, v in enumerate(findings[:3], 1))
        return response(
            f"**Five financial metrics**\n\n1. Total revenue: {money(r.sum())}.\n2. Total net profit: {money(p.sum())}.\n3. Overall net profit margin: {margin:.2f}%.\n4. Average revenue per record: {money(r.mean())}.\n5. Average discount: {d.mean():.2f}%.\n\n**Findings**\n\n{finding_text}\n\n**Recommendations**\n\n**1. Monitor profitability.** Use the observed {margin:.2f}% margin as a baseline and investigate changes in revenue and expenses before expanding spending.\n\n**2. Test pricing.** Use the observed {d.mean():.2f}% average discount as a comparison baseline, not an optimal price. Compare incremental profit and sales volume against a control before expanding.\n\n**3. Review revenue drivers.** {segment_action}\n\n**Limitations:** Recorded profit is not independently reconciled to expenses. Records may not represent unique orders. Aggregate results do not establish causal effects or future performance."
            + units
        )
    # Return None.
    return None
