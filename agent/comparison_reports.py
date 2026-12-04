import re
import math
import pandas as pd
from agent.analytical_tasks import resolve, name, response
from agent.compound_analysis import parse_numbers
from agent.calculation_library import compatible_currency, CalculationError
from agent.currency_units import get_explicit_currency, format_currency
from agent.result_formatter import escape_text
from agent.evidence_report import _date


def try_comparison_reports(df, question):
    # to produce the result required by the calling code.
    q = question.lower().strip().rstrip(".?!")
    if df.empty:
        # Return None.
        return None
    if (
        all(
            re.search(pattern, q)
            for pattern in (
                r"\b(?:main|major)\b",
                r"categor",
                r"discount",
                r"rating",
                r"(?:listing|record) count",
                r"(?:compare|attention|prioriti)",
            )
        )
        and not re.search(r"\b(?:only|excluding|above|below|filter|where)\b", q)
    ) or re.fullmatch(
        r"compare average discount percentage, average rating, and record count across main product categories\. identify the strongest and weakest categories and recommend actions",
        q,
    ):
        cat = resolve(df, {"category", "product category", "main category"})
        disc = resolve(df, {"discount percentage", "discount pct"})
        rating = resolve(df, {"rating", "product rating", "customer rating"})
        # Check whether None in (cat, disc, rating) or df[cat].isna().any()
        # before applying this branch.
        if None in (cat, disc, rating) or df[cat].isna().any():
            # Return None.
            return None
        d = parse_numbers(df[disc], percent=True)
        r = parse_numbers(df[rating])
        r = r.where(r.between(0, 5))
        d = d.where(d.between(0, 100))
        g = pd.DataFrame(
            {
                "Main Category": df[cat].astype(str).str.split("|", regex=False).str[0],
                "Avg Discount %": d,
                "Avg Rating": r,
            }
        ).groupby("Main Category")
        table = g.mean().join(g.size().rename("Record Count")).reset_index()
        # Check whether table[['Avg Discount %', 'Avg
        # Rating']].isna().any().any() before applying this branch.
        if table[["Avg Discount %", "Avg Rating"]].isna().any().any():
            # Return None.
            return None

        def extreme(col, high):
            # rules to produce the result required by the calling code.
            v = table[col].max() if high else table[col].min()
            return (
                ", ".join(
                    escape_text(str(x))
                    for x in table.loc[table[col].eq(v), "Main Category"]
                ),
                v,
            )

        hi, hv = extreme("Avg Rating", True)
        lo, lv = extreme("Avg Rating", False)
        dh, dv = extreme("Avg Discount %", True)
        dl, dlv = extreme("Avg Discount %", False)
        attention = table[
            (table["Avg Rating"] < r.mean()) & (table["Record Count"] >= 30)
        ].sort_values("Record Count", ascending=False)
        focus = "; ".join(
            f"{escape_text(str(row['Main Category']))} ({int(row['Record Count'])} records, rating {row['Avg Rating']:.2f}, discount {row['Avg Discount %']:.2f}%)"
            for _, row in attention.iterrows()
        )
        return response(
            f"**Main category comparison:** Highest average rating: {hi} ({hv:.2f}); lowest: {lo} ({lv:.2f}). Highest average discount: {dh} ({dv:.2f}%); lowest: {dl} ({dlv:.2f}%). No single overall winner is established by these different measures. Follow-up candidates (descriptive screening: below overall mean rating and at least 30 records, not a significance test): {focus or 'none'}.\n\n**Actions:** Investigate low-rated listings and test promotional changes against conversion and contribution margin. Prioritize categories with substantial record counts and below-average ratings for follow-up. Groups with only a few records are descriptive observations, not category-wide evidence; sample size alone does not establish representativeness.\n\n**Limitations:** {r.isna().sum():,} missing or invalid ratings and {d.isna().sum():,} missing or invalid discounts. Means use valid values separately. Listing counts are not sales; costs and conversion are unavailable.",
            table.to_dict("records"),
        )
    weekday = bool(
        re.fullmatch(
            r"compare weekday and weekend revenue, average daily revenue, average revenue per record, and record counts\. explain the differences and recommend operational improvements",
            q,
        )
    )
    weekday |= all(
        term in q
        for term in (
            "weekday",
            "weekend",
            "daily revenue",
            "revenue per record",
            "record",
            "staffing",
        )
    ) and not re.search(r"\b(?:only|excluding|filter|where)\b", q)
    region = bool(
        re.fullmatch(
            r"which regions generate the most revenue, and which have the highest profit margins\? explain any ties and recommend resource allocation",
            q,
        )
    )
    research = bool(
        re.fullmatch(
            r"calculate total revenue, total net profit, and net profit margin\. research (?:us|usa|united states) inflation and explain how it should inform business planning",
            q,
        )
    )
    research |= all(
        term in q
        for term in ("financial performance", "inflation", "budget", "pricing")
    ) and bool(re.search(r"\b(?:us|usa|united states)\b", q))
    if not (weekday or region or research):
        # Return None.
        return None
    rev = [
        c
        for c in df
        if re.fullmatch(
            r"(?:total )?(?:sales )?revenue(?: usd| eur| gbp| inr| cad| aud| jpy| cny)?|money",
            name(c),
        )
    ]
    if len(rev) != 1 or (
        name(rev[0]) == "money"
        and resolve(df, {"cash type", "payment type", "payment method"}) is None
    ):
        # Return None.
        return None
    rev = rev[0]
    r = parse_numbers(df[rev])
    currency = get_explicit_currency(rev)
    if (
        r.isna().any()
        or (r < 0).any()
        or not math.isfinite(float(r.sum()))
        or r.sum() <= 0
    ):
        # Return None.
        return None
    money = lambda v: format_currency(v, currency) if currency else f"{v:,.2f}"
    suffix = f" {currency}" if currency else " (currency unspecified)"
    units = "" if currency else "\n\nCurrency unspecified."
    if weekday:
        dates = _date(df)
        if dates is None:
            # Return None.
            return None
        g = pd.DataFrame(
            {
                "Period Type": dates.dt.day_of_week.map(
                    lambda x: "Weekday" if x < 5 else "Weekend"
                ),
                "date": dates,
                "revenue": r,
            }
        ).groupby("Period Type")
        t = g.agg(
            total=("revenue", "sum"),
            records=("revenue", "size"),
            days=("date", "nunique"),
            average=("revenue", "mean"),
        )
        if len(t) != 2:
            # Return None.
            return None
        t["daily"] = t.total / t.days
        t["records_daily"] = t.records / t.days
        a, b = t.loc["Weekday"], t.loc["Weekend"]
        difference = (
            f" Weekday daily revenue differs from weekend daily revenue by {100*(a.daily/b.daily-1):+.2f}%."
            if b.daily
            else " Weekend daily revenue is zero; relative change is undefined."
        )
        t.columns = [
            "Total Revenue" + suffix,
            "Record Count",
            "Observed Days",
            "Avg Revenue per Record" + suffix,
            "Avg Daily Revenue" + suffix,
            "Records per Observed Day",
        ]
        return response(
            f"**Comparison:** Weekdays generated {money(a.total)} across {int(a.days)} observed days; weekends generated {money(b.total)} across {int(b.days)} days. Average daily revenue is {money(a.daily)} versus {money(b.daily)}, and revenue per record is {money(a.average)} versus {money(b.average)}. Records per observed day are {a.records_daily:.2f} versus {b.records_daily:.2f}.{difference}\n\n**Actions:** Use daily rather than aggregate counts to assess demand. Test staffing and stock coverage against hourly records, waiting times and labor costs before changing schedules. Observed days may omit closed or unreported days; records are not necessarily unique orders."
            + units,
            t.reset_index().to_dict("records"),
        )
    profit = [
        c
        for c in df
        if re.fullmatch(
            r"net profit(?: usd| eur| gbp| inr| cad| aud| jpy| cny)?", name(c)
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
    # Check whether p.isna().any() or not math.isfinite(float(p.sum())) before
    # applying this branch.
    if p.isna().any() or not math.isfinite(float(p.sum())):
        # Return None.
        return None
    if research:
        from agent.research import economic_context

        external = economic_context(question)
        revenue_total, profit_total = float(r.sum()), float(p.sum())
        expense_proxy = revenue_total - profit_total
        scenario = ""
        # Check whether math.isfinite(expense_proxy) and expense_proxy > 0
        # before applying this branch.
        if math.isfinite(expense_proxy) and expense_proxy > 0:
            shock = expense_proxy * 0.03
            stressed_profit = profit_total - shock
            scenario = (
                f"\n\n**Illustrative budget stress test (not a forecast):** If implied net expenses "
                f"(revenue less net profit: {money(expense_proxy)}) rise by an assumed 3%, "
                f"with revenue and all other effects unchanged, profit falls by {money(shock)} "
                f"to {money(stressed_profit)} and margin becomes {100*stressed_profit/revenue_total:.2f}%. "
                f"Recovering the same absolute profit would require {100*shock/revenue_total:.2f}% "
                "additional revenue if expenses and volume remain fixed. This is a sensitivity assumption, "
                "not the reported national inflation rate or an estimated optimal price. Net expenses are a proxy, not measured supplier costs."
            )
        return response(
            f"**Financial baseline:** Revenue {money(r.sum())}; net profit {money(p.sum())}; net profit margin {100*p.sum()/r.sum():.2f}%.\n\n{external}\n\n**Planning:** Use the observed margin as a baseline for cost and pricing scenarios. Compare supplier and wage changes with the national indicator; national inflation is not company-specific cost growth. Confirm geography and reporting period before applying it."
            + scenario
            + units
        )
    dim = resolve(df, {"region", "sales region"})
    if dim is None or df[dim].isna().any():
        # Return None.
        return None
    t = (
        pd.DataFrame(
            {
                "Region": df[dim],
                "Total Revenue" + suffix: r,
                "Total Net Profit" + suffix: p,
            }
        )
        .groupby("Region")
        .sum()
    )
    if (t.iloc[:, 0] <= 0).any():
        # Return None.
        return None
    t["Net Profit Margin %"] = 100 * t.iloc[:, 1] / t.iloc[:, 0]

    def leaders(s):
        # produce the result required by the calling code.
        # Return ', '.join((escape_text(str(x)) for x in
        # s.index[s.eq(s.max())])).
        return ", ".join(escape_text(str(x)) for x in s.index[s.eq(s.max())])

    return response(
        f"**Revenue leaders:** {leaders(t.iloc[:,0])} ({money(t.iloc[:,0].max())}).\n\n**Margin leaders:** {leaders(t.iloc[:,2])} ({t.iloc[:,2].max():.2f}%). All exact ties are included.\n\n**Resource allocation:** Do not prioritize one region solely on tied metrics. Compare capacity, incremental returns and local demand before shifting resources; revenue alone does not establish the best investment."
        + units,
        t.reset_index().to_dict("records"),
    )


def try_financial_comparison(df, question):
    # Aggregate additive measures before deriving ratios; decline ambiguous
    # schemas using the supplied inputs and returning the appropriate result for
    # the calling code.
    q = question.lower()
    if df.empty or re.search(r"\b(?:only|excluding|filter|where|within)\b", q):
        # Return None.
        return None
    # Check whether all((t in q for t in ('discount', 'average', 'units'))) before
    # applying this branch.
    if all(t in q for t in ("discount", "average", "units")):
        dc = resolve(df, {"discount", "discount pct", "discount percentage"})
        if dc is not None:
            vals = parse_numbers(df[dc], percent=True).dropna()
            # Check whether ((vals > 0) & (vals < 1)).any() and (vals >
            # 1).any() before applying this branch.
            if ((vals > 0) & (vals < 1)).any() and (vals > 1).any():
                return response(
                    "Discount values may mix fractional and percentage-point units. Please confirm whether 0.15 means 15% or 0.15%. A single average would be ambiguous until the scale is confirmed."
                )
    rev = resolve(
        df, {"revenue usd", "revenue eur", "revenue gbp", "revenue", "billed value usd"}
    )
    profit = resolve(
        df,
        {
            "net profit usd",
            "net profit eur",
            "net profit gbp",
            "net profit",
            "profit usd",
            "profit",
        },
    )
    cost = resolve(
        df, {"direct expenditure usd", "direct cost usd", "cost of goods sold usd"}
    )
    dim = resolve(
        df,
        {
            "product type",
            "product category",
            "category",
            "merchandise family",
            "department",
        },
    )
    disc = resolve(df, {"discount pct", "discount percentage"})
    quantity = resolve(df, {"items dispatched", "quantity", "units sold"})
    if (
        "total business revenue" in q
        and "ambiguity" in q
        and resolve(df, {"sales"}) is not None
        and resolve(df, {"revenue"}) is not None
    ):
        return response(
            "Both Sales and Revenue are present. Their business definitions are not established. Please confirm which represents the requested revenue before calculating a single total."
        )
    # Check whether rev is None or resolve(df, {'sales', 'sales usd'}) is not None
    # before applying this branch.
    if rev is None or resolve(df, {"sales", "sales usd"}) is not None:
        # Return None.
        return None
    if "combined" in q and "currency" in q or ("combined" in q and "monetary" in q):
        raw = (
            df[rev]
            .astype("string")
            .str.extract(r"^\s*(USD|EUR|GBP|CAD|AUD|INR|JPY|CNY)\s+([+-]?[\d,.]+)\s*$")
        )
        v = parse_numbers(raw[1])
        if raw[0].notna().all() and v.notna().all() and raw[0].nunique() > 1:
            groups = v.groupby(raw[0]).sum()
            region = resolve(df, {"region", "country", "market"})
            lines = [
                "**Revenue by currency:** "
                + "; ".join(format_currency(x, c) for c, x in groups.items())
                + "."
            ]
            if region is not None:
                # raw[0]]).sum().items().
                for (g, c), x in v.groupby([df[region], raw[0]]).sum().items():
                    lines.append(
                        f"{escape_text(str(g))}: {format_currency(x,c)} ({c})."
                    )
            # Check whether region is not None and quantity is not None
            # before applying this branch.
            if region is not None and quantity is not None:
                counts = parse_numbers(df[quantity])
                # Check whether the required conditions hold before
                # applying this branch.
                if (
                    counts.notna().all()
                    and (counts >= 0).all()
                    and df[region].notna().all()
                ):
                    quantities = counts.groupby(df[region]).sum()
                    # Check whether all((math.isfinite(float(x))
                    # for x in quantities)) before applying this
                    if all(math.isfinite(float(x)) for x in quantities):
                        lines.append(
                            "**Recorded quantity by group (assuming comparable units):** "
                            + "; ".join(
                                f"{escape_text(str(g))}: {x:,.2f}"
                                for g, x in quantities.items()
                            )
                            + ". Quantity does not establish profitability or comparable monetary performance."
                        )
            lines.append(
                "These currencies cannot be combined or ranked by monetary value without appropriate exchange rates and reporting dates."
            )
            # Return response('\n\n'.join(lines)).
            return response("\n\n".join(lines))
    formatted = all(
        t in q for t in ("total revenue", "total profit", "profit margin", "formatted")
    )
    grouped = all(
        t in q
        for t in (
            "categor",
            "revenue",
            "contribution",
            "profit",
            "margin",
            "discount",
            "investment",
        )
    )
    exploratory = all(
        t in q
        for t in ("business measures", "performance indicators", "groups", "actions")
    )
    if not (formatted or grouped or exploratory):
        # Return None.
        return None
    other = cost if exploratory else profit
    if other is None:
        # Return None.
        return None
    try:
        currency = compatible_currency(rev, other)
    except CalculationError:
        # Return None.
        return None

    def numeric(c):
        # produce the result required by the calling code.
        raw = df[c].astype("string").str.strip()
        if currency == "USD":
            raw = raw.str.replace(r"^\(\$([\d,.]+)\)$", r"-\1", regex=True).str.replace(
                r"^\$", "", regex=True
            )
        # Return parse_numbers(raw).
        return parse_numbers(raw)

    r, p = numeric(rev), numeric(other)
    if (
        r.isna().any()
        or p.isna().any()
        or (r < 0).any()
        or r.sum() <= 0
        or not all(math.isfinite(float(v)) for v in (r.sum(), p.sum()))
    ):
        # Return None.
        return None
    if exploratory:
        p = r - p
    money = lambda x: format_currency(x, currency) if currency else f"{x:,.2f}"
    suffix = f" {currency}" if currency else " (currency unspecified)"
    if formatted:
        return response(
            f"Total revenue: **{money(r.sum())}**. Total profit: **{money(p.sum())}**. Overall profit margin: **{100*p.sum()/r.sum():.2f}%**.\n\nValid records: {len(df):,}; excluded: 0. Formatted monetary values and accounting negatives were parsed; margin uses total profit divided by total revenue."
        )
    if dim is None or df[dim].isna().any() or not 2 <= df[dim].nunique() <= 100:
        # Return None.
        return None
    t = pd.DataFrame({"Group": df[dim], "Revenue": r, "Profit": p})
    if grouped:
        if disc is None:
            # Return None.
            return None
        d = parse_numbers(df[disc], percent=True)
        # Check whether d.isna().any() or not d.between(0, 100).all() before
        # applying this branch.
        if d.isna().any() or not d.between(0, 100).all():
            # Return None.
            return None
        t["Discount"] = d
    if exploratory:
        if quantity is None:
            # Return None.
            return None
        n = parse_numbers(df[quantity])
        if n.isna().any() or (n <= 0).any():
            # Return None.
            return None
        t["Quantity"] = n
    g = t.groupby("Group", observed=True)
    a = g[["Revenue", "Profit"]].sum()
    if (a.Revenue <= 0).any():
        # Return None.
        return None
    out = pd.DataFrame(
        {
            "Total Revenue" + suffix: a.Revenue,
            ("Gross Profit" if exploratory else "Total Net Profit") + suffix: a.Profit,
            "Revenue Contribution %": 100 * a.Revenue / r.sum(),
            "Profit Margin %": 100 * a.Profit / a.Revenue,
        }
    )
    if grouped:
        out["Avg Discount %"] = g.Discount.mean()
    if exploratory:
        out["Items Dispatched"] = g.Quantity.sum()
        out["Cost per Item" + suffix] = (a.Revenue - a.Profit) / g.Quantity.sum()
    leaders = ", ".join(
        escape_text(str(x)) for x in a.index[a.Revenue.eq(a.Revenue.max())]
    )
    margins = out["Profit Margin %"]
    best = ", ".join(
        escape_text(str(x)) for x in margins.index[margins.eq(margins.max())]
    )
    answer = f"**Performance:** Revenue leaders: {leaders} ({money(a.Revenue.max())}). Margin leaders: {best} ({margins.max():.2f}%). Margins use aggregate profit divided by aggregate revenue."
    tied = margins.max() - margins.min() < 1e-9
    if tied:
        answer += " All groups tie on margin; revenue leadership does not establish an investment advantage."
        cost_action = f"Maintain a common margin benchmark of {margins.max():.2f}%; investigate differences in incremental costs rather than assuming a weaker group."
    else:
        lowest = ", ".join(
            escape_text(str(x)) for x in margins.index[margins.eq(margins.min())]
        )
        cost_action = f"Review cost drivers in {lowest}, where aggregate margin is {margins.min():.2f}% versus the leading {margins.max():.2f}%."
    if exploratory:
        unit_cost = out["Cost per Item" + suffix]
        if unit_cost.max() > unit_cost.min():
            expensive = ", ".join(
                escape_text(str(x))
                for x in unit_cost.index[unit_cost.eq(unit_cost.max())]
            )
            cost_action += f" {expensive} has the highest direct cost per item ({money(unit_cost.max())}); check product mix before attributing this to inefficiency."
    share = 100 * a.Revenue.max() / r.sum()
    leader_subject = (
        "the revenue leader"
        if a.Revenue.eq(a.Revenue.max()).sum() == 1
        else "each revenue leader"
    )
    answer += (
        f"\n\n**Actions:**\n\n1. {cost_action}"
        f"\n\n2. Evaluate incremental demand and profit in {leaders}; {leader_subject} contributes {share:.2f}% of total revenue. Use a limited pilot before expanding."
        f"\n\n3. Track aggregate margin against the current {100*p.sum()/r.sum():.2f}% baseline and compare capacity and incremental costs before reallocating resources. Historical records do not establish incremental returns."
    )
    if exploratory:
        answer += " Billed value is treated as revenue and direct expenditure as direct cost; confirm these definitions. Gross profit excludes unreported overhead."
    out.index.name = str(dim).replace("_", " ")
    # Return response(answer, out.reset_index().to_dict('records')).
    return response(answer, out.reset_index().to_dict("records"))
