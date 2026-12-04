import re
import math
import pandas as pd
from agent.result_formatter import escape_text
from agent.currency_units import get_explicit_currency, format_currency


def _name(value):
    # Return re.sub('[^a-z0-9]+', ' ', str(value).lower()).strip().
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _unique(df, predicate):
    matches = [c for c in df.columns if predicate(_name(c))]
    # Return matches[0] if len(matches) == 1 else None.
    return matches[0] if len(matches) == 1 else None


def _response(answer, table=None):
    # the result required by the calling code.
    # Return {'answer': answer, 'table': table, 'error': None}.
    return {"answer": answer, "table": table, "error": None}


def _date(df):
    column = _unique(
        df,
        lambda n: n
        in {
            "date",
            "sale date",
            "sales date",
            "transaction date",
            "order date",
            "purchase date",
        },
    )
    if column is None:
        # Return None.
        return None
    raw = df[column].astype(str)
    # Check whether not raw.str.fullmatch('\\d{4}-\\d{2}-\\d{2}').all() before
    # applying this branch.
    if not raw.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        # Return None.
        return None
    dates = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")
    # Return dates if dates.notna().all() else None.
    return dates if dates.notna().all() else None


def try_evidence_report(df, question):
    # produce the result required by the calling code.
    q = question.lower().strip().rstrip(".?!")
    if (
        re.fullmatch(
            r"(?:analyze|review|describe) (?:this|the) dataset and (?:explain|describe|report) its structure, data quality, date coverage, and limitations",
            q,
        )
        or q
        == "describe the dataset's contents, reporting period, data quality issues, and what business conclusions cannot be drawn from it"
    ):
        dates = _date(df)
        coverage = (
            f"Observed dates run from {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}."
            if dates is not None and len(dates)
            else "A unique, fully valid ISO date column could not be established."
        )
        return _response(
            f"**Structure:** The dataset contains {len(df):,} rows and {len(df.columns):,} columns. Column names: "
            + ", ".join(escape_text(str(c)) for c in df.columns[:30])
            + f".\n\n**Data quality:** There are {int(df.isna().sum().sum()):,} missing cells and {int(df.duplicated().sum()):,} repeated full rows beyond their first occurrence. These checks do not establish that all values are accurate.\n\n**Date coverage:** {coverage}\n\n**Limitations:** Row counts are not necessarily unique transactions or customers. Observed date coverage does not establish continuous reporting, representativeness, or causality. Business metrics require appropriate units and denominators."
        )
    # Narrow intent contracts: do not intercept filters, extra tasks, or unsupported measures.
    executive = bool(
        re.fullmatch(
            r"(?:prepare|create|write|provide) an executive summary with (?:five|5) (?:important|key) findings, (?:three|3) actionable recommendations, and (?:the main |key )?limitations(?: of the analysis)?",
            q,
        )
    )
    strategies = bool(
        re.fullmatch(
            r"recommend (?:three|3) actionable strategies to improve (?:[a-z -]+ )?sales performance based on product popularity, revenue, and purchasing times\. support each recommendation with calculated evidence",
            q,
        )
    )
    leaders = bool(
        re.fullmatch(
            r"which (?:product|item|beverage) has the highest number of sales records, and which generates the most revenue\? explain the difference",
            q,
        )
    )
    staffing = bool(
        re.fullmatch(
            r"(?:identify|find|rank) the (?:three|3) busiest hours(?: of the day)? based on sales record counts and (?:recommend|suggest) staffing adjustments",
            q,
        )
    )
    removal = bool(
        re.fullmatch(
            r"identify the lowest-performing (?:product|item|beverage) types and evaluate whether they should be removed from the menu",
            q,
        )
    )
    monthly = bool(
        re.fullmatch(
            r"analyze monthly sales revenue trends in chronological order, separating months from different years\. explain the major changes",
            q,
        )
    )
    daypart = bool(
        re.fullmatch(
            r"compare morning, afternoon, and night by sales record count, total revenue, and average sales amount\. explain the business implications",
            q,
        )
    )
    pricing = bool(
        re.fullmatch(
            r"recommend pricing strategies using this dataset and the latest available inflation and gdp growth data for (?:the )?[a-z ]+\. explain how the external evidence relates to your recommendations",
            q,
        )
    )
    totals = bool(
        re.fullmatch(
            r"(?:calculate|report|show) (?:the )?total (?:recorded )?sales revenue and average sales amount per record",
            q,
        )
    )
    # Explicit alternate contracts retain the same deliverables without swallowing filters.
    executive |= (
        q
        == "write a management report containing five key findings, three evidence-based actions, and the main data limitations"
    )
    leaders |= (
        q
        == "determine which products lead in purchase frequency and revenue. explain why the two leaders differ using calculated average sales amounts"
    )
    monthly |= (
        q
        == "show monthly revenue over time, identify the largest increases and decreases, and flag any incomplete reporting periods"
    )
    monthly |= bool(
        re.fullmatch(
            r"analyze monthly (?:sales )?revenue trends, identify the highest revenue month and the largest month-over-month increases and decreases\. explain the implications and identify incomplete reporting periods",
            q,
        )
    )
    staffing |= (
        q
        == "determine the three busiest purchasing hours and suggest how management could adjust employee scheduling based on the results"
    )
    strategies |= (
        q
        == "suggest three practical ways to improve sales performance using product demand, revenue contribution, and purchasing patterns. include numerical evidence for each suggestion"
    )
    removal |= (
        q
        == "which products are underperforming, and is there sufficient evidence to justify discontinuing them"
    )
    monthly |= all(
        term in q
        for term in ("monthly", "sales", "gains", "losses", "incomplete", "percentage")
    ) and not re.search(r"\b(?:only|excluding|filter|where)\b", q)
    if not any(
        (
            executive,
            strategies,
            leaders,
            staffing,
            removal,
            monthly,
            daypart,
            pricing,
            totals,
        )
    ):
        # Return None.
        return None
    revenue = _unique(
        df,
        lambda n: n
        in {
            "sales",
            "revenue",
            "sales revenue",
            "sales amount",
            "transaction amount",
            "money",
        }
        or bool(
            re.fullmatch(
                r"(?:sales|revenue|sales revenue|sales amount) (?:usd|eur|gbp|cad|aud|inr|jpy|cny)",
                n,
            )
        ),
    )
    if (
        revenue is None
        or df.empty
        or not pd.api.types.is_numeric_dtype(df[revenue])
        or pd.api.types.is_bool_dtype(df[revenue])
    ):
        # Return None.
        return None
    # A generic money column alone is insufficient to establish revenue for an executive report.
    if _name(revenue) == "money" and not any(
        _name(c) in {"payment type", "cash type", "payment method"} for c in df.columns
    ):
        # Return None.
        return None
    # Check whether pd.api.types.is_complex_dtype(df[revenue]) before applying
    # this branch.
    if pd.api.types.is_complex_dtype(df[revenue]):
        # Return None.
        return None
    values = df[revenue].astype(float)
    if (
        values.isna().any()
        or pd.api.types.is_complex_dtype(values)
        or not all(math.isfinite(float(v)) and v >= 0 for v in values)
        or not math.isfinite(float(values.sum()))
        or values.sum() <= 0
    ):
        # Return None.
        return None
    currency = get_explicit_currency(revenue)

    def amount(v):
        # produce the result required by the calling code.
        # Return format_currency(v, currency) if currency else f'{v:,.2f}'.
        return format_currency(v, currency) if currency else f"{v:,.2f}"

    units = (
        ""
        if currency
        else "\n\nMonetary amounts use unspecified dataset currency units."
    )
    total = float(values.sum())
    if totals:
        return _response(
            f"Total recorded revenue is **{amount(total)}**.\n\nAverage sales amount per record is **{amount(total/len(df))}**."
            + units
        )

    def groups(column):
        # produce the result required by the calling code.
        if column is None or df[column].isna().any() or df[column].nunique() > 200:
            # Return None.
            return None
        g = (
            values.groupby(df[column], observed=True)
            .agg(["count", "sum", "mean"])
            .reset_index()
        )
        g.columns = [
            str(column),
            "Sales Record Count",
            "Total Revenue"
            + (f" {currency}" if currency else " (currency unspecified)"),
            "Average Sales Amount"
            + (f" {currency}" if currency else " (currency unspecified)"),
        ]
        # Return g.
        return g

    product = _unique(
        df,
        lambda n: n
        in {
            "product",
            "item",
            "category",
            "product type",
            "item type",
            "beverage type",
            "product name",
            "item name",
        }
        or (
            _name(revenue) == "money"
            and n.endswith(" name")
            and not any(
                x in n
                for x in (
                    "customer",
                    "employee",
                    "supplier",
                    "company",
                    "region",
                    "month",
                    "day",
                    "year",
                    "week",
                    "date",
                    "time",
                    "store",
                    "branch",
                    "location",
                    "brand",
                    "country",
                    "city",
                )
            )
        ),
    )
    hour = _unique(
        df, lambda n: n in {"hour", "hour of day", "sales hour", "transaction hour"}
    )
    period = _unique(df, lambda n: n in {"time of day", "daypart", "day part"})
    products = (
        groups(product) if leaders or removal or strategies or executive else None
    )
    hours = groups(hour) if staffing or strategies or executive else None
    periods = groups(period) if daypart or strategies or executive else None
    if hours is not None and (
        not pd.api.types.is_numeric_dtype(df[hour])
        or not df[hour].between(0, 23).all()
        or not (df[hour] % 1 == 0).all()
    ):
        hours = None
    if pricing:
        from agent.research import economic_context

        external = economic_context(question) or "External evidence unavailable."
        inflation = next(
            (
                line
                for line in external.splitlines()
                if line.startswith("Consumer price inflation,")
            ),
            "No verified inflation observation is available.",
        )
        gdp = next(
            (
                line
                for line in external.splitlines()
                if line.startswith("Real GDP growth,")
            ),
            "No verified GDP observation is available.",
        )
        return _response(
            f"**Pricing baseline:** Recorded revenue is {amount(total)} across {len(df):,} records, averaging {amount(total/len(df))}.\n\n**1. Review price and cost exposure.** Use the observed average as a baseline for controlled pricing tests. {inflation} National consumer inflation is not the business's own cost growth. Measure contribution margin and demand before changing prices.\n\n**2. Test customer response.** {gdp} National output growth is not demand for these products. Test small price or bundle changes against the baseline and compare record counts and margins. Do not infer an optimal price or elasticity from aggregate revenue.\n\n**External evidence and applicability**\n\n{external}\n\nConfirm the dataset geography, period, costs and quantities before applying national indicators."
            + units
        )
    if monthly:
        dates = _date(df)
        if dates is None:
            # Return None.
            return None
        monthly_values = values.groupby(dates.dt.to_period("M")).sum().sort_index()
        if (
            len(monthly_values) < 2
            or len(monthly_values) > 200
            or any(
                b.ordinal - a.ordinal != 1
                for a, b in zip(monthly_values.index, monthly_values.index[1:])
            )
        ):
            # Return None.
            return None
        changes = monthly_values.diff()
        rows = [
            {
                "Year Month": str(m),
                "Total Revenue"
                + (f" {currency}" if currency else " (currency unspecified)"): float(v),
                "MoM Change"
                + (f" {currency}" if currency else " (currency unspecified)"): (
                    None if i == 0 else float(changes.iloc[i])
                ),
                "MoM Change %": (
                    None
                    if i == 0 or monthly_values.iloc[i - 1] == 0
                    else float(100 * changes.iloc[i] / monthly_values.iloc[i - 1])
                ),
            }
            for i, (m, v) in enumerate(monthly_values.items())
        ]
        high, low = changes.idxmax(), changes.idxmin()
        pct = 100 * changes / monthly_values.shift(1).replace(0, float("nan"))
        pct = pct.dropna()
        text = f"**Monthly trends:** Recorded revenue peaked in {monthly_values.idxmax()} at {amount(monthly_values.max())}. The largest signed month-to-month change was {amount(changes[high])} in {high}, and the smallest was {amount(changes[low])} in {low}. These are observed changes, not evidence of their causes. Review demand, product mix and operating days around the peak and subsequent decline before changing purchasing or staffing."
        if not pct.empty:
            text += f" Largest percentage change: {pct.max():+.2f}% ({pct.idxmax()}); smallest: {pct.min():+.2f}% ({pct.idxmin()})."
        if dates.min().day != 1 or dates.max().day != dates.max().days_in_month:
            text += f"\n\n**Coverage limitation:** Observations span {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}; at least one boundary month is partial and should not be treated as a complete month."
            partial = []
            if dates.min().day != 1:
                partial.append(str(dates.min().to_period("M")))
            # Check whether dates.max().day != dates.max().days_in_month
            # before applying this branch.
            if dates.max().day != dates.max().days_in_month:
                partial.append(str(dates.max().to_period("M")))
            for row in rows:
                row["Partial Observed Coverage"] = row["Year Month"] in partial
            text += (
                " Partial observed coverage: " + ", ".join(dict.fromkeys(partial)) + "."
            )
        # Return _response(text + units, rows).
        return _response(text + units, rows)
    if leaders and products is not None:
        a = products.iloc[products.iloc[:, 1].argmax()]
        b = products.iloc[products.iloc[:, 2].argmax()]
        if (products.iloc[:, 1] == a.iloc[1]).sum() > 1 or (
            products.iloc[:, 2] == b.iloc[2]
        ).sum() > 1:
            # Return None.
            return None
        return _response(
            f"**Product performance:** {escape_text(str(a.iloc[0]))} leads by recorded sales count ({int(a.iloc[1]):,}); {escape_text(str(b.iloc[0]))} leads by recorded revenue ({amount(b.iloc[2])}). Their respective average sales amounts are {amount(a.iloc[3])} and {amount(b.iloc[3])}. Revenue reflects both record count and average amount; neither measure establishes profitability."
            + units,
            products.to_dict("records"),
        )
    # Check whether staffing and hours is not None and (len(hours) >= 3) before
    # applying this branch.
    if staffing and hours is not None and len(hours) >= 3:
        top = hours.sort_values(hours.columns[1], ascending=False, kind="stable").head(
            3
        )
        labels = ", ".join(f"{int(v):02d}:00" for v in top.iloc[:, 0])
        count = int(top.iloc[:, 1].sum())
        return _response(
            f"**Staffing recommendation:** Review staffing coverage at {labels} (three highest-count hours, ties ordered by hour), which together account for {count:,} records ({100*count/len(df):.2f}% of recorded sales). Test shifting flexible duties away from these hours. Measure waiting times and labor costs before increasing staffing; sales counts alone cannot establish required headcount.",
            top.iloc[:, :2].to_dict("records"),
        )
    if (
        daypart
        and periods is not None
        and set(periods.iloc[:, 0].astype(str).str.lower())
        == {"morning", "afternoon", "night"}
    ):
        a = periods.iloc[periods.iloc[:, 1].argmax()]
        b = periods.iloc[periods.iloc[:, 2].argmax()]
        c = periods.iloc[periods.iloc[:, 3].argmax()]
        return _response(
            f"**Business implications:** {escape_text(str(a.iloc[0]))} has the most records ({int(a.iloc[1]):,}), while {escape_text(str(b.iloc[0]))} leads revenue ({amount(b.iloc[2])}). {escape_text(str(c.iloc[0]))} has the highest average amount ({amount(c.iloc[3])}). Review capacity in the highest-volume period and test offers in lower-value periods; unequal period lengths and costs may affect decisions."
            + units,
            periods.to_dict("records"),
        )
    # Check whether removal and products is not None and (len(products) >= 3)
    # before applying this branch.
    if removal and products is not None and len(products) >= 3:
        low = products.sort_values(products.columns[2]).head(3)
        evidence = "; ".join(
            f"{escape_text(str(r[0]))}: {amount(r[2])} across {int(r[1]):,} records"
            for r in low.itertuples(index=False, name=None)
        )
        return _response(
            f"**Lowest recorded revenue:** {evidence}.\n\n**Evaluation:** Do not remove these products based on revenue alone. Review contribution margins, stock availability, substitution effects and customer demand, then test changes before permanent removal. The dataset does not establish the financial effect of removing an item."
            + units,
            low.to_dict("records"),
        )
    if (
        (executive or strategies)
        and products is not None
        and hours is not None
        and periods is not None
        and len(products) >= 2
        and len(hours) >= 3
        and len(periods) >= 2
    ):
        top = products.sort_values(products.columns[2], ascending=False).head(2)
        peak = hours.sort_values(hours.columns[1], ascending=False).head(3)
        weak = periods.iloc[periods.iloc[:, 3].argmin()]
        strong = periods.iloc[periods.iloc[:, 3].argmax()]
        names = " and ".join(escape_text(str(v)) for v in top.iloc[:, 0])
        share = 100 * top.iloc[:, 2].sum() / total
        labels = ", ".join(f"{int(v):02d}:00" for v in peak.iloc[:, 0])
        count = int(peak.iloc[:, 1].sum())
        recommendations = f"**1. Prioritize leading products.** {names} account for {share:.2f}% of recorded revenue. Test prominent placement and availability improvements. Track incremental contribution margin before expanding.\n\n**2. Review peak-hour capacity.** {labels} account for {count:,} records ({100*count/len(df):.2f}%). Test shifting flexible work away from these periods. Monitor waiting times and labor costs.\n\n**3. Test offers in lower-value periods.** {escape_text(str(weak.iloc[0]))} averages {amount(weak.iloc[3])}, versus {amount(strong.iloc[3])} in {escape_text(str(strong.iloc[0]))}. Test targeted offers rather than assuming a causal effect. Measure incremental profit before expanding."
        findings = f"**Five findings**\n\n1. Recorded revenue totals {amount(total)}.\n2. There are {len(df):,} records.\n3. Average recorded amount is {amount(total/len(df))}.\n4. {names} account for {share:.2f}% of revenue.\n5. The three busiest hours account for {count:,} records."
        return _response(
            (findings + "\n\n**Recommendations**\n\n" if executive else "")
            + recommendations
            + "\n\n**Limitations:** Revenue and record counts do not establish profitability, unique customers, causal effects or staffing needs. Validate costs, capacity and reporting coverage before implementing changes."
            + units
        )
    # Return None.
    return None
