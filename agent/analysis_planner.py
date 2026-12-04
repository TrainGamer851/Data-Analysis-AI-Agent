import re
import numpy as np
from agent import calculation_library as lib
from agent.debug_logger import debug_log, DebugTimer
from agent.result_formatter import escape_text, format_formula
from agent.currency_units import get_explicit_currency


# Attempt to planned analysis.
def try_planned_analysis(df, question):
    timer = DebugTimer("PLANNER")
    debug_log("PLANNER", "Checking trusted calculation registry")
    q = question.strip().rstrip("?.!").strip()
    # Explicit wording keeps legacy routes and compound questions unchanged.
    match = re.fullmatch(
        r"(?:please\s+)?(?:now\s+)?(?:calculate|compute|find|what is) (?:the )?(?:overall )?(.+)",
        q,
        re.I,
    )
    # Return `None` when `not match`.
    if not match:
        return None
    intent = match.group(1).lower()
    intent = re.sub(r"\s+using the same (?:data|dataset)$", "", intent)
    intent = {
        "return on advertising spend (roas)": "roas",
        "return on advertising spend": "roas",
        "return on ad spend (roas)": "roas",
        "headcount": "employee headcount",
        "number of employees": "employee headcount",
        "total employee headcount": "employee headcount",
    }.get(intent, intent)
    stat = re.fullmatch(
        r"(mean|median|minimum|maximum|sum|sample variance|sample standard deviation|population variance|population standard deviation) of column (.+)",
        match.group(1),
        re.I,
    )
    percentile = re.fullmatch(
        r"(\d+(?:\.\d+)?) percentile of column (.+)", match.group(1), re.I
    )
    correlation = re.fullmatch(
        r"(pearson|spearman|kendall) correlation of columns (.+) and (.+)",
        match.group(1),
        re.I,
    )
    try:
        formula = None
        unit = None
        # Update `(value, unit, formula)` when `intent in lib.RATIOS`.
        if intent in lib.RATIOS:
            value, unit, formula = lib.ratio(df, intent)
        # Calculate the requested correlation when `correlation`.
        elif correlation:
            from agent.sandbox_worker import safe_correlation

            method, left, right = correlation.groups()
            lc, rc = lib.resolve_column(df, left), lib.resolve_column(df, right)
            lib.numeric(df, lc)
            lib.numeric(df, rc)
            value = safe_correlation(df[lc], df[rc], method.lower())
            # Raise `lib.CalculationError` when `not np.isfinite(value)`.
            if not np.isfinite(value):
                raise lib.CalculationError(
                    "Correlation is undefined for these observations."
                )
            answer = f"The {method.title()} correlation coefficient is **{value:.4f}**.\n\nCorrelation does not establish causation."
            debug_log("PLANNER", "Trusted correlation completed; no LLM request")
            return {"answer": answer, "table": None, "error": None}
        # Update `(fc, price, cost)` when `intent == 'break even units'`.
        elif intent == "break even units":
            fc, price, cost = [
                lib.resolve_column(df, c, True)
                for c in ("fixed_costs", "unit_price", "unit_variable_cost")
            ]
            lib.compatible_currency(fc, price, cost)
            # Raise `lib.CalculationError` when `len(df) != 1`.
            if len(df) != 1:
                raise lib.CalculationError(
                    "Break-even requires one scenario with fixed costs and per-unit prices and costs."
                )
            value = np.ceil(
                lib.divide(
                    lib.numeric(df, fc, True)[0],
                    lib.numeric(df, price, True)[0] - lib.numeric(df, cost, True)[0],
                )
            )
            formula = "Fixed costs / (unit price − unit variable cost), rounded up"
        # Update `(metric, name)` when `stat`.
        elif stat:
            metric, name = stat.groups()
            c = lib.resolve_column(df, name)
            value = lib.describe(df, c, metric.lower())
            unit = None if "variance" in metric.lower() else get_explicit_currency(c)
        # Update `(p, name)` when `percentile`.
        elif percentile:
            p, name = percentile.groups()
            p = float(p)
            # Raise `lib.CalculationError` when `not 0 <= p <= 100`.
            if not 0 <= p <= 100:
                raise lib.CalculationError("Percentile must be between 0 and 100.")
            c = lib.resolve_column(df, name)
            value = float(np.percentile(lib.numeric(df, c), p))
            unit = get_explicit_currency(c)
        # Update `(value, unit)` when `intent == 'total inventory value'`.
        elif intent == "total inventory value":
            value, unit = lib.inventory_value(df)
            formula = "Sum of stock on hand × unit cost for each record"
        # Update `value` when `intent == 'employee headcount'`.
        elif intent == "employee headcount":
            value = lib.unique_ids(df, "employee_id").nunique()
            formula = "Distinct employee identifiers in the uploaded records"
        # Update `(value, unit)` when `intent == 'repeat purchase rate'`.
        elif intent == "repeat purchase rate":
            value, unit = lib.repeat_purchase_rate(df), "%"
            formula = (
                "Customers with multiple distinct orders / distinct customers × 100"
            )
        # Call `debug_log` when no earlier condition matches.
        else:
            debug_log("PLANNER", "No exact trusted intent; retaining existing AI route")
            return None
        label = {
            "roas": "ROAS",
            "marketing roi": "marketing ROI (advertising-return proxy)",
            "investment roi": "investment ROI",
        }.get(intent, intent)
        display_value = (
            f"{value:,.2f}"
            if intent == "total inventory value" and unit is None
            else lib.display(value, unit)
        )
        answer = f"The {escape_text(label)} is **{display_value}**."
        if intent == "total inventory value" and unit is None:
            answer += " Currency is unspecified."
        if intent in {"roas", "return on ad spend"}:
            answer = f"Return on advertising spend (ROAS) is **{value:,.2f}×**. Each unit of advertising spend corresponds to {value:,.2f} units of recorded revenue; this does not establish profitability or incremental impact."
        elif intent == "marketing roi":
            answer += " This advertising-return proxy excludes other costs and does not establish overall profitability."
        elif intent == "employee headcount":
            answer += " Repeated employee identifiers are counted once; this is not necessarily current active headcount."
        if formula:
            answer += f"\n\nCalculation: {format_formula(formula)}."
        debug_log("PLANNER", f"Trusted calculation completed: {intent}; no LLM request")
        return {"answer": answer, "table": None, "error": None}
    except lib.CalculationError as exc:
        debug_log("PLANNER", f"Clarification required: {exc}")
        return {"answer": escape_text(str(exc)), "table": None, "error": None}
    finally:
        timer.finish("Trusted route check finished")
