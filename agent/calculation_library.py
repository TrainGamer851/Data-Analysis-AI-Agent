import math
import numpy as np
import pandas as pd
from agent.currency_units import get_explicit_currency, format_currency
from agent.dataset_schema import identify_business_concepts, normalize_column_name


class CalculationError(ValueError):
    pass


# Resolve column.
def resolve_column(df, name, concept=False):
    matches = [
        c
        for c in df.columns
        if (
            name in identify_business_concepts(c)
            if concept
            else normalize_column_name(c) == normalize_column_name(name)
        )
    ]
    # Raise `CalculationError` when `len(matches) != 1`.
    if len(matches) != 1:
        raise CalculationError(
            f"Please specify a unique column for {name} (found {len(matches)} candidates)."
        )
    return matches[0]


# Validate a dataframe column and return its finite numeric values.
def numeric(df, column, nonnegative=False):
    s = df[column]
    # Raise `CalculationError` when `not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or...`.
    if (
        not pd.api.types.is_numeric_dtype(s)
        or pd.api.types.is_bool_dtype(s)
        or pd.api.types.is_complex_dtype(s)
    ):
        raise CalculationError(
            f"Column {column} must contain numeric values with consistent units."
        )
    a = s.to_numpy(dtype=float, na_value=np.nan)
    # Raise `CalculationError` when `not len(a) or not np.isfinite(a).all()`.
    if not len(a) or not np.isfinite(a).all():
        raise CalculationError(
            f"Column {column} contains missing or nonfinite values, or is empty. Please clean the data first."
        )
    # Raise `CalculationError` when `nonnegative and (a < 0).any()`.
    if nonnegative and (a < 0).any():
        raise CalculationError(
            f"Column {column} must be nonnegative for this calculation."
        )
    return a


# Divide by a denominator after verifying it is finite and positive.
def divide(n, d):
    # Raise `CalculationError` when `not math.isfinite(float(d)) or d <= 0`.
    if not math.isfinite(float(d)) or d <= 0:
        raise CalculationError("The denominator must be finite and positive.")
    return n / d


# Check that the requested columns use compatible currencies.
def compatible_currency(*columns):
    units = [get_explicit_currency(c) for c in columns]
    # Raise `CalculationError` when `any(units) and len(set(units)) != 1`.
    if any(units) and len(set(units)) != 1:
        raise CalculationError(
            "Currency units differ or are unspecified. Please confirm consistent currency units."
        )
    return units[0]


# Format a calculated value for display.
def display(value, unit=None):
    # Raise `CalculationError` when `not math.isfinite(float(value))`.
    if not math.isfinite(float(value)):
        raise CalculationError("The calculated result is not finite.")
    # Return the selected result when `unit == '%'`.
    if unit == "%":
        return f"{value:,.2f}%"
    # Return the selected result when `unit`.
    if unit:
        return format_currency(value, unit)
    return f"{value:,.4f}".rstrip("0").rstrip(".")


# Each ratio uses sums over the uploaded records, not averages of row ratios.
RATIOS = {
    "return on ad spend": ("revenue", "advertising_spend", 1, False, True),
    "roas": ("revenue", "advertising_spend", 1, False, True),
    "marketing roi": ("revenue", "advertising_spend", 100, True, True),
    "customer acquisition cost": ("acquisition_cost", "new_customers", 1, False, False),
    "conversion rate": ("conversions", "clicks", 100, False, False),
    "click through rate": ("clicks", "impressions", 100, False, False),
    "cost per conversion": ("advertising_spend", "conversions", 1, False, False),
    "inventory turnover": (
        "cost_of_goods_sold",
        "average_inventory_value",
        1,
        False,
        True,
    ),
    "employee attrition rate": (
        "employee_departures",
        "average_headcount",
        100,
        False,
        False,
    ),
    "gross profit margin": ("gross_profit", "revenue", 100, False, True),
    "net profit margin": ("net_profit", "revenue", 100, False, True),
    "investment roi": ("investment_return", "investment_cost", 100, True, True),
}


# Calculate the requested business ratio from its source columns.
def ratio(df, metric):
    n, d, scale, subtract, same_currency = RATIOS[metric]
    nc, dc = resolve_column(df, n, True), resolve_column(df, d, True)
    # Call `compatible_currency` when `same_currency`.
    if same_currency:
        compatible_currency(nc, dc)
    a, b = numeric(
        df, nc, nonnegative=n not in {"gross_profit", "net_profit", "investment_return"}
    ), numeric(df, dc, True)
    numerator, denominator = float(a.sum()), float(b.sum())
    # Raise `CalculationError` when `metric in {'conversion rate', 'click through rate'} and (a > b).any()`.
    if metric in {"conversion rate", "click through rate"} and (a > b).any():
        raise CalculationError(
            "Event counts exceed the corresponding opportunity counts."
        )
    value = (
        divide(numerator - denominator if subtract else numerator, denominator) * scale
    )
    unit = (
        "%"
        if scale == 100
        else (
            get_explicit_currency(nc)
            if metric in {"customer acquisition cost", "cost per conversion"}
            else None
        )
    )
    return (
        value,
        unit,
        f"({'sum(' + str(nc) + ') - ' + 'sum(' + str(dc) + ')' if subtract else 'sum(' + str(nc) + ')'}) / sum({dc})"
        + (" × 100" if scale == 100 else ""),
    )


# Describe the calculated metric and its interpretation.
def describe(df, column, metric):
    a = numeric(df, column)
    # Raise `CalculationError` when `metric in {'sample variance', 'sample standard deviation'} and len(a) < 2`.
    if metric in {"sample variance", "sample standard deviation"} and len(a) < 2:
        raise CalculationError("At least two observations are required.")
    funcs = {
        "mean": np.mean,
        "median": np.median,
        "minimum": np.min,
        "maximum": np.max,
        "sum": np.sum,
        "sample variance": lambda x: np.var(x, ddof=1),
        "sample standard deviation": lambda x: np.std(x, ddof=1),
        "population variance": np.var,
        "population standard deviation": np.std,
    }
    return float(funcs[metric](a))


# Calculate inventory value from quantities and unit costs.
def inventory_value(df):
    q, c = [resolve_column(df, x, True) for x in ("inventory_quantity", "unit_cost")]
    # Repeated item identifiers may represent separate locations or snapshots.
    identifiers = [
        col
        for col in df.columns
        if normalize_column_name(col)
        in {"sku", "product id", "item id", "inventory id"}
    ]
    for identifier in identifiers:
        ids = df[identifier].astype("string").str.strip()
        # ids.duplicated().any() before applying this branch.
        if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
            raise CalculationError(
                f"Missing or repeated identifiers in {identifier}. Confirm whether rows "
                "represent separate stock locations, snapshots, or duplicate records before totaling inventory."
            )
    return float(
        np.dot(numeric(df, q, True), numeric(df, c, True))
    ), get_explicit_currency(c)


# Count distinct non-missing identifiers in the requested column.
def unique_ids(df, concept):
    c = resolve_column(df, concept, True)
    s = df[c]
    # Raise `CalculationError` when `s.isna().any() or s.astype(str).str.strip().eq('').any()`.
    if s.isna().any() or s.astype(str).str.strip().eq("").any():
        raise CalculationError(f"Missing identifiers in {c}.")
    return s


# Calculate the share of customers who made repeat purchases.
def repeat_purchase_rate(df):
    customers, orders = unique_ids(df, "customer_id"), unique_ids(df, "order_id")
    pairs = pd.DataFrame({"customer": customers, "order": orders}).drop_duplicates()
    # Raise `CalculationError` when `pairs['order'].duplicated().any()`.
    if pairs["order"].duplicated().any():
        raise CalculationError("An order belongs to multiple customers.")
    counts = pairs.groupby("customer")["order"].nunique()
    return divide(int((counts > 1).sum()), len(counts)) * 100


def validate_fallback_scalar(df, question, result):
    # rules to produce the result required by the calling code.
    # Independently verifies explicit whole-column aggregate requests without trusting generated code or its accompanying explanation.
    import re

    match = re.fullmatch(
        r"(?:please )?(?:calculate|compute|find|what is) (?:the )?(sum|mean|median|minimum|maximum) of column (.+?)[?.!]?$",
        question.strip(),
        re.I,
    )
    if not match:
        return None
    try:
        metric, name = match.groups()
        expected = describe(df, resolve_column(df, name), metric.lower())
    except CalculationError:
        return None
    if type(result) not in (int, float) or not math.isclose(
        result, expected, rel_tol=1e-9, abs_tol=1e-9
    ):
        return "The generated result did not match an independent calculation. Please retry the analysis."
    return None


def validate_fallback_grouped(df, question, result):
    # Independently recompute explicitly requested grouped aggregates and ratios, checking complete group coverage and numeric agreement before presentation.
    import re

    # Recognize only explicit requests with unambiguous source columns and no additional filters.
    match = re.fullmatch(
        r"(?:calculate|compute|show) (?:the )?(sum|mean|median|minimum|maximum) of column (.+?) by column (.+?)[?.!]?",
        question.strip(),
        re.I,
    )
    ratio = re.fullmatch(
        r"(?:calculate|compute|show) (?:the )?ratio of sum of column (.+?) to sum of column (.+?) by column (.+?)[?.!]?",
        question.strip(),
        re.I,
    )
    if not match and not ratio:
        # Leave unsupported requests to the existing fallback without claiming verification.
        return None
    error = "The generated grouped result could not be independently verified. Please retry or clarify the analysis."
    try:
        # Resolve exact column names and reject ambiguous or incomplete source data.
        if match:
            metric, measure, group = match.groups()
            measure = resolve_column(df, measure)
        else:
            measure, denominator, group = ratio.groups()
            measure = resolve_column(df, measure)
            denominator = resolve_column(df, denominator)
            numeric(df, denominator, True)
        group = resolve_column(df, group)
        numeric(df, measure)
        if (
            df[group].isna().any()
            or group == measure
            or (ratio and group == denominator)
        ):
            # Avoid silently excluding missing groups or interpreting a measure as its own dimension.
            return error
        expected = {}
        # Recalculate each group directly from source rows rather than generated code.
        for key, rows in df.groupby(group, observed=True, sort=False):
            if ratio:
                # Use the ratio of sums rather than the mean of individual row ratios.
                value = divide(
                    numeric(rows, measure).sum(), numeric(rows, denominator).sum()
                )
            else:
                # Apply the requested aggregate to the complete group.
                value = describe(rows, measure, metric.lower())
            expected[str(key)] = float(value)
        if (
            len(expected) != df[group].nunique()
            or not isinstance(result, list)
            or len(result) != len(expected)
        ):
            # Reject missing, extra or ambiguously represented groups.
            return error
        seen = set()
        # Compare every returned row against the independently computed group value.
        for row in result:
            if not isinstance(row, dict) or len(row) != 2 or group not in row:
                # Require a clear two-column result with the original dimension name.
                return error
            key = str(row[group])
            value = next(v for k, v in row.items() if k != group)
            if (
                key in seen
                or key not in expected
                or type(value) not in (int, float)
                or not math.isclose(value, expected[key], rel_tol=1e-9, abs_tol=1e-9)
            ):
                # Reject duplicate groups, unknown labels and inconsistent numerical results.
                return error
            seen.add(key)
    except (CalculationError, TypeError, ValueError, OverflowError):
        # Report unverifiable inputs without presenting an unchecked numerical answer.
        return error
    # Accept the complete matching table without asserting that its narrative is verified.
    return None


def validate_fallback_extended(df, question, result):
    # Independently check explicitly scoped filters, percentage contributions and ordered group totals without relying on generated analytical code or labels.
    import re

    filtered = re.fullmatch(
        r'(?:calculate|compute|show) (?:the )?(sum|mean|median|minimum|maximum) of column (.+?) where column (.+?) equals "([^"\n]+)"[?.!]?',
        question.strip(),
        re.I,
    )
    grouped = re.fullmatch(
        r"(?:calculate|compute|show) (?:the )?percentage contribution of column (.+?) by column (.+?)[?.!]?",
        question.strip(),
        re.I,
    )
    ranked = re.fullmatch(
        r"rank groups of column (.+?) by sum of column (.+?) (ascending|descending)[?.!]?",
        question.strip(),
        re.I,
    )
    # Leave questions outside the explicit grammar to the existing analysis pipeline.
    if not any((filtered, grouped, ranked)):
        return None
    error = "The generated result could not be independently verified against the requested scope or calculation. Please retry or clarify the analysis."
    try:
        # Apply an exact textual filter without guessing numeric or date coercions.
        if filtered:
            metric, measure, dimension, label = filtered.groups()
            measure = resolve_column(df, measure)
            dimension = resolve_column(df, dimension)
            selected = df.loc[
                df[dimension].map(
                    lambda value: isinstance(value, str) and value == label
                )
            ]
            expected = describe(selected, measure, metric.lower())
            # Require a finite scalar matching the aggregate of selected observations.
            return (
                None
                if type(result) in (int, float)
                and math.isfinite(expected)
                and math.isclose(result, expected, rel_tol=1e-9, abs_tol=1e-9)
                else error
            )
        # Resolve the grouping and measure independently of generated result labels.
        if grouped:
            measure, dimension = grouped.groups()
        else:
            dimension, measure, direction = ranked.groups()
        measure = resolve_column(df, measure)
        dimension = resolve_column(df, dimension)
        numeric(df, measure, nonnegative=bool(grouped))
        # Reject ambiguous dimensions rather than silently dropping missing observations.
        if dimension == measure or df[dimension].isna().any():
            return error
        totals = df.groupby(dimension, observed=True, sort=False)[measure].sum()
        expected = {str(key): float(value) for key, value in totals.items()}
        # Require unique textual group representations and finite totals.
        if len(expected) != len(totals) or not all(
            math.isfinite(v) for v in expected.values()
        ):
            return error
        # Calculate percentage contributions from the complete nonnegative total.
        if grouped:
            total = math.fsum(expected.values())
            expected = {
                key: divide(value, total) * 100 for key, value in expected.items()
            }
        # Require complete group coverage before checking values and ordering.
        if not isinstance(result, list) or len(result) != len(expected):
            return error
        seen = set()
        previous = None
        # Check each row independently and allow ties in either ranking order.
        for row in result:
            if not isinstance(row, dict) or len(row) != 2 or dimension not in row:
                return error
            key = str(row[dimension])
            value = next(v for k, v in row.items() if k != dimension)
            # Reject unknown groups, repeated groups and incorrect numeric values.
            if (
                key in seen
                or key not in expected
                or type(value) not in (int, float)
                or not math.isclose(value, expected[key], rel_tol=1e-9, abs_tol=1e-9)
            ):
                return error
            current = expected[key]
            # Check ranking order using independently computed values, not rounded output.
            if ranked and previous is not None:
                if (direction.lower() == "ascending" and current < previous) or (
                    direction.lower() == "descending" and current > previous
                ):
                    return error
            previous = current
            seen.add(key)
    except (CalculationError, TypeError, ValueError, OverflowError):
        # Reject recognized requests whose inputs cannot support reliable validation.
        return error
    # Accept matching results without claiming that accompanying narrative is verified.
    return None
