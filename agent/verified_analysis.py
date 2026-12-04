import re
import pandas as pd
from agent.debug_logger import debug_log
from agent.calculation_library import numeric, CalculationError, compatible_currency
from agent.currency_units import format_currency


def normalized_numeric(series):
    # Accept plain decimal numbers or correctly grouped thousands, not mixed units
    # using the supplied inputs and returning the appropriate result for the
    # calling code.
    from agent.compound_analysis import parse_numbers

    # Return parse_numbers(series).
    return parse_numbers(series)


def try_verified_analysis(df, question):
    # to produce the result required by the calling code.
    q = question.lower()

    def result(answer):
        # produce the result required by the calling code.
        debug_log("TASKS", "Completed verified evidence operation")
        # Return {'answer': answer, 'table': None, 'error': None}.
        return {"answer": answer, "table": None, "error": None}

    # Explicit exclusion reporting authorizes a valid-only sum, not imputation.
    if re.fullmatch(
        r"(?:calculate|compute|report) (?:the )?total (?:sales )?revenue and (?:report|count) valid, missing,? and invalid (?:observations|values|records)[.!?]?",
        q.strip(),
    ):
        import math
        from agent.dataset_schema import identify_business_concepts
        from agent.currency_units import get_explicit_currency
        from agent.result_formatter import format_formula

        columns = [c for c in df if "revenue" in identify_business_concepts(c)]
        if len(columns) != 1:
            return result(
                "Please identify a unique revenue column before calculating a total."
            )
        column = columns[0]
        raw = df[column]
        if pd.api.types.is_bool_dtype(raw) or pd.api.types.is_complex_dtype(raw):
            return result(
                "Revenue must contain real monetary values, not boolean or complex values."
            )
        # Currency-tagged strings need a separate unit-aware calculation.
        text = raw.astype("string").str.strip()
        if text.str.contains(
            r"[$€£₹¥]|\b(?:USD|EUR|GBP|CAD|AUD|JPY|INR|CNY)\b|%",
            case=False,
            regex=True,
            na=False,
        ).any():
            return result(
                "Revenue contains explicit unit markers. Confirm consistent monetary units before calculating a total."
            )
        missing = raw.isna() | text.eq("").fillna(False)
        values = normalized_numeric(raw).dropna()
        valid = len(values)
        absent = int(missing.sum())
        invalid = len(raw) - absent - valid
        total = float(values.sum()) if valid else float("nan")
        currency = get_explicit_currency(column)
        amount = (
            (
                format_currency(total, currency)
                if currency
                else f"{total:,.2f} (currency unspecified)"
            )
            if math.isfinite(total)
            else "Unavailable (no valid observations or nonfinite total)"
        )
        debug_log(
            "TASKS",
            f"Revenue quality: valid={valid}, missing={absent}, invalid={invalid}",
        )
        return result(
            f"**Total revenue:** {amount}\n\n"
            f"**Valid observations:** {valid:,}\n\n"
            f"**Missing observations:** {absent:,}\n\n"
            f"**Invalid observations:** {invalid:,}\n\n"
            f"Column: {format_formula(str(column))}. Total uses finite numeric values only. Missing values are null or blank; invalid values include nonnumeric text and infinity. Excluded values are not treated as zero."
        )

    # Explicit scope contract: no filters or additional analytical requests.
    if re.fullmatch(
        r"(?:evaluate|assess|analyze) customer satisfaction using (?:ratings and rating counts|average ratings, rating counts, and rating-count-weighted average ratings)[.!]?\s*(?:identify|explain|describe) (?:(?:important |key )?findings and limitations|the limitations)[.!]?",
        q.strip(),
    ) and {"rating", "rating_count"} <= set(df.columns):
        ratings = normalized_numeric(df["rating"])
        counts = normalized_numeric(df["rating_count"])
        ratings = ratings.where(ratings.between(0, 5))
        counts = counts.where((counts >= 0) & (counts % 1 == 0))
        paired = ratings.notna() & counts.notna()
        weight = counts[paired].sum()
        # Check whether not ratings.notna().any() or not counts.notna().any()
        # before applying this branch.
        if not ratings.notna().any() or not counts.notna().any():
            return result(
                "Insufficient valid ratings or rating counts for this evaluation."
            )
        weighted = (
            f"{(ratings[paired]*counts[paired]).sum()/weight:.2f}"
            if weight > 0
            else "unavailable"
        )
        return result(
            f"**Customer satisfaction evidence**\n\nAverage rating: {ratings.mean():.2f} across {ratings.count():,} valid records. Rating-count sum: {counts.sum():,.0f}; mean per valid record: {counts.mean():,.2f}. Rating-count-weighted average: {weighted} across {paired.sum():,} paired records.\n\n**Data quality:** {ratings.isna().sum():,} missing or invalid ratings and {counts.isna().sum():,} missing or invalid rating counts.\n\n**Interpretation:** Compare low-rated listings with substantial rating counts first; the weighted mean emphasizes heavily rated listings.\n\n**Limitations:** Rating counts are not sales or unique customers. Repeated listings may duplicate rating counts, and ratings need not represent all customers."
        )
    if re.fullmatch(
        r"(?:calculate|compute) pearson and spearman correlations between ([\w ]+) and ([\w ]+)\. explain what the results mean for discount strategy[.!]?",
        q.strip(),
    ):
        match = re.fullmatch(
            r"(?:calculate|compute) pearson and spearman correlations between ([\w ]+) and ([\w ]+)\. explain what the results mean for discount strategy[.!]?",
            q.strip(),
        )
        cols = [
            [c for c in df if str(c).lower() == name.strip()] for name in match.groups()
        ]
        if any(len(c) != 1 for c in cols):
            # Return None.
            return None
        try:
            a, b = [pd.Series(numeric(df, c[0])) for c in cols]
        except CalculationError:
            # Return None.
            return None
        # Check whether len(a) < 2 or a.nunique() < 2 or b.nunique() < 2
        # before applying this branch.
        if len(a) < 2 or a.nunique() < 2 or b.nunique() < 2:
            return result(
                "Correlation is undefined for constant columns or fewer than two observations."
            )
        p = a.corr(b)
        s = a.rank().corr(b.rank())

        def meaning(v):
            # rules to produce the result required by the calling code.
            return (
                "very weak"
                if abs(v) < 0.1
                else (
                    "weak"
                    if abs(v) < 0.3
                    else (
                        "moderate"
                        if abs(v) < 0.5
                        else "strong" if abs(v) < 0.7 else "very strong"
                    )
                )
            ) + (" positive" if v > 0 else " negative" if v < 0 else " zero")

        return result(
            f"Pearson: **{p:.4f}** ({meaning(p)} linear association).\n\nSpearman: **{s:.4f}** ({meaning(s)} monotonic association).\n\nValid paired records: {len(a):,}; excluded: 0.\n\n**Discount strategy:** Do not change discounts solely on these correlations. Compare contribution margins within comparable product groups and test promotions under controlled conditions. Correlation does not establish causation or an optimal discount."
        )
    # Return None.
    return None
