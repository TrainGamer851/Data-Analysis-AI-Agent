import re
from decimal import Decimal

import pandas as pd

from benchmarks.retail_acceptance import retail_expected


def matches_exact_number(text, expected):
    target = Decimal(expected.replace(",", ""))
    tokens = re.findall(
        r"(?<![\w.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.]|,\d)",
        text,
    )
    return any(Decimal(token.replace(",", "")) == target for token in tokens)


def validate_answer(dataset, question, path, answer):
    # Check independently calculated fixture values against the returned answer.
    # These are content checks, not a proof of every claim in a response.
    if dataset not in {
        "coffee",
        "amazon",
        "online_retail",
        "conversation_unfamiliar",
        "marketing",
        "marketing_fallback",
        "inventory",
        "hr",
        "large_business_dataset",
        "formatted_financials",
        "mixed_currencies",
        "unfamiliar_schema",
        "mixed_discount_scales",
        "ambiguous_revenue",
        "invalid_numeric_values",
        "ambiguous_dates",
        "conflicting_dates",
        "inventory_duplicates",
    }:
        return None
    df = pd.read_csv(path) if dataset != "online_retail" else None
    expected = []
    if dataset == "online_retail":
        expected = retail_expected(path, question)
    elif dataset == "coffee":
        dates = pd.to_datetime(df.Date, format="%Y-%m-%d")
        if question.startswith("How has monthly"):
            totals = df.money.groupby(dates.dt.to_period("M")).sum().sort_index()
            changes = totals.diff()
            percentages = totals.pct_change() * 100
            for month, total in totals.items():
                expected.append((str(month), f"{total:,.2f}"))
                if pd.notna(changes[month]):
                    expected.extend(
                        [
                            (str(month), f"{changes[month]:,.2f}"),
                            (str(month), f"{percentages[month]:.2f}%"),
                        ]
                    )
            if dates.max().day != dates.max().days_in_month:
                expected.append((str(dates.max().to_period("M")), "Partial"))
            if dates.min().day != 1:
                expected.append((str(dates.min().to_period("M")), "Partial"))
        else:
            for label, mask in [
                ("Weekday", dates.dt.day_of_week < 5),
                ("Weekend", dates.dt.day_of_week >= 5),
            ]:
                total = df.loc[mask, "money"].sum()
                count = int(mask.sum())
                days = dates[mask].nunique()
                expected.extend(
                    (label, value)
                    for value in [
                        f"{total:,.2f}",
                        f"{count:,}",
                        str(days),
                        f"{total/count:.2f}",
                        f"{total/days:.2f}",
                        f"{count/days:.2f}",
                    ]
                )
    elif dataset == "amazon":
        discount = pd.to_numeric(
            df.discount_percentage.str.rstrip("%"), errors="coerce"
        )
        rating = pd.to_numeric(df.rating, errors="coerce")
        if question.startswith("Which major"):
            groups = pd.DataFrame(
                {
                    "category": df.category.str.split("|", regex=False).str[0],
                    "discount": discount,
                    "rating": rating,
                }
            )
            for label, group in groups.groupby("category"):
                expected.extend(
                    (label, value)
                    for value in [
                        f"{group.discount.mean():.2f}%",
                        f"{group.rating.mean():.2f}",
                        f"{len(group):,}",
                    ]
                )
        else:
            paired = pd.DataFrame({"discount": discount, "rating": rating}).dropna()
            expected = [
                ("Pearson", f"{paired.discount.corr(paired.rating):.4f}"),
                (
                    "Spearman",
                    f"{paired.discount.corr(paired.rating, method='spearman'):.4f}",
                ),
                ("Valid paired records", f"{len(paired):,}"),
                ("excluded", str(len(df) - len(paired))),
            ]
    elif dataset == "conversation_unfamiliar":
        metric = (
            "Direct_Expenditure_USD"
            if "Direct_Expenditure" in question
            else "Billed_Value_USD"
        )
        totals = df.groupby("Merchandise_Family")[metric].sum()
        if "highest" in question:
            expected = [str(totals.idxmax()), f"${totals.max():,.2f}"]
        elif "percentage" in question:
            expected = [
                str(totals.idxmax()),
                f"{100 * totals.max() / totals.sum():.2f}%",
            ]
        else:
            expected = [
                (str(label), f"${value:,.2f}") for label, value in totals.items()
            ]
    elif dataset == "marketing":
        ratio = df.Generated_Revenue.sum() / df.Advertising_Spend.sum()
        expected = [
            f"{(ratio - 1) * 100:.2f}%" if "ROI" in question else f"{ratio:.2f}×"
        ]
    elif dataset == "inventory":
        expected = [f"{(df.Stock_On_Hand * df.Unit_Cost).sum():.2f}"]
    elif dataset == "hr":
        expected = [str(df.Employee_ID.nunique())]
    elif dataset == "large_business_dataset":
        revenue = df.Revenue_USD.sum()
        profit = df.Net_Profit_USD.sum()
        if question.startswith("Compare product"):
            for label, group in df.groupby("Product_Type"):
                r, p = group.Revenue_USD.sum(), group.Net_Profit_USD.sum()
                expected.extend(
                    (str(label), value)
                    for value in [
                        f"${r:,.2f}",
                        f"${p:,.2f}",
                        f"{100*r/revenue:.2f}%",
                        f"{100*p/r:.2f}%",
                        f"{group.Discount_Pct.mean():.2f}%",
                    ]
                )
        else:
            expected = [
                f"${revenue:,.2f}",
                f"${profit:,.2f}",
                f"{100*profit/revenue:.2f}%",
            ]
            if question.startswith("Prepare"):
                expected.extend(
                    [f"${df.Revenue_USD.mean():,.2f}", f"{df.Discount_Pct.mean():.2f}%"]
                )
    elif dataset == "formatted_financials":

        def parse_money(column):
            return pd.to_numeric(
                column.str.replace(r"[,$]", "", regex=True).str.replace(
                    r"^\((.*)\)$", r"-\1", regex=True
                )
            )

        r, p = parse_money(df.Revenue_USD).sum(), parse_money(df.Net_Profit_USD).sum()
        expected = [f"${r:,.2f}", f"${p:,.2f}", f"{100*p/r:.2f}%"]
    elif dataset == "mixed_currencies":
        parts = df.Revenue.str.split(expand=True)
        totals = parts[1].astype(float).groupby(parts[0]).sum()
        expected = [
            f"{symbol}{totals[code]:,.2f}"
            for code, symbol in [("USD", "$"), ("EUR", "€"), ("GBP", "£")]
        ]
        expected.append("cannot be combined")
    elif dataset == "unfamiliar_schema":
        totals = df.groupby("Merchandise_Family")[
            ["Billed_Value_USD", "Direct_Expenditure_USD"]
        ].sum()
        for label, row in totals.iterrows():
            r, c = row.Billed_Value_USD, row.Direct_Expenditure_USD
            expected.extend(
                (str(label), value)
                for value in [f"${r:,.2f}", f"${r-c:,.2f}", f"{100*(r-c)/r:.2f}%"]
            )
    elif dataset == "invalid_numeric_values":
        import numpy as np

        values = pd.to_numeric(df.Revenue_USD, errors="coerce")
        valid = np.isfinite(values)
        expected = [
            f"${values[valid].sum():,.2f}",
            ("Valid observations", str(valid.sum())),
            ("Missing observations", str(df.Revenue_USD.isna().sum())),
            ("Invalid observations", str((~valid & df.Revenue_USD.notna()).sum())),
        ]
    elif dataset in {
        "mixed_discount_scales",
        "ambiguous_revenue",
        "ambiguous_dates",
        "conflicting_dates",
        "inventory_duplicates",
    }:
        expected = {
            "mixed_discount_scales": ["fractional", "confirm", "ambiguous"],
            "ambiguous_revenue": ["Sales", "Revenue", "confirm"],
            "ambiguous_dates": ["MM/DD/YYYY", "DD/MM/YYYY"],
            "conflicting_dates": ["conflicting", "correct"],
            "inventory_duplicates": ["SKU", "repeated", "Confirm"],
        }[dataset]
    else:
        ratios = df.groupby("Campaign")[["Generated_Revenue", "Impressions"]].sum()
        ratios = ratios.Generated_Revenue / ratios.Impressions
        expected = [(str(label), f"{value:.2f}") for label, value in ratios.items()]
        expected.append(str(ratios.idxmax()))
    if dataset == "online_retail":
        from decimal import Decimal, InvalidOperation

        def matches_number(text, expected_value):
            target = Decimal(expected_value.replace(",", ""))
            tolerance = Decimal("0.005") if "." in expected_value else Decimal("0")
            for token in re.findall(
                r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.]|,\d)", text
            ):
                try:
                    if abs(Decimal(token.replace(",", "")) - target) <= tolerance:
                        return True
                except InvalidOperation:
                    continue
            return False

        missing = []
        for item in expected:
            if isinstance(item, tuple):
                label, value = item
                found = any(
                    re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", line, re.I)
                    and matches_number(line, value)
                    for line in answer.splitlines()
                )
            else:
                found = matches_number(answer, item)
            if not found:
                missing.append(item)
        if re.search(r"[$£€]|\b(?:USD|GBP|EUR)\b", answer):
            missing.append("No unsupported currency labels")
        return {
            "status": "failed" if missing else "passed",
            "expected": expected,
            "missing": missing,
        }
    missing = []
    for item in expected:
        if isinstance(item, tuple):
            label, value = item
            found = any(
                label.casefold() in line.casefold()
                and re.search(r"(?<![\w.])" + re.escape(value) + r"(?![\w]|\.\d)", line)
                for line in answer.splitlines()
            )
        elif re.fullmatch(r"-?\d+(?:,\d{3})*(?:\.\d+)?", item):
            found = matches_exact_number(answer, item)
        else:
            found = bool(
                re.search(
                    r"(?<![\w.])" + re.escape(item) + r"(?![\w]|\.\d)", answer, re.I
                )
            )
        if not found:
            missing.append(item)
    return {
        "status": "failed" if missing else "passed",
        "expected": expected,
        "missing": missing,
    }
