import re

import pandas as pd

from agent.debug_logger import debug_log
from agent.result_formatter import escape_text


def catalog_report(df, question):
    required = {
        "product_id",
        "category",
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "rating_count",
    }
    if not required.issubset(df.columns):
        return None
    q = question.lower()
    quality = "data quality" in q
    executive = "executive summary" in q
    pricing = bool(re.search(r"\brecommend\w*\b", q)) and bool(
        re.search(r"\b(pricing|product.management|discount)\b", q)
    )
    difference = (
        "average difference" in q and "actual price" in q and "discounted price" in q
    )
    satisfaction = "customer satisfaction" in q and "review" in q
    if not (quality or executive or pricing or difference or satisfaction):
        return None
    numeric = {}
    invalid = {}
    for name in (
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "rating_count",
    ):
        raw = df[name]
        text = raw.astype("string").str.strip()
        if name in ("actual_price", "discounted_price"):
            text = text.str.replace(r"^₹\s*", "", regex=True).str.replace(
                ",", "", regex=False
            )
        elif name == "discount_percentage":
            text = text.str.replace(r"%$", "", regex=True)
        elif name == "rating_count":
            text = text.str.replace(",", "", regex=False)
        values = pd.to_numeric(text, errors="coerce").replace(
            [float("inf"), -float("inf")], float("nan")
        )
        invalid[name] = int((raw.notna() & values.isna()).sum())
        numeric[name] = values
    n = len(df)
    unique = df.product_id.nunique()
    debug_log("CATALOG", "Preparing deterministic catalog report")
    if quality:
        missing = df.isna().sum()
        missing_text = (
            ", ".join(f"{escape_text(k)}: {v:,}" for k, v in missing.items() if v)
            or "None"
        )
        invalid_text = "\n".join(
            f"| {escape_text(k)} | {v:,} |" for k, v in invalid.items()
        )
        answer = f"**Data quality assessment**\n\nThe dataset contains {n:,} records and {unique:,} distinct product IDs. There are {int(df.product_id.dropna().duplicated().sum()):,} repeated nonmissing product-ID occurrences beyond the first. These are not necessarily duplicate rows.\n\nMissing values: {missing_text}. Invalid nonmissing numeric values after conversion are shown below.\n\n| Column | Invalid count |\n|---|---:|\n{invalid_text}\n\nPrices, discounts, ratings and rating counts require numeric conversion. Missing values are counted separately from invalid values."
    elif satisfaction:
        ratings = numeric["rating"].dropna()
        if ratings.empty or "review_content" not in df:
            return None
        low = int((ratings < 3).sum())
        text = df["review_content"].fillna("").astype(str)
        if "review_title" in df:
            text = text + " " + df["review_title"].fillna("").astype(str)
        themes = {
            "battery or charging": r"battery|charg(?:e|ing)",
            "defects or reliability": r"defective|broken|not working|stopped working",
            "quality concerns": r"poor quality|bad quality|low quality",
        }
        matches = [
            (name, int(text.str.contains(pattern, case=False, regex=True).sum()))
            for name, pattern in themes.items()
        ]
        observations = "; ".join(
            f"{name} ({count:,} records)" for name, count in matches
        )
        answer = (
            f"**Quantitative findings**\n\nThe average rating is {ratings.mean():.2f} across {len(ratings):,} valid records. "
            f"{low:,} records ({100*low/len(ratings):.2f}% of valid ratings) have ratings below 3.0. "
            f"{n-len(ratings):,} records were excluded from rating calculations.\n\n"
            f"**Qualitative observations**\n\nReview text contains terms related to {observations}. "
            "Investigate these themes in the original reviews, prioritizing low-rated listings. "
            "Keyword matches may overlap and can occur in positive reviews; they are not counts of individual complaints or dissatisfied customers."
        )
    else:
        # Only interpret the known INR catalog when both price columns explicitly use INR.
        if not all(
            df[k].dropna().astype(str).str.strip().str.startswith("₹").all()
            and df[k].notna().any()
            for k in ("actual_price", "discounted_price")
        ):
            return None
        delta = (numeric["actual_price"] - numeric["discounted_price"]).dropna()
        if delta.empty:
            return None
        if difference:
            answer = f"The average advertised price reduction is **INR {delta.mean():,.2f}**, based on {len(delta):,} valid price pairs ({n-len(delta):,} excluded).\n\nThis is the average difference between original and discounted listing prices, not realized customer savings, sales revenue or profit."
        else:
            discounts = numeric["discount_percentage"].dropna()
            ratings = numeric["rating"].dropna()
            if discounts.empty or ratings.empty:
                return None
            groups = (
                pd.DataFrame(
                    {
                        "category": df.category,
                        "discount": numeric["discount_percentage"],
                        "rating": numeric["rating"],
                    }
                )
                .groupby("category")
                .agg(
                    records=("category", "size"),
                    discount=("discount", "mean"),
                    rating=("rating", "mean"),
                )
                .dropna()
            )
            groups = groups[groups.records >= 5]
            if groups.empty:
                return None
            largest = groups.sort_values("records", ascending=False).iloc[0]
            high = groups.sort_values("discount", ascending=False).iloc[0]
            low = groups.sort_values("rating").iloc[0]

            def label(row):
                name = str(row.name).split("|")[-1]
                name = re.sub(
                    r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name
                )
                return escape_text(name)

            findings = f"**Key findings**\n\nThe catalog contains {n:,} records representing {unique:,} distinct product IDs. The average listed discount is {discounts.mean():.2f}% across {len(discounts):,} valid records, and the average rating is {ratings.mean():.2f} across {len(ratings):,} valid records. The average listed price reduction is INR {delta.mean():,.2f} across {len(delta):,} valid pairs. {label(largest)} is the most represented category among categories with at least five records and valid averages ({int(largest.records):,} records).\n\n"
            answer = (
                (findings if executive else "")
                + f"**1. Test promotional pricing.** {label(high)} averages a {high.discount:.2f}% discount across {int(high.records):,} records. Test alternative discounts and measure conversion and contribution margin before adopting changes.\n\n**2. Investigate customer satisfaction.** {label(low)} averages {low.rating:.2f} in customer ratings across {int(low.records):,} records. Review complaint themes and product reliability before expanding promotions.\n\n**3. Review assortment consistency.** {label(largest)} accounts for {int(largest.records):,} catalog records. Audit duplicate listings and pricing consistency, and obtain actual sales and stock data before changing inventory.\n\n**Limitations:** Listing counts are not sales volumes. Costs, transactions and conversion rates are unavailable; these actions are hypotheses to test, not proven profit improvements."
            )
            from agent.research import economic_context

            external = economic_context(question)
            if external:
                # Use the validated source text without inventing a product-level effect.
                observations = re.findall(
                    r"([^\n]+?\(\d{4}\): \*\*[^*]+\*\*)", external
                )
                if observations:
                    answer = answer.replace(
                        "Test alternative discounts and measure conversion and contribution margin before adopting changes.",
                        "Test alternative discounts and measure conversion and contribution margin before adopting changes. "
                        + "National context: "
                        + "; ".join(observations)
                        + ". Use these observations to frame pricing experiments, not as evidence of product demand.",
                    )
                answer += (
                    "\n\n"
                    + external
                    + "\n\nUse these national indicators as background when designing pricing tests; they do not establish demand or optimal discounts for these products."
                )
    return {"answer": answer, "table": None, "error": None}
