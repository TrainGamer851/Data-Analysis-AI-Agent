import re

from agent.debug_logger import debug_log


def catalog_guard(df, question):
    # produce the result required by the calling code.
    columns = {
        re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_") for c in df.columns
    }
    if not {"product_id", "actual_price", "discounted_price"}.issubset(columns):
        # Return None.
        return None
    q = question.lower()
    if not re.search(r"\b(?:sales revenue|total revenue|sales turnover)\b", q):
        # Return None.
        return None
    if columns - {
        "product_id",
        "product_name",
        "category",
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "rating_count",
        "about_product",
        "user_id",
        "user_name",
        "review_id",
        "review_title",
        "review_content",
        "img_link",
        "product_link",
    }:
        # Return None.
        return None
    debug_log("VALIDATION", "Catalog prices cannot establish realized revenue")
    return {
        "answer": "**Sales revenue cannot be calculated from this catalog.**\n\n"
        "Listed prices are not transaction revenue. Sales quantities or actual "
        "transaction revenue are required. Rating counts are not quantities sold."
        + (
            "\n\n**Net profit margin cannot be calculated either.** Actual revenue and net profit or complete expense data are required."
            if re.search(r"\b(?:net )?profit margin\b", q)
            else ""
        ),
        "table": None,
        "error": None,
    }
