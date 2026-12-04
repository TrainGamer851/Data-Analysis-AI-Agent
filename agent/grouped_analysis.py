import re

import pandas as pd

from agent.debug_logger import debug_log
from agent.result_formatter import escape_text, format_named_value


def try_grouped_analysis(df, question):
    # to produce the result required by the calling code.
    # Only claim requests whose metric and grouping dimension can be resolved.
    match = re.fullmatch(
        r"(?:compare|calculate|show) (?:the )?(?:average|mean) (.+?) (?:across|by) (?:the )?(?:main|top[- ]level) (.+?)[?.!]?",
        question.strip(),
        re.I,
    )
    if not match:
        # Return None.
        return None
    metric, dimension = match.groups()

    def normalized(value):
        # produce the result required by the calling code.
        # Return re.sub('[^a-z0-9]+', ' ', value.lower()).strip().
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

    metric = normalized(metric).replace("percentages", "percentage")
    dimension = normalized(dimension)
    aliases = {dimension, dimension.rstrip("s")}
    if dimension.endswith("categories"):
        aliases.add(dimension[:-10] + "category")
        if dimension == "product categories":
            aliases.add("category")
    measures = [c for c in df if normalized(c) == metric]
    groups = [c for c in df if normalized(c) in aliases]
    if len(measures) != 1 or len(groups) != 1:
        # Return None.
        return None
    measure, group = measures[0], groups[0]
    raw = df[measure]
    if pd.api.types.is_bool_dtype(raw) or pd.api.types.is_complex_dtype(raw):
        # Return None.
        return None
    if pd.api.types.is_numeric_dtype(raw):
        values = raw
    elif (
        raw.dropna().astype(str).str.fullmatch(r"\s*[+-]?\d+(?:\.\d+)?%\s*").all()
        and raw.notna().any()
        and "percentage" in metric
    ):
        values = pd.to_numeric(
            raw.astype("string").str.strip().str.rstrip("%"), errors="coerce"
        )
    else:
        # Return None.
        return None
    values = values.replace([float("inf"), -float("inf")], float("nan"))
    labels = df[group].astype("string").str.strip()
    # Check whether not labels.str.contains('|', regex=False).any() before
    # applying this branch.
    if not labels.str.contains("|", regex=False).any():
        # Return None.
        return None
    labels = labels.str.split("|", regex=False).str[0].str.strip()
    valid = labels.notna() & labels.ne("") & values.notna()
    if not valid.any():
        # Return None.
        return None
    result = (
        pd.DataFrame({"group": labels[valid], "value": values[valid]})
        .groupby("group")
        .value.agg(["mean", "size"])
        .sort_values("mean", ascending=False)
    )
    if len(result) > 200:
        # Return None.
        return None
    metric_label = f"Average {measure}"
    table = [
        {
            str(group): str(label),
            metric_label: float(row["mean"]),
            "Valid record count": int(row["size"]),
        }
        for label, row in result.iterrows()
    ]
    first = table[0]
    answer = f"The comparison covers {len(table):,} main groups using {int(valid.sum()):,} valid records ({len(df)-int(valid.sum()):,} excluded). **{escape_text(first[str(group)])}** has the highest observed average, {format_named_value(metric_label, first[metric_label])}, based on {first['Valid record count']:,} records. Group averages are calculated directly from records; small groups may not be representative."
    debug_log("PLANNER", "Trusted top-level grouped mean completed")
    # Return {'answer': answer, 'table': table, 'error': None}.
    return {"answer": answer, "table": table, "error": None}
