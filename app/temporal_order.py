import calendar
import re

from agent.debug_logger import debug_log


def order_temporal_table(df, question=""):
    # Preserve explicit rankings and ambiguous or unrecognized labels using the
    # supplied inputs and returning the appropriate result for the calling code.
    if re.search(
        r"\b(?:rank\w*|top\s+\d+|bottom\s+\d+|\d+\s+(?:busiest|highest|lowest|best|worst)|sort\s+by\s+(?!date|time|year|month|weekday))\b",
        question,
        re.I,
    ):
        # Return df.
        return df
    for column in df.columns:
        name = re.sub(r"[_-]+", " ", str(column).lower()).strip()
        values = df[column].tolist()
        # Check whether not values or df[column].isna().any() before applying
        # this branch.
        if not values or df[column].isna().any():
            continue
        labels = [str(v).strip().lower() for v in values]
        mapping = None
        # Check whether name in {'weekday', 'week day', 'day of week', 'day
        # name'} before applying this branch.
        if name in {"weekday", "week day", "day of week", "day name"}:
            mapping = {
                s.lower(): i
                for i in range(7)
                for s in (calendar.day_name[i], calendar.day_abbr[i])
            }
        elif name in {"month", "month name"}:
            mapping = {
                s.lower(): i
                for i in range(1, 13)
                for s in (
                    calendar.month_name[i],
                    calendar.month_abbr[i],
                    str(i),
                    f"{i:02d}",
                )
            }
        elif name in {"time of day", "daypart", "day part", "time of day category"}:
            mapping = dict(zip(("morning", "afternoon", "evening", "night"), range(4)))
        # Check whether name in {'quarter', 'fiscal quarter'} before applying
        # this branch.
        elif name in {"quarter", "fiscal quarter"}:
            mapping = {s: i for i in range(1, 5) for s in (str(i), f"q{i}")}
        # Check whether mapping is not None and all((v in mapping for v in
        # labels)) before applying this branch.
        if mapping is not None and all(v in mapping for v in labels):
            keys = [mapping[v] for v in labels]
        elif name in {"hour", "hour of day"} and all(
            re.fullmatch(r"(?:[01]?\d|2[0-3])(?::[0-5]\d)?", v) for v in labels
        ):
            keys = [
                int(v.split(":")[0]) * 60 + (int(v.split(":")[1]) if ":" in v else 0)
                for v in labels
            ]
        elif name in {
            "date",
            "order date",
            "year month",
            "year month str",
            "month",
            "year",
            "order year",
            "fiscal year",
            "ship year",
            "week",
            "year week",
        } and all(
            re.fullmatch(r"\d{4}(?:-\d{2}(?:-\d{2})?|-w\d{2})?", v) for v in labels
        ):
            keys = labels
        else:
            continue
        debug_log("PRESENTATION", f"Calendar ordering applied: {column}")
        # Return df.iloc[sorted(range(len(keys)), key=keys.__getitem__)].
        return df.iloc[sorted(range(len(keys)), key=keys.__getitem__)]
    # Return df.
    return df
