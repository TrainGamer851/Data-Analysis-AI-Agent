import re
import html
import textwrap
from plotly.subplots import make_subplots
import pandas as pd
import plotly.graph_objects as go

from agent.currency_units import (
    CURRENCY_PREFIXES,
    format_currency,
)

from agent.debug_logger import (
    debug_log,
    DebugTimer,
)

from app.table_formatter import (
    normalize_column,
    get_column_type,
    clean_column_header,
)

from app.temporal_order import order_temporal_table

MAX_CHART_ROWS = 30

IGNORED_COLUMNS = {
    "index",
    "level 0",
    "level_0",
    "unnamed: 0",
    "row",
    "row number",
    "row id",
}

TIME_COLUMNS = {
    "year",
    "order year",
    "fiscal year",
    "ship year",
    "month",
    "date",
    "order date",
    "quarter",
    "year month",
    "year month str",
    "hour",
    "hour of day",
}

DIMENSION_COLUMNS = {
    "category",
    "sub category",
    "subcategory",
    "sub-category",
    "region",
    "segment",
    "customer segment",
    "product",
    "product name",
    "country",
    "state",
    "city",
    "ship mode",
}


# Resolve a supported currency from a chart metric type, including legacy USD columns.
def get_chart_currency(column_type):
    # Resolve a supported currency from a chart metric type, including legacy USD
    # columns using the supplied inputs and returning the appropriate result for
    # the calling.

    # Extract the currency code from the metric type before configuring chart labels.
    if column_type.startswith("money:"):
        currency = column_type.split(":", 1)[1]

        # Return only currencies supported by the shared chart and table formatters.
        if currency in CURRENCY_PREFIXES:
            return currency

    return None


# Determine whether a column is a supported categorical grouping dimension rather than an identifier or time field.
def is_chart_dimension(column, series):

    normalized = normalize_column(column)

    # Reject generated index fields because they are not meaningful business groupings.
    if normalized in IGNORED_COLUMNS:
        return False

    # Keep time fields on the time-series path instead of treating them as categories.
    if normalized in TIME_COLUMNS:
        return False

    column_type = get_column_type(column)

    # Exclude identifiers so charts do not group metrics by arbitrary record keys.
    if normalized in {"time of day", "daypart", "day part", "weekday", "day of week"}:
        return series.notna().all() and all(isinstance(v, str) for v in series)

    if column_type == "identifier":
        return False

    # Use only ordinary numeric columns as categorical dimensions; exclude money and other measures.
    if column_type != "number":
        return False

    # Accept known business categories even when their labels are unfamiliar to the heuristic.
    if normalized in DIMENSION_COLUMNS:
        return True

    # Reject identifier-like column names.
    tokens = normalized.replace("-", " ").split()

    # Reject identifier-like labels such as emails, SKUs, and addresses as chart dimensions.
    if any(
        token
        in {
            "id",
            "identifier",
            "uuid",
            "sku",
            "email",
            "phone",
            "address",
            "description",
            "notes",
            "comment",
            "comments",
        }
        for token in tokens
    ):
        return False

    # Require complete category labels so missing groups cannot disappear from the visualization.
    if series.isna().any():
        return False

    values = series.tolist()

    # Infer categories only from short, non-empty text values rather than free-form or mixed data.
    if not all(
        isinstance(value, str) and value.strip() and len(value.strip()) <= 80
        for value in values
    ):
        return False

    debug_log(
        "CHART DIMENSION",
        f"Inferred categorical dimension: {column}",
    )

    return True


def build_chart(table, question=""):
    # Validate the result table, select one grouping dimension and compatible
    # metrics, then build a Plotly chart.

    chart_timer = DebugTimer("CHART")

    debug_log(
        "CHART",
        "Starting chart generation",
    )

    # Skip visualization when analysis returned no supporting table to plot.
    if table is None:
        debug_log(
            "CHART",
            "Chart skipped: no supporting table",
        )

        return None

    df = order_temporal_table(pd.DataFrame(table).copy(), question)
    partial_periods = set()
    # before applying this branch.
    if "Partial Observed Coverage" in df and "Year Month" in df:
        partial_periods = set(
            df.loc[df["Partial Observed Coverage"].eq(True), "Year Month"].astype(str)
        )
        df = df.drop(columns=["Partial Observed Coverage"])

    debug_log(
        "CHART",
        f"Input rows: {len(df)} | " f"Columns: {df.shape[1]}",
    )

    # Skip charts with too few or too many rows to show a useful comparison.
    if len(df) < 2 or len(df) > MAX_CHART_ROWS:
        debug_log(
            "CHART",
            "Chart skipped: unsupported row count",
        )

        return None

    # Require a grouping field and at least one measure before creating a chart.
    if df.shape[1] < 2:
        debug_log(
            "CHART",
            "Chart skipped: insufficient columns",
        )

        return None

    debug_log(
        "CHART DIMENSION",
        "Inspecting table for chart dimensions",
    )

    # Combine an unambiguous year/month pair without aggregating any rows.
    fields = {normalize_column(c): c for c in df.columns}
    if "year" in fields and "month" in fields and "year month" not in fields:
        year, month = fields["year"], fields["month"]
        dates = pd.to_datetime(
            {
                "year": pd.to_numeric(df[year], errors="coerce"),
                "month": pd.to_numeric(df[month], errors="coerce"),
                "day": 1,
            },
            errors="coerce",
        )
        if dates.notna().all() and dates.is_unique:
            df = df.assign(**{"Year Month": dates.dt.strftime("%Y-%m")})
            df = df.drop(columns=[year, month])
            df = order_temporal_table(df, question)
            debug_log("CHART", "Combined year and month into chronological dimension")

    time_columns = [
        column for column in df.columns if normalize_column(column) in TIME_COLUMNS
    ]

    dimension_columns = [
        column
        for column in df.columns
        if is_chart_dimension(
            column,
            df[column],
        )
    ]

    debug_log(
        "CHART DIMENSION",
        f"Time dimensions: {time_columns}",
    )

    debug_log(
        "CHART DIMENSION",
        f"Categorical dimensions: {dimension_columns}",
    )

    # Skip the chart when no supported time or categorical grouping field is available.
    if not time_columns and not dimension_columns:
        debug_log(
            "CHART DIMENSION",
            "Chart skipped: no supported grouping dimension",
        )

        return None

    # Avoid ambiguous plots when the result contains multiple possible grouping dimensions.
    if len(time_columns) + len(dimension_columns) > 1:
        debug_log(
            "CHART DIMENSION",
            "Chart skipped: multiple grouping dimensions",
        )

        return None

    # Prefer a time field as the horizontal axis when the result supports a time series.
    if time_columns:
        x_column = time_columns[0]
        is_time_series = True

    # Use the categorical business dimension as the horizontal axis when no time field is present.
    else:
        x_column = dimension_columns[0]
        is_time_series = False

    # Skip the chart rather than silently dropping rows with missing group labels.
    if df[x_column].isna().any():
        debug_log(
            "CHART DIMENSION",
            "Chart skipped: missing dimension values",
        )

        return None

    # Require one row per plotted group so duplicate labels do not imply an unperformed aggregation.
    if df[x_column].duplicated().any():
        debug_log(
            "CHART DIMENSION",
            "Chart skipped: duplicate dimension values",
        )

        return None

    debug_log(
        "CHART DIMENSION",
        f"Validated chart dimension: {x_column}",
    )

    numeric_columns = []

    # Inspect each result column to identify the single grouping dimension and valid numeric measures.
    for column in df.columns:
        # Do not treat the selected grouping column as a numeric measure.
        if column == x_column:
            continue

        # Exclude index-like fields from the candidate measures shown in the chart.
        if normalize_column(column) in IGNORED_COLUMNS:
            continue

        # Exclude identifier fields because they are labels, not values to compare.
        if get_column_type(column) == "identifier":
            continue

        # Exclude boolean columns from numeric measures even though pandas may treat them as numeric.
        if pd.api.types.is_bool_dtype(df[column]):
            continue

        # Consider only numeric columns as possible chart measures.
        if pd.api.types.is_numeric_dtype(df[column]):
            # Keep a numeric measure only when it contains at least one plotted value.
            if df[column].notna().any():
                numeric_columns.append(column)

    # Skip chart creation when no valid numeric measure remains after filtering.
    if not numeric_columns:
        return None

    # Identify growth percentage columns so the chart can prioritize the requested trend.
    growth_columns = [
        column
        for column in numeric_columns
        if "growth" in normalize_column(column)
        and get_column_type(column) == "percentage"
    ]

    # Prioritize calculated growth percentages so the chart emphasizes the requested trend.
    if growth_columns:
        metrics = growth_columns[:3]
        first_type = "percentage"

    # When no growth metric is present, select measures that share the first metric's display type.
    else:
        first_type = get_column_type(numeric_columns[0])

        metrics = [
            column
            for column in numeric_columns
            if get_column_type(column) == first_type
        ][:3]

    chart_currency = get_chart_currency(first_type)

    debug_log(
        "CHART",
        f"Selected dimension: {x_column}",
    )

    debug_log(
        "CHART",
        f"Selected metrics: {metrics}",
    )

    debug_log(
        "CHART",
        f"Metric type: {first_type} | " f"Currency: {chart_currency}",
    )

    # Sort time-series rows chronologically before constructing the x-axis values.

    x_values = df[x_column].astype(str).tolist()

    numbered = not is_time_series and (
        any(len(value) > 32 for value in x_values)
        or sum(max(8, len(value)) for value in x_values) > 80
    )
    full_labels = [re.sub(r"\s*\|\s*", " | ", value) for value in x_values]
    horizontal = bool(question and not is_time_series and numbered)
    if horizontal:
        numbered = False
    if numbered:
        x_values = [str(i + 1) for i in range(len(df))]
    if not growth_columns:
        requested = normalize_column(question)
        requested = re.sub(r"\b(?:percentage|percent|pct)\b", "", requested)
        requested = re.sub(r"\s+", " ", requested)
        requested = re.sub(r"\bcounts\b", "count", requested)

        def explicitly_requested(column):
            # applicable rules to produce the result required by the
            # calling code.
            name = normalize_column(column)
            name = re.sub(r" (?:usd|eur|gbp|cad|aud|inr|jpy|cny|pct)$", "", name)
            name = re.sub(r"\bavg\b", "average", name)
            name = re.sub(r"\s*(?:%|pct)$", "", name).strip()
            name = re.sub(r"\s*\(currency unspecified\)", "", name).strip()
            name = re.sub(r"^(?:total|weighted) ", "", name)
            if name == "observed days":
                return bool(
                    re.search(
                        r"\b(?:number of |total )?observed days\b",
                        re.sub(r"records per observed day[s]?", "", requested),
                    )
                )
            # requested before applying this branch.
            if name.startswith("average ") and name[8:] in requested:
                return True
            # requested before applying this branch.
            if name == "record count" and "record count" in requested:
                return True
            # requested before applying this branch.
            if "profit margin" in name and "profit margin" in requested:
                return True
            # 'contribution' in requested before applying this branch.
            if "revenue contribution" in name and "contribution" in requested:
                return True
            return bool(re.search(r"\b" + re.escape(name) + r"\b", requested)) and not (
                name == "net profit"
                and "net profit margin" in requested
                and not re.search(r"\bnet profit\b(?! margin)", requested)
            )

        if "month-over-month" in requested:
            requested += " mom change"
        if "profitability" in requested:
            requested += " profit margin"
        selected = [c for c in numeric_columns if explicitly_requested(c)]
        metrics = sorted(numeric_columns, key=lambda c: not explicitly_requested(c))[
            : max(3, min(6, len(selected)))
        ]
    first_type = get_column_type(metrics[0])
    chart_currency = get_chart_currency(first_type)
    # Separate unlike units, including ordinary numeric measures with unknown units.
    kinds = [get_column_type(c) for c in metrics]
    panels = (
        horizontal
        or numbered
        or len(set(kinds)) > 1
        or (len(metrics) > 1 and "number" in kinds)
    )
    if panels:
        debug_log("CHART", "Using separate metric panels")
    figure = (
        make_subplots(
            rows=len(metrics),
            cols=1,
            shared_xaxes=not horizontal,
            subplot_titles=[
                re.sub(
                    r"\s*\(currency unspecified\)",
                    "",
                    clean_column_header(c),
                    flags=re.I,
                )
                for c in metrics
            ],
            vertical_spacing=min(0.10, 0.6 / max(1, len(metrics) - 1)),
        )
        if panels
        else go.Figure()
    )

    # Create one chart trace for each selected metric and apply its matching unit format.
    for panel, column in enumerate(metrics, 1):
        label = clean_column_header(column)
        column_type = get_column_type(column)

        currency = get_chart_currency(column_type)

        hover_options = {}

        # Format hover values with their explicit currency while leaving plotted numbers unchanged.
        if currency is not None:
            # Keep currency formatting in the hover text while preserving raw numeric values for plotting.
            hover_options["customdata"] = [
                format_currency(value, currency) if pd.notna(value) else "Unavailable"
                for value in df[column].tolist()
            ]

            hover_format = "%{customdata}"

            debug_log(
                "CHART",
                f"Currency hover formatting: " f"{column} | {currency}",
            )

        # Add percent signs to hover values for percentage metrics.
        elif column_type == "percentage":
            hover_format = "%{y:,.2f}%"

        # Use integer-style grouping in hover labels for count metrics.
        elif column_type == "count":
            hover_format = "%{y:,}"

        # Use two decimal places for ordinary numeric metrics in hover labels.
        else:
            hover_format = "%{y:,.2f}"

        hover_template = "%{x}<br>" + label + ": " + hover_format + "<extra></extra>"

        if numbered:
            hover_options["text"] = [html.escape(value) for value in full_labels]
            hover_options["textposition"] = "none"
            hover_template = hover_template.replace("%{x}", "%{x}: %{text}")

        if horizontal:
            hover_template = (
                hover_template.replace("%{x}", "%{label}")
                .replace("%{y", "%{x")
                .replace("%{label}", "%{y}")
            )

        use_line = (
            is_time_series
            and "year" in normalize_column(x_column)
            and column_type != "percentage"
        )

        # Use a connected line for annual time series; use bars for categorical or nonannual results.
        if use_line:
            figure.add_trace(
                go.Scatter(
                    x=x_values,
                    y=df[column].tolist(),
                    mode="lines+markers",
                    name=label,
                    connectgaps=False,
                    hovertemplate=hover_template,
                    **hover_options,
                ),
                **({"row": panel, "col": 1} if panels else {}),
            )

        # Use grouped bars when the result is not an annual time series.
        else:
            bar_options = {}

            # Color negative percentage bars red and nonnegative bars blue for quick comparison.
            if column_type == "percentage":
                bar_options["marker_color"] = [
                    "#EF4444" if pd.notna(value) and value < 0 else "#3B82F6"
                    for value in df[column]
                ]

            if question:
                metric_name = normalize_column(column)
                color = (
                    "#10B981"
                    if "profit" in metric_name
                    else (
                        "#06B6D4"
                        if "contribution" in metric_name
                        else (
                            "#A78BFA"
                            if "discount" in metric_name
                            else (
                                "#F59E0B"
                                if "count" in metric_name
                                else "#10B981" if "rating" in metric_name else "#3B82F6"
                            )
                        )
                    )
                )
                bar_options["marker_color"] = [
                    "#EF4444" if pd.notna(v) and v < 0 else color for v in df[column]
                ]
            figure.add_trace(
                go.Bar(
                    x=df[column].tolist() if horizontal else x_values,
                    y=x_values if horizontal else df[column].tolist(),
                    orientation="h" if horizontal else "v",
                    name=label,
                    hovertemplate=hover_template,
                    **hover_options,
                    **bar_options,
                ),
                **({"row": panel, "col": 1} if panels else {}),
            )

    metric_title = " and ".join(clean_column_header(column) for column in metrics)

    dimension_title = clean_column_header(x_column)

    figure.update_layout(
        title=f"{metric_title} by {dimension_title}",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(
            family="Inter, Segoe UI, Arial, sans-serif",
            color="#E2E8F0",
            size=13,
        ),
        colorway=[
            "#3B82F6",
            "#10B981",
            "#F59E0B",
            "#A78BFA",
            "#06B6D4",
        ],
        height=380,
        autosize=True,
        barmode="group",
        margin=dict(
            l=65,
            r=25,
            t=65,
            b=65,
        ),
        legend=dict(
            orientation="h",
            y=1.02,
            x=0,
        ),
        xaxis_title=dimension_title,
        yaxis_title=(
            f"Amount ({chart_currency})"
            if chart_currency is not None
            else (
                "Percentage"
                if first_type == "percentage"
                else clean_column_header(metrics[0]) if len(metrics) == 1 else "Value"
            )
        ),
        hovermode="closest",
    )

    figure.update_xaxes(
        type="category",
        showgrid=False,
        linecolor="#334155",
        tickfont=dict(color="#CBD5E1"),
        automargin=True,
    )

    figure.update_yaxes(
        gridcolor="#334155",
        zerolinecolor="#64748B",
        tickfont=dict(color="#CBD5E1"),
        automargin=True,
    )

    figure.update_traces(
        selector=dict(type="scatter"),
        line=dict(width=3),
        marker=dict(size=8),
    )

    # Format the vertical-axis ticks and unit label with the selected currency.
    if chart_currency is not None:
        figure.update_yaxes(
            tickprefix=CURRENCY_PREFIXES[chart_currency],
            tickformat=",.2f",
        )

        debug_log(
            "CHART",
            f"Currency axis configured: " f"{chart_currency}",
        )

    # Add percentage units to the vertical axis when the selected metrics are percentages.
    elif first_type == "percentage":
        figure.update_yaxes(
            ticksuffix="%",
            tickformat=".2f",
        )

    # Use integer tick labels when the selected metrics represent counts.
    elif first_type == "count":
        figure.update_yaxes(
            tickformat=",d",
        )

    # Keep every data point; thin only the displayed tick labels.
    step = max(1, (len(x_values) + 7) // 8)
    if step > 1 and is_time_series:
        figure.update_xaxes(tickmode="array", tickvals=x_values[::step])

    if panels:
        figure.update_layout(
            title=dict(text=f"Business metrics by {dimension_title}", y=0.98),
            height=(210 if question and len(df) <= 4 else 260) * len(metrics) + 90,
            showlegend=False,
            margin=dict(l=65, r=25, t=100, b=65),
            meta={"category_index": full_labels} if numbered else {},
        )
        for panel, column in enumerate(metrics, 1):
            kind = get_column_type(column)
            currency = get_chart_currency(kind)
            figure.update_xaxes(
                row=panel,
                col=1,
                tickangle=0,
                showticklabels=panel == len(metrics),
                title_text=(
                    ("Category ID" if numbered else dimension_title)
                    if panel == len(metrics)
                    else ""
                ),
            )
            figure.update_yaxes(
                row=panel,
                col=1,
                title_text=re.sub(
                    r"\s*\(currency unspecified\)",
                    "",
                    clean_column_header(column),
                    flags=re.I,
                ),
                tickprefix=CURRENCY_PREFIXES[currency] if currency else "",
                ticksuffix="%" if kind == "percentage" else "",
                tickformat=",.2f" if currency or kind == "percentage" else ",.2~f",
                rangemode="tozero",
            )

    if horizontal:
        figure.update_layout(
            height=max(380, len(metrics) * (100 + 30 * len(df))),
            margin=dict(l=180, r=25, t=100, b=65),
        )
        for panel, column in enumerate(metrics, 1):
            kind = get_column_type(column)
            currency = get_chart_currency(kind)
            figure.update_xaxes(
                row=panel,
                col=1,
                type="linear",
                showticklabels=True,
                tickmode="auto",
                title_text="",
                tickprefix=CURRENCY_PREFIXES[currency] if currency else "",
                ticksuffix="%" if kind == "percentage" else "",
                tickformat=",.2f" if currency or kind == "percentage" else ",.2~f",
                rangemode="tozero",
            )
            figure.update_yaxes(
                row=panel,
                col=1,
                type="category",
                autorange="reversed",
                title_text="",
                tickprefix="",
                ticksuffix="",
                tickformat="",
                rangemode="normal",
                tickmode="array",
                tickvals=x_values,
                ticktext=[
                    "<br>".join(html.escape(part) for part in textwrap.wrap(v, 24))
                    for v in x_values
                ],
            )
        debug_log("CHART", "Horizontal layout selected for crowded category labels")
    for period in partial_periods:
        if period in x_values:
            figure.add_vline(x=period, line_color="#F59E0B", line_dash="dot")
    if partial_periods:
        figure.add_annotation(
            text="Partial observed coverage: " + ", ".join(sorted(partial_periods)),
            xref="paper",
            yref="paper",
            x=0,
            y=1,
            yshift=38,
            xanchor="left",
            showarrow=False,
            font=dict(color="#F59E0B"),
        )

    # Moderate labels remain readable in static exports, not only hover text.
    if numbered and len(full_labels) <= 8 and max(map(len, full_labels)) <= 32:
        figure.update_xaxes(
            row=len(metrics),
            col=1,
            tickmode="array",
            tickvals=x_values,
            ticktext=[
                f"{i+1}<br>"
                + "<br>".join(html.escape(part) for part in textwrap.wrap(label, 12))
                for i, label in enumerate(full_labels)
            ],
        )
        figure.update_layout(margin=dict(b=105))

    # Include the mapping in the exported figure, not only in application metadata.
    if numbered and (len(full_labels) > 8 or max(map(len, full_labels)) > 32):
        index_lines = []
        for i, label in enumerate(full_labels, 1):
            index_lines.extend(
                html.escape(line) for line in textwrap.wrap(f"{i}: {label}", 65)
            )
        index_height = 18 * len(index_lines) + 40
        figure.add_annotation(
            text="<b>Category index</b><br>" + "<br>".join(index_lines),
            xref="paper",
            yref="paper",
            x=0,
            y=0,
            xanchor="left",
            yanchor="top",
            yshift=-65,
            align="left",
            showarrow=False,
            font=dict(size=11),
        )
        figure.update_layout(
            height=figure.layout.height + index_height,
            margin=dict(b=65 + index_height),
        )

    # metrics)) before applying this branch.
    if any("currency unspecified" in str(c).lower() for c in metrics):
        figure.add_annotation(
            text="Currency: unspecified",
            xref="paper",
            yref="paper",
            x=0,
            y=1,
            yshift=58 if partial_periods else 38,
            xanchor="left",
            showarrow=False,
        )

    if partial_periods or any(
        "currency unspecified" in str(c).lower() for c in metrics
    ):
        figure.update_layout(margin=dict(t=150 if partial_periods else 120))
    if question:
        for i, column in enumerate(metrics, 1):
            if (
                get_column_type(column) == "money"
                or get_chart_currency(get_column_type(column))
            ) and df[column].abs().max() >= 100000:
                axis = ("xaxis" if horizontal else "yaxis") + (
                    str(i) if panels and i > 1 else ""
                )
                figure.layout[axis].update(tickformat="~s")

    debug_log(
        "CHART",
        f"Chart traces generated: " f"{len(figure.data)}",
    )

    chart_timer.finish("Chart generation completed")

    return figure
