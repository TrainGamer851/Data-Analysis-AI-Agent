import pytest

from app.chart_builder import (
    build_chart,
    get_chart_currency,
)


# Verify that category profit bar chart.
def test_category_profit_bar_chart():
    table = [
        {"Category": "Technology", "Profit": 1000},
        {"Category": "Furniture", "Profit": 200},
    ]

    figure = build_chart(table)

    assert figure is not None
    assert figure.data[0].type == "bar"


# Verify that annual sales line chart.
def test_annual_sales_line_chart():
    table = [
        {"Year": 2023, "Sales": 1000},
        {"Year": 2024, "Sales": 1500},
    ]

    figure = build_chart(table)

    assert figure is not None
    assert figure.data[0].type == "scatter"


# Verify that growth bar chart.
def test_growth_bar_chart():
    table = [
        {"Year": 2023, "Sales Growth %": None},
        {"Year": 2024, "Sales Growth %": 25.0},
        {"Year": 2025, "Sales Growth %": -10.0},
    ]

    figure = build_chart(table)

    assert figure is not None
    assert figure.data[0].type == "bar"


# Verify that empty table.
def test_empty_table():
    assert build_chart([]) is None


# Verify that missing table.
def test_missing_table():
    assert build_chart(None) is None


# Verify that single row table.
def test_single_row_table():
    table = [
        {"Category": "Technology", "Profit": 1000},
    ]

    assert build_chart(table) is None


# Verify that text only table.
def test_text_only_table():
    table = [
        {"Category": "Technology", "Status": "Good"},
        {"Category": "Furniture", "Status": "Poor"},
    ]

    assert build_chart(table) is None


# Verify that multiple financial metrics.
def test_multiple_financial_metrics():
    table = [
        {
            "Category": "Technology",
            "Sales": 1000,
            "Profit": 200,
        },
        {
            "Category": "Furniture",
            "Sales": 800,
            "Profit": 50,
        },
    ]

    figure = build_chart(table)

    assert len(figure.data) == 2


# Verify that incompatible units not combined.
def test_incompatible_units_not_combined():
    table = [
        {
            "Category": "Technology",
            "Sales": 1000,
            "Profit Margin %": 20,
        },
        {
            "Category": "Furniture",
            "Sales": 800,
            "Profit Margin %": 10,
        },
    ]

    figure = build_chart(table)

    # Verify the expected behavior against the test assertion.
    assert len(figure.data) == 2
    # Verify the expected behavior against the test assertion.
    assert figure.data[1].yaxis == "y2"


# Verify that years sorted chronologically.
def test_years_sorted_chronologically():
    table = [
        {"Year": 2025, "Sales": 1500},
        {"Year": 2023, "Sales": 1000},
        {"Year": 2024, "Sales": 1200},
    ]

    figure = build_chart(table)

    assert list(figure.data[0].x) == [
        "2023",
        "2024",
        "2025",
    ]


# Verify that chart preserves calculated values.
def test_chart_preserves_calculated_values():
    table = [
        {"Region": "West", "Profit": 110798.817},
        {"Region": "East", "Profit": 94883.2603},
    ]

    figure = build_chart(table)

    assert list(figure.data[0].y) == [
        110798.817,
        94883.2603,
    ]


# Verify that duplicate categories not charted.
def test_duplicate_categories_not_charted():
    table = [
        {"Category": "Technology", "Profit": 100},
        {"Category": "Technology", "Profit": 200},
    ]

    assert build_chart(table) is None


# Verify that index column ignored.
def test_index_column_ignored():
    table = [
        {"index": 3, "Region": "West", "Profit": 1000},
        {"index": 1, "Region": "East", "Profit": 800},
    ]

    figure = build_chart(table)

    assert figure is not None
    assert len(figure.data) == 1
    assert figure.data[0].name == "Profit"
    assert list(figure.data[0].y) == [1000, 800]


# Verify that growth prioritized over sales.
def test_growth_prioritized_over_sales():
    table = [
        {
            "Year": 2023,
            "Total Sales": 1000,
            "Sales Growth %": None,
        },
        {
            "Year": 2024,
            "Total Sales": 1500,
            "Sales Growth %": 50.0,
        },
    ]

    figure = build_chart(table)

    assert figure is not None
    assert figure.data[0].type == "bar"
    assert figure.data[0].name == "Sales Growth %"
    assert figure.data[0].y[1] == 50.0
    assert figure.layout.yaxis.ticksuffix == "%"


# Verify that negative growth color.
def test_negative_growth_color():
    table = [
        {"Year": 2024, "Sales Growth %": -4.26},
        {"Year": 2025, "Sales Growth %": 29.80},
    ]

    figure = build_chart(table)

    assert list(figure.data[0].marker.color) == [
        "#EF4444",
        "#3B82F6",
    ]


# Verify that dark chart background.
def test_dark_chart_background():
    table = [
        {"Region": "West", "Profit": 1000},
        {"Region": "East", "Profit": 800},
    ]

    figure = build_chart(table)

    assert figure.layout.paper_bgcolor == "#111827"
    assert figure.layout.plot_bgcolor == "#111827"


# Verify that index only is not charted.
def test_index_only_is_not_charted():
    table = [
        {"index": 0, "Region": "West"},
        {"index": 1, "Region": "East"},
    ]

    assert build_chart(table) is None


# --------------------------------------------------
# Currency-aware chart formatting
# --------------------------------------------------


# Verify that chart currency resolution.
@pytest.mark.parametrize(
    "column_type, expected",
    [
        ("money", None),
        ("money:USD", "USD"),
        ("money:EUR", "EUR"),
        ("money:GBP", "GBP"),
        ("money:CAD", "CAD"),
        ("money:AUD", "AUD"),
        ("money:JPY", "JPY"),
        ("money:INR", "INR"),
        ("money:CNY", "CNY"),
        ("money:UNKNOWN", None),
        ("percentage", None),
        ("count", None),
        ("number", None),
        ("identifier", None),
    ],
)
def test_chart_currency_resolution(
    column_type,
    expected,
):
    assert get_chart_currency(column_type) == expected


# Verify that explicit currency chart.
@pytest.mark.parametrize(
    "currency, prefix",
    [
        ("USD", "$"),
        ("EUR", "€"),
        ("GBP", "£"),
        ("CAD", "CAD "),
        ("AUD", "AUD "),
        ("JPY", "JPY "),
        ("INR", "INR "),
        ("CNY", "CNY "),
    ],
)
def test_explicit_currency_chart(
    currency,
    prefix,
):
    column = f"Revenue_{currency}"

    table = [
        {
            "Region": "West",
            column: 10000.5678,
        },
        {
            "Region": "East",
            column: 8000.1234,
        },
    ]

    figure = build_chart(table)

    assert figure is not None
    assert len(figure.data) == 1

    assert figure.layout.yaxis.title.text == (f"Amount ({currency})")

    assert figure.layout.yaxis.tickprefix == prefix

    assert figure.layout.yaxis.tickformat == ",.2f"

    assert list(figure.data[0].customdata) == [
        f"{prefix}10,000.57",
        f"{prefix}8,000.12",
    ]

    assert "%{customdata}" in (figure.data[0].hovertemplate)

    # Preserve original calculated values.
    assert list(figure.data[0].y) == [
        10000.5678,
        8000.1234,
    ]


# Verify that negative currency hover.
def test_negative_currency_hover():
    table = [
        {
            "Region": "West",
            "Net_Profit_EUR": -1250.7543,
        },
        {
            "Region": "East",
            "Net_Profit_EUR": 800.1234,
        },
    ]

    figure = build_chart(table)

    assert list(figure.data[0].customdata) == [
        "-€1,250.75",
        "€800.12",
    ]

    assert list(figure.data[0].y) == [
        -1250.7543,
        800.1234,
    ]


# Verify that same currency metrics combined.
def test_same_currency_metrics_combined():
    table = [
        {
            "Region": "West",
            "Revenue_EUR": 10000,
            "Net_Profit_EUR": 2000,
        },
        {
            "Region": "East",
            "Revenue_EUR": 8000,
            "Net_Profit_EUR": 1500,
        },
    ]

    figure = build_chart(table)

    assert len(figure.data) == 2

    assert figure.layout.yaxis.title.text == ("Amount (EUR)")


# Verify that different currencies not combined.
def test_different_currencies_not_combined():
    table = [
        {
            "Region": "West",
            "Revenue_USD": 10000,
            "Revenue_EUR": 8000,
        },
        {
            "Region": "East",
            "Revenue_USD": 5000,
            "Revenue_EUR": 4000,
        },
    ]

    figure = build_chart(table)

    # Verify the expected behavior against the test assertion.
    assert len(figure.data) == 2
    # Verify the expected behavior against the test assertion.
    assert figure.data[1].yaxis == "y2"

    # Verify the expected behavior against the test assertion.
    assert figure.layout.yaxis.tickprefix == "$"

    assert list(figure.data[0].y) == [
        10000,
        5000,
    ]


def test_unspecified_money_chart():
    figure = build_chart(
        [{"Region": "West", "Sales": 1000}, {"Region": "East", "Sales": 800}]
    )
    assert figure.layout.yaxis.title.text == "Sales"
    assert not figure.layout.yaxis.tickprefix
    assert "$" not in figure.data[0].hovertemplate


# Verify that currency annual line chart.
def test_currency_annual_line_chart():
    table = [
        {"Year": 2025, "Revenue_GBP": 15000},
        {"Year": 2023, "Revenue_GBP": 10000},
        {"Year": 2024, "Revenue_GBP": 12000},
    ]

    figure = build_chart(table)

    assert figure.data[0].type == "scatter"

    assert list(figure.data[0].x) == [
        "2023",
        "2024",
        "2025",
    ]

    assert list(figure.data[0].customdata) == [
        "£10,000.00",
        "£12,000.00",
        "£15,000.00",
    ]

    assert figure.layout.yaxis.tickprefix == "£"


# Verify that currency missing value hover.
def test_currency_missing_value_hover():
    table = [
        {"Region": "West", "Revenue_EUR": 1000},
        {"Region": "East", "Revenue_EUR": None},
    ]

    figure = build_chart(table)

    assert figure is not None

    assert list(figure.data[0].customdata) == [
        "€1,000.00",
        "Unavailable",
    ]


# Verify that currency and percentage not combined.
def test_currency_and_percentage_not_combined():
    table = [
        {
            "Region": "West",
            "Revenue_EUR": 10000,
            "Profit_Margin_Pct": 20,
        },
        {
            "Region": "East",
            "Revenue_EUR": 8000,
            "Profit_Margin_Pct": 15,
        },
    ]

    figure = build_chart(table)

    # Verify the expected behavior against the test assertion.
    assert len(figure.data) == 2
    # Verify the expected behavior against the test assertion.
    assert figure.data[1].yaxis == "y2"

    # Verify the expected behavior against the test assertion.
    assert figure.layout.yaxis.tickprefix == "€"


# Verify that currency growth priority preserved.
def test_currency_growth_priority_preserved():
    table = [
        {
            "Year": 2023,
            "Revenue_EUR": 10000,
            "Revenue_Growth_Pct": None,
        },
        {
            "Year": 2024,
            "Revenue_EUR": 12000,
            "Revenue_Growth_Pct": 20,
        },
    ]

    figure = build_chart(table)

    assert len(figure.data) == 1
    assert figure.data[0].type == "bar"

    assert figure.layout.yaxis.title.text == ("Percentage")

    assert figure.layout.yaxis.ticksuffix == "%"


# Verify that currency chart preserves input.
def test_currency_chart_preserves_input():
    table = [
        {
            "Region": "West",
            "Revenue_EUR": 10000.5678,
        },
        {
            "Region": "East",
            "Revenue_EUR": 8000.1234,
        },
    ]

    original = [row.copy() for row in table]

    build_chart(table)

    assert table == original


# --------------------------------------------------
# Generalized categorical chart dimensions
# --------------------------------------------------


# Verify that inferred chart dimension.
@pytest.mark.parametrize(
    "dimension",
    [
        "Department",
        "Merchandise_Family",
        "Marketing_Channel",
        "Employee_Role",
        "Supplier",
        "Warehouse",
        "Business_Unit",
        "Customer_Type",
    ],
)
def test_inferred_chart_dimension(dimension):
    table = [
        {
            dimension: "Group A",
            "Revenue_USD": 10000,
        },
        {
            dimension: "Group B",
            "Revenue_USD": 8000,
        },
    ]

    figure = build_chart(table)

    assert figure is not None
    assert figure.data[0].type == "bar"

    assert list(figure.data[0].x) == [
        "Group A",
        "Group B",
    ]

    assert list(figure.data[0].y) == [
        10000,
        8000,
    ]

    assert figure.layout.yaxis.tickprefix == "$"


# Verify that department financial chart.
def test_department_financial_chart():
    table = [
        {
            "Department": "Engineering",
            "Total_Revenue_USD": 12500,
            "Total_Net_Profit_USD": 2500,
        },
        {
            "Department": "Marketing",
            "Total_Revenue_USD": 8000,
            "Total_Net_Profit_USD": -500,
        },
        {
            "Department": "Finance",
            "Total_Revenue_USD": 10500,
            "Total_Net_Profit_USD": 1500,
        },
        {
            "Department": "Operations",
            "Total_Revenue_USD": 4000,
            "Total_Net_Profit_USD": 750,
        },
    ]

    figure = build_chart(table)

    assert figure is not None
    assert len(figure.data) == 2

    assert list(figure.data[1].y) == [
        2500,
        -500,
        1500,
        750,
    ]

    assert figure.layout.yaxis.title.text == ("Amount (USD)")


# Verify that unfamiliar business dimension chart.
def test_unfamiliar_business_dimension_chart():
    table = [
        {
            "Merchandise_Family": "Electronics",
            "Billed_Value_USD": 20000,
        },
        {
            "Merchandise_Family": "Furniture",
            "Billed_Value_USD": 12000,
        },
        {
            "Merchandise_Family": "Clothing",
            "Billed_Value_USD": 10000,
        },
    ]

    figure = build_chart(table)

    assert figure is not None

    assert list(figure.data[0].y) == [
        20000,
        12000,
        10000,
    ]


# Verify that identifier or free text not inferred.
@pytest.mark.parametrize(
    "dimension",
    [
        "Order_ID",
        "Employee_ID",
        "Product_SKU",
        "Customer_Email",
        "Transaction_UUID",
        "Description",
        "Notes",
    ],
)
def test_identifier_or_free_text_not_inferred(dimension):
    table = [
        {
            dimension: "Value A",
            "Revenue_USD": 1000,
        },
        {
            dimension: "Value B",
            "Revenue_USD": 2000,
        },
    ]

    assert build_chart(table) is None


# Verify that multiple inferred dimensions rejected.
def test_multiple_inferred_dimensions_rejected():
    table = [
        {
            "Department": "Engineering",
            "Warehouse": "North",
            "Revenue_USD": 1000,
        },
        {
            "Department": "Finance",
            "Warehouse": "South",
            "Revenue_USD": 2000,
        },
    ]

    assert build_chart(table) is None


# Verify that known and inferred dimensions rejected.
def test_known_and_inferred_dimensions_rejected():
    table = [
        {
            "Region": "West",
            "Department": "Engineering",
            "Revenue_USD": 1000,
        },
        {
            "Region": "East",
            "Department": "Finance",
            "Revenue_USD": 2000,
        },
    ]

    assert build_chart(table) is None


# Verify that duplicate inferred dimension rejected.
def test_duplicate_inferred_dimension_rejected():
    table = [
        {
            "Department": "Finance",
            "Revenue_USD": 1000,
        },
        {
            "Department": "Finance",
            "Revenue_USD": 2000,
        },
    ]

    assert build_chart(table) is None


# Verify that invalid inferred dimension rejected.
@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        "",
        "   ",
        "A" * 81,
    ],
)
def test_invalid_inferred_dimension_rejected(
    invalid_value,
):
    table = [
        {
            "Department": "Finance",
            "Revenue_USD": 1000,
        },
        {
            "Department": invalid_value,
            "Revenue_USD": 2000,
        },
    ]

    assert build_chart(table) is None


# Verify that inferred dimension preserves input.
def test_inferred_dimension_preserves_input():
    table = [
        {
            "Department": "Engineering",
            "Revenue_EUR": 1000.5678,
        },
        {
            "Department": "Finance",
            "Revenue_EUR": 2000.1234,
        },
    ]

    original = [row.copy() for row in table]

    figure = build_chart(table)

    assert figure is not None
    assert table == original

    assert list(figure.data[0].y) == [
        1000.5678,
        2000.1234,
    ]


def test_long_categories_numbered_metric_panels():
    table = [
        {
            "Subcategory": "Electronics|" + "A" * 40,
            "Product Count": 233,
            "Avg Customer Rating": 4.15,
            "Avg Discount %": 59.38,
        },
        {
            "Subcategory": "Electronics|" + "B" * 40,
            "Product Count": 76,
            "Avg Customer Rating": 4.03,
            "Avg Discount %": 69.82,
        },
    ]
    figure = build_chart(table)
    assert len(figure.data) == 3
    assert list(figure.data[0].x) == ["1", "2"]
    assert figure.data[1].yaxis == "y2"
    assert figure.layout.meta["category_index"][0] == "Electronics | " + "A" * 40
    assert figure.layout.yaxis3.ticksuffix == "%"


def test_unfamiliar_short_labels_separate_measures():
    # Verify that unfamiliar short labels separate measures behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    table = [
        {
            "Team": "North",
            "Ticket Count": 800,
            "Mean Satisfaction": 4.2,
            "Resolution Pct": 91,
        },
        {
            "Team": "South",
            "Ticket Count": 500,
            "Mean Satisfaction": 3.8,
            "Resolution Pct": 85,
        },
    ]
    figure = build_chart(table)
    # Verify the expected behavior against the test assertion.
    assert len(figure.data) == 3
    # Verify the expected behavior against the test assertion.
    assert figure.data[1].yaxis == "y2"
    # Verify the expected behavior against the test assertion.
    assert figure.layout.yaxis3.ticksuffix == "%"
    # Verify the expected behavior against the test assertion.
    assert not figure.layout.meta.get("category_index")


def test_calendar_weekday_order_and_explicit_ranking():
    # Verify that calendar weekday order and explicit ranking behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    from app.temporal_order import order_temporal_table
    import pandas as pd

    df = pd.DataFrame({"Weekday": ["Tue", "Sun", "Mon"], "Revenue": [9, 2, 5]})
    # Verify the expected behavior against the test assertion.
    assert order_temporal_table(df)["Weekday"].tolist() == ["Mon", "Tue", "Sun"]
    # Verify the expected behavior against the test assertion.
    assert list(build_chart(df).data[0].x) == ["Mon", "Tue", "Sun"]
    # Verify the expected behavior against the test assertion.
    assert list(build_chart(df, question="Rank weekdays by revenue").data[0].x) == [
        "Tue",
        "Sun",
        "Mon",
    ]
    # Verify the expected behavior against the test assertion.
    assert df["Weekday"].tolist() == ["Tue", "Sun", "Mon"]


def test_calendar_month_and_daypart_order():
    # Verify that calendar month and daypart order behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from app.temporal_order import order_temporal_table
    import pandas as pd

    for column, values, expected in [
        ("Month", ["Dec", "Feb", "Jan"], ["Jan", "Feb", "Dec"]),
        ("Year Month", ["2025-01", "2024-12"], ["2024-12", "2025-01"]),
        (
            "Time of Day",
            ["Night", "Morning", "Afternoon"],
            ["Morning", "Afternoon", "Night"],
        ),
        ("Hour of Day", [16, 6, 10], [6, 10, 16]),
    ]:
        # Verify the expected behavior against the test assertion.
        assert (
            order_temporal_table(pd.DataFrame({column: values}))[column].tolist()
            == expected
        )


def test_daypart_dimension_with_three_metrics():
    # Verify that daypart dimension with three metrics behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    figure = build_chart(
        [
            {
                "Time of Day": "Night",
                "Revenue": 40,
                "Record Count": 2,
                "Average Amount": 20,
            },
            {
                "Time of Day": "Morning",
                "Revenue": 30,
                "Record Count": 3,
                "Average Amount": 10,
            },
            {
                "Time of Day": "Afternoon",
                "Revenue": 35,
                "Record Count": 5,
                "Average Amount": 7,
            },
        ]
    )
    # Verify the expected behavior against the test assertion.
    assert figure is not None
    # Verify the expected behavior against the test assertion.
    assert len(figure.data) == 3
    # Verify the expected behavior against the test assertion.
    assert list(figure.data[0].x) == ["Morning", "Afternoon", "Night"]
    # Verify the expected behavior against the test assertion.
    assert figure.layout.xaxis.showticklabels is False
    # Verify the expected behavior against the test assertion.
    assert figure.layout.xaxis3.showticklabels is True


def test_dense_month_labels_thinned_without_dropping_points():
    # Verify that dense month labels thinned without dropping points behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    figure = build_chart(
        [{"Year Month": f"2025-{i:02d}", "Revenue": i} for i in range(1, 13)]
    )
    # Verify the expected behavior against the test assertion.
    assert len(figure.data[0].x) == 12
    # Verify the expected behavior against the test assertion.
    assert len(figure.layout.xaxis.tickvals) <= 8


def test_year_month_pair_chart():
    # Verify that year month pair chart behaves as expected under the supplied
    # test conditions and preserves the required application behavior.
    figure = build_chart(
        [
            {"Year": 2025, "Month": 1, "Revenue": 20},
            {"Year": 2024, "Month": 12, "Revenue": 10},
        ]
    )
    # Verify the expected behavior against the test assertion.
    assert figure is not None
    # Verify the expected behavior against the test assertion.
    assert list(figure.data[0].x) == ["2024-12", "2025-01"]
    # Verify the expected behavior against the test assertion.
    assert list(figure.data[0].y) == [10, 20]


def test_crowded_medium_labels_have_index():
    # Verify that crowded medium labels have index behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    labels = ["Department " + str(i) for i in range(8)]
    figure = build_chart(
        [{"Team": label, "Revenue": i} for i, label in enumerate(labels)]
    )
    # Verify the expected behavior against the test assertion.
    assert figure.layout.meta["category_index"] == labels


def test_numbered_moderate_labels_readable_in_static_chart():
    # Verify that numbered moderate labels readable in static chart behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    labels = ["Department " + str(i) for i in range(8)]
    figure = build_chart(
        [{"Team": label, "Revenue": i} for i, label in enumerate(labels)]
    )
    # Verify the expected behavior against the test assertion.
    assert figure.data[0].textposition == "none"
    # Verify the expected behavior against the test assertion.
    assert "Department" in figure.layout.xaxis.ticktext[0]
    # Verify the expected behavior against the test assertion.
    assert figure.layout.meta["category_index"] == labels


def test_requested_margin_prioritized_over_order_count():
    # Verify that requested margin prioritized over order count behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    figure = build_chart(
        [
            {
                "Region": "East",
                "Total Revenue USD": 100,
                "Total Net Profit USD": 20,
                "Order Count": 5,
                "Net Profit Margin %": 20,
            },
            {
                "Region": "West",
                "Total Revenue USD": 200,
                "Total Net Profit USD": 40,
                "Order Count": 10,
                "Net Profit Margin %": 20,
            },
        ],
        "Compare regions by total revenue, total net profit, and net profit margin.",
    )
    # Verify the expected behavior against the test assertion.
    assert any("Margin" in trace.name for trace in figure.data)
    # Verify the expected behavior against the test assertion.
    assert not any("Order Count" in trace.name for trace in figure.data)


def test_requested_average_discount_alias():
    # Verify that requested average discount alias behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    figure = build_chart(
        [
            {
                "Product Type": x,
                "Total Revenue USD": 100,
                "Total Net Profit USD": 20,
                "Avg Discount %": 10,
                "Net Profit Margin %": 20,
            }
            for x in ["A", "B"]
        ],
        "Compare product categories by total revenue, average discount percentage, and net profit margin.",
    )
    # Verify the expected behavior against the test assertion.
    assert any("discount" in t.name.lower() for t in figure.data)
    # Verify the expected behavior against the test assertion.
    assert not any("net profit usd" in t.name.lower() for t in figure.data)


def test_exported_long_category_index():
    # Verify that exported long category index behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    labels = ["Department " + "A" * 40, "Department " + "B" * 40]
    figure = build_chart(
        [{"Team": label, "Revenue": i} for i, label in enumerate(labels)]
    )
    index = next(a for a in figure.layout.annotations if "Category index" in a.text)
    # Verify the expected behavior against the test assertion.
    assert labels[0] in index.text
    # Verify the expected behavior against the test assertion.
    assert labels[1] in index.text
    # Verify the expected behavior against the test assertion.
    assert figure.layout.margin.b > 65


def test_month_string_dimension_is_temporal():
    # Verify that month string dimension is temporal behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    fig = build_chart(
        [
            {"Year Month Str": "2024-01", "Revenue": 100},
            {"Year Month Str": "2024-02", "Revenue": 200},
        ],
        "Monthly revenue trend",
    )
    # Verify the expected behavior against the test assertion.
    assert fig.data[0].type == "scatter"
    # Verify the expected behavior against the test assertion.
    assert list(fig.data[0].x) == ["2024-01", "2024-02"]


def test_question_chart_crowded_labels_horizontal():
    # Verify that question chart crowded labels horizontal behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    labels = ["Department " + str(i) for i in range(8)]
    fig = build_chart(
        [
            {"Team": x, "Revenue (currency unspecified)": i}
            for i, x in enumerate(labels)
        ],
        "Compare revenue by team",
    )
    # Verify the expected behavior against the test assertion.
    assert fig.data[0].orientation == "h"
    # Verify the expected behavior against the test assertion.
    assert list(fig.data[0].y) == labels
    # Verify the expected behavior against the test assertion.
    assert list(fig.data[0].x) == list(range(8))
    # Verify the expected behavior against the test assertion.
    assert fig.layout.xaxis.tickprefix == ""
    # Verify the expected behavior against the test assertion.
    assert not fig.layout.meta.get("category_index")


def test_partial_month_chart_sorted_and_marked():
    # Verify that partial month chart sorted and marked behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    fig = build_chart(
        [
            {"Year Month": "2025-03", "Revenue": 10, "Partial Observed Coverage": True},
            {
                "Year Month": "2025-02",
                "Revenue": 20,
                "Partial Observed Coverage": False,
            },
        ],
        "Monthly revenue trend",
    )
    # Verify the expected behavior against the test assertion.
    assert list(fig.data[0].x) == ["2025-02", "2025-03"]
    # Verify the expected behavior against the test assertion.
    assert len(fig.data) == 1
    # Verify the expected behavior against the test assertion.
    assert any(s.x0 == "2025-03" for s in fig.layout.shapes)
    # Verify the expected behavior against the test assertion.
    assert any("Partial observed coverage" in a.text for a in fig.layout.annotations)


def test_month_string_unsorted():
    # Verify that month string unsorted behaves as expected under the supplied
    # test conditions and preserves the required application behavior.
    fig = build_chart(
        [
            {"Year Month Str": "2025-02", "Revenue": 2},
            {"Year Month Str": "2025-01", "Revenue": 1},
        ],
        "Monthly trend",
    )
    # Verify the expected behavior against the test assertion.
    assert list(fig.data[0].x) == ["2025-01", "2025-02"]


def test_explicit_four_metrics_preserved():
    # Verify that explicit four metrics preserved behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    table = [
        {
            "Period Type": p,
            "Total Revenue": 100,
            "Avg Daily Revenue": 20,
            "Avg Revenue per Record": 5,
            "Record Count": 20,
        }
        for p in ("Weekday", "Weekend")
    ]
    fig = build_chart(
        table,
        "Compare revenue, average daily revenue, average revenue per record, and record counts",
    )
    # Verify the expected behavior against the test assertion.
    assert len(fig.data) == 4


def test_profitability_prioritized_over_count():
    # Verify that profitability prioritized over count behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    table = [
        {
            "Product Type": p,
            "Total Revenue USD": 100,
            "Record Count": 20,
            "Revenue Contribution %": 50,
            "Net Profit Margin %": 20,
        }
        for p in ("A", "B")
    ]
    fig = build_chart(
        table,
        "Identify highest revenue category, contribution to total revenue and compare profitability",
    )
    # Verify the expected behavior against the test assertion.
    assert any("Margin" in trace.name for trace in fig.data)
    # Verify the expected behavior against the test assertion.
    assert not any(trace.name == "Record Count" for trace in fig.data)


def test_weekday_requested_metrics_exclude_observed_days():
    # Verify that weekday requested metrics exclude observed days behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    table = [
        {
            "Period Type": p,
            "Total Revenue (currency unspecified)": 100,
            "Record Count": 20,
            "Observed Days": 2,
            "Avg Revenue per Record (currency unspecified)": 5,
            "Avg Daily Revenue (currency unspecified)": 50,
            "Records per Observed Day": 10,
        }
        for p in ("Weekday", "Weekend")
    ]
    fig = build_chart(
        table,
        "Compare total revenue, daily revenue, revenue per record, total record counts and records per observed day.",
    )
    # Verify the expected behavior against the test assertion.
    assert len(fig.data) == 5
    # Verify the expected behavior against the test assertion.
    assert not any(trace.name == "Observed Days" for trace in fig.data)
