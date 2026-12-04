import pandas as pd

from agent.derived_metrics import try_derived_metrics
from agent.response_completion import requested_deliverables
from agent.result_formatter import format_named_value
from app.chart_builder import build_chart
from app.table_formatter import format_value


def test_natural_net_revenue():
    df = pd.DataFrame({"Quantity": [2, -1], "UnitPrice": [5, 3]})
    answer = try_derived_metrics(
        df, "What is the total net revenue across the entire dataset?"
    )
    assert "**7.00**" in answer["answer"]
    assert "$" not in answer["answer"]


def test_existing_revenue_not_overridden():
    df = pd.DataFrame({"Quantity": [2], "UnitPrice": [5], "Revenue": [8]})
    assert try_derived_metrics(df, "What is the total net revenue?") is None


def test_currency_not_invented():
    assert format_named_value("Revenue", 1000) == "1,000.00"
    assert format_value(1000, "money") == "1,000.00"
    assert format_named_value("Revenue_GBP", 1000) == "£1,000.00"


def test_simple_ranking_not_extended_interpretation():
    assert (
        requested_deliverables("Which five products generated the highest revenue?")
        == ()
    )
    assert "recommendations" in requested_deliverables(
        "Recommend actions for the highest revenue products"
    )


def test_large_chart_uses_compact_ticks():
    fig = build_chart(
        [{"Country": "A", "Revenue": 284661}, {"Country": "B", "Revenue": 263276}],
        "Create a bar chart of revenue by country",
    )
    assert fig.layout.xaxis.tickformat == "~s" or fig.layout.yaxis.tickformat == "~s"
