import pandas as pd

from agent import research
from agent.catalog_quality import catalog_guard
from agent.result_formatter import format_named_value, format_structured_value


def test_natural_research(monkeypatch):
    monkeypatch.setattr(research, "fetch_indicator", lambda *args: (2024, 3.5))
    question = "What is the current inflation rate in India?"
    assert research.is_research_request(question)
    assert "India (2024)" in research.try_research(question)["answer"]
    assert not research.is_research_request("Calculate average discount")


def test_catalog_revenue():
    df = pd.DataFrame(
        {"product_id": ["A"], "actual_price": [100], "discounted_price": [80]}
    )
    assert (
        "cannot be calculated"
        in catalog_guard(df, "Calculate total sales revenue")["answer"]
    )
    assert catalog_guard(df, "Calculate average price") is None
    assert (
        catalog_guard(df.assign(quantity_sold=2), "Calculate total sales revenue")
        is None
    )


def test_units_and_nested_values():
    assert format_named_value("Records With Discount At Least 50 %", 751) == "751"
    assert format_named_value("Average Rating", 4.096584699453552) == "4.10"
    assert format_named_value("Share of records %", 51.26) == "51.26%"
    assert "**Rating count:** 2" in format_structured_value(
        "missing", {"rating_count": 2}
    )


from agent.catalog_report import catalog_report
from agent.result_formatter import escape_text


def catalog():
    return pd.DataFrame(
        {
            "product_id": ["a"] * 5 + ["b"],
            "category": ["A|B"] * 6,
            "actual_price": ["₹1,000"] * 6,
            "discounted_price": ["₹500"] * 6,
            "discount_percentage": ["50%"] * 6,
            "rating": ["4"] * 5 + ["|"],
            "rating_count": ["1,000"] * 5 + [None],
        }
    )


def test_quality():
    answer = catalog_report(catalog(), "Analyze data quality")["answer"]
    assert "| actual\\_price | 0 |" in answer
    assert "| rating | 1 |" in answer
    assert "| rating\\_count | 0 |" in answer


def test_summary_and_recommendations():
    answer = catalog_report(catalog(), "Prepare an executive summary")["answer"]
    assert "INR 500.00" in answer
    assert "**3." in answer
    assert "not sales volumes" in answer


def test_context(monkeypatch):
    monkeypatch.setattr(research, "fetch_indicator", lambda *args: (2025, 2.4))
    answer = catalog_report(
        catalog(), "Recommend pricing strategies based on economic conditions in India"
    )["answer"]
    assert "India (2025)" in answer
    assert "World Bank" in answer
    assert research.economic_context("Calculate mean price") is None


def test_display():
    assert escape_text("A|B") == r"A \| B"
    assert "1,465.00%" not in format_structured_value(
        "Invalid numeric values", {"discount_percentage": 1465}
    )
    assert format_named_value("Overall Avg Rating", 4.09658) == "4.10"


def test_leading_percent_unit():
    assert format_named_value("% Products Rating Below 3", 0.41) == "0.41%"
