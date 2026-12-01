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
