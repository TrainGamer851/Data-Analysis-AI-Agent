import pandas as pd

from agent.derived_metrics import try_derived_metrics
from agent.grouped_ratio import try_grouped_ratio
from agent.result_formatter import format_formula
from benchmarks.retail_acceptance import RETAIL_QUESTIONS


def test_formula_delimiters_preserve_edge_backticks():
    assert format_formula("Revenue_USD") == "`Revenue_USD`"
    assert format_formula("`column`") == "`` `column` ``"


def test_ratio_summary_does_not_duplicate_supporting_table():
    df = pd.DataFrame(
        {
            "Campaign": ["Email", "Search"],
            "Revenue_USD": [40, 15],
            "Impressions": [100, 100],
        }
    )
    result = try_grouped_ratio(
        df,
        "Which campaign has the highest revenue per impression? Show the ratio for each campaign.",
    )
    assert "Revenue USD per Impressions" in result["answer"]
    assert "- Search:" not in result["answer"]
    assert len(result["table"]) == 2
    assert result["table"][1]["Revenue_USD per Impressions"] == 0.15


def test_derived_table_has_business_headings():
    df = pd.DataFrame({"Quantity": [2, 3], "UnitPrice": [5, 5], "Country": ["A", "B"]})
    history = [{"role": "user", "content": RETAIL_QUESTIONS[0]}]
    result = try_derived_metrics(
        df,
        "Across the entire dataset, calculate net recorded revenue by Country and identify the highest country.",
        history,
    )
    assert "| Country | Net recorded revenue |" in result["answer"]
    assert "| B | 15.00 |" in result["answer"]
