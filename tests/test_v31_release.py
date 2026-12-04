import pandas as pd

from agent.grouped_ratio import try_grouped_ratio
from agent.verified_analysis import try_verified_analysis


def test_ratio_uses_group_totals_on_unfamiliar_data():
    df = pd.DataFrame(
        {"Channel": ["A", "A", "B"], "Receipts": [10, 90, 30], "Visits": [1, 99, 10]}
    )
    result = try_grouped_ratio(
        df,
        "Which channel has the highest receipts per visit? Show the ratio for each channel.",
    )
    assert result["table"][0] == {"Channel": "B", "Receipts per Visits": 3.0}
    assert result["table"][1]["Receipts per Visits"] == 1.0
    assert "recommend" not in result["answer"].lower()


def test_ratio_rejects_zero_denominator():
    df = pd.DataFrame(
        {"Campaign": ["A"], "Generated_Revenue": [10], "Impressions": [0]}
    )
    result = try_grouped_ratio(
        df,
        "Which campaign has the highest revenue per impression? Show the ratio for each campaign.",
    )
    assert "Clarification needed" in result["answer"]
    assert result["table"] is None


def test_column_name_rendered_as_code():
    df = pd.DataFrame({"Revenue_USD": [10, None]})
    result = try_verified_analysis(
        df,
        "Calculate total revenue and report valid, missing and invalid observations.",
    )
    assert "`Revenue_USD`" in result["answer"]
    assert r"Revenue\_USD" not in result["answer"]
