import pandas as pd

from agent.compound_analysis import try_compound_analysis
from agent.result_formatter import format_formula


def test_formula_preserves_literal_column_names():
    assert format_formula("sum(Net_Profit) / sum(Revenue)") == (
        "`sum(Net_Profit) / sum(Revenue)`"
    )
    assert format_formula("sum(A`B)") == "``sum(A`B)``"


def test_briefing_uses_observed_margin_gap():
    data = pd.DataFrame(
        {
            "Revenue_USD": [100, 200],
            "Net_Profit_USD": [10, 60],
            "Discount_Pct": [5, 15],
            "Department": ["A", "B"],
        }
    )
    answer = try_compound_analysis(
        data,
        "Produce an executive summary with five key financial metrics, three important findings, three actionable recommendations, and relevant limitations.",
    )["answer"]
    assert "A has a 10.00% margin versus 30.00% for B" in answer
    assert "track aggregate margin and profit" in answer
    assert "Margins by Department range from 10.00%" in answer
