import pandas as pd
import pytest
from agent.analysis_planner import try_planned_analysis
from agent.calculation_library import ratio, CalculationError


# Verify that ratios.
@pytest.mark.parametrize(
    "metric,columns,expected",
    [
        ("roas", {"Revenue": [100, 200], "Advertising_Spend": [20, 30]}, 6),
        ("marketing roi", {"Revenue": [100, 200], "Advertising_Spend": [20, 30]}, 500),
        ("conversion rate", {"Conversions": [2, 8], "Clicks": [10, 90]}, 10),
        ("click through rate", {"Clicks": [10], "Impressions": [100]}, 10),
        (
            "customer acquisition cost",
            {"Acquisition_Cost": [100], "New_Customers": [4]},
            25,
        ),
        ("cost per conversion", {"Advertising_Spend": [100], "Conversions": [4]}, 25),
        ("inventory turnover", {"COGS": [100], "Average_Inventory_Value": [20]}, 5),
        (
            "employee attrition rate",
            {"Employee_Departures": [2], "Average_Headcount": [20]},
            10,
        ),
        ("net profit margin", {"Net_Profit": [20], "Revenue": [100]}, 20),
        ("gross profit margin", {"Gross_Profit": [40], "Revenue": [100]}, 40),
        ("investment roi", {"Investment_Return": [150], "Investment_Cost": [100]}, 50),
    ],
)
def test_ratios(metric, columns, expected):
    assert ratio(pd.DataFrame(columns), metric)[0] == pytest.approx(expected)


# Verify that invalid ratio.
@pytest.mark.parametrize(
    "columns",
    [
        {"Revenue": [100], "Advertising_Spend": [0]},
        {"Revenue": [100], "Advertising_Spend": [None]},
        {"Revenue_USD": [100], "Advertising_Spend_EUR": [20]},
        {"Revenue": [100], "Sales": [100], "Advertising_Spend": [20]},
        {"Revenue": ["100"], "Advertising_Spend": [20]},
    ],
)
def test_invalid_ratio(columns):
    with pytest.raises(CalculationError):
        ratio(pd.DataFrame(columns), "roas")


# Verify that planned.
@pytest.mark.parametrize(
    "question,columns,expected",
    [
        (
            "Calculate the total inventory value",
            {"Stock_On_Hand": [2, 3], "Unit_Cost_USD": [10, 20]},
            "$80.00",
        ),
        ("Calculate employee headcount", {"Employee_ID": ["a", "a", "b"]}, "2"),
        (
            "Calculate repeat purchase rate",
            {"Customer_ID": ["a", "a", "a", "b"], "Order_ID": ["1", "1", "2", "3"]},
            "50.00%",
        ),
        ("Calculate mean of column X", {"X": [1, 2, 3]}, "2"),
        ("Calculate sample variance of column X", {"X": [1, 2, 3]}, "1"),
        ("Calculate 50 percentile of column X", {"X": [1, 2, 3]}, "2"),
        (
            "Calculate Kendall correlation of columns X and Y",
            {"X": [1, 2, 3], "Y": [3, 2, 1]},
            "-1.0000",
        ),
        (
            "Calculate break even units",
            {"Fixed_Costs": [101], "Unit_Price": [20], "Unit_Variable_Cost": [10]},
            "11",
        ),
    ],
)
def test_planned(question, columns, expected):
    df = pd.DataFrame(columns)
    before = df.copy(deep=True)
    out = try_planned_analysis(df, question)
    assert out["error"] is None
    assert f"**{expected}**" in out["answer"]
    pd.testing.assert_frame_equal(df, before)


# Verify that complex falls through.
def test_complex_falls_through():
    assert (
        try_planned_analysis(pd.DataFrame({"X": [1]}), "Calculate ROAS by region")
        is None
    )


# Verify that clarification.
def test_clarification():
    out = try_planned_analysis(pd.DataFrame({"Revenue": [100]}), "Calculate ROAS")
    assert "unique column" in out["answer"]


# Verify that runner uses planner without model.
def test_runner_uses_planner_without_model(tmp_path, monkeypatch):
    import agent.agent_runner as runner

    path = tmp_path / "marketing.csv"
    pd.DataFrame({"Revenue": [100, 200], "Advertising_Spend": [20, 30]}).to_csv(
        path, index=False
    )

    # Reject a calculation that uses an unsupported or unsafe operation.
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected general AI route")

    monkeypatch.setattr(runner, "run_agent", forbidden)
    out = runner.run_analysis(str(path), "Calculate ROAS", explain=True)
    assert out["error"] is None
    # Verify the expected behavior against the test assertion.
    assert "**6.00×**" in out["answer"]


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Calculate return on advertising spend (ROAS).", "**2.57×**"),
        ("Now calculate marketing ROI using the same data.", "**157.14%**"),
        ("What is the return on advertising spend?", "**2.57×**"),
    ],
)
def test_marketing_intent_variants(question, expected):
    # Verify that marketing intent variants behaves as expected under the supplied
    # test conditions and preserves the required application behavior.
    df = pd.DataFrame({"Generated_Revenue": [9000], "Advertising_Spend": [3500]})
    # Verify the expected behavior against the test assertion.
    assert expected in try_planned_analysis(df, question)["answer"]


def test_headcount_alias_counts_unique_ids():
    # Verify that headcount alias counts unique ids behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    df = pd.DataFrame({"Employee_ID": ["A", "A", "B"]})
    # Verify the expected behavior against the test assertion.
    assert "**2**" in try_planned_analysis(df, "Calculate headcount.")["answer"]


def test_scoped_marketing_intent_not_silently_aggregated():
    # Verify that scoped marketing intent not silently aggregated behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    # Verify the expected behavior against the test assertion.
    assert (
        try_planned_analysis(
            pd.DataFrame({"Revenue": [100]}),
            "Now calculate marketing ROI by region using the same data.",
        )
        is None
    )


@pytest.mark.parametrize("ids", [["A", "A"], ["A", None], ["A", " "]])
def test_inventory_ambiguous_identifiers(ids):
    # Verify that inventory ambiguous identifiers behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    df = pd.DataFrame({"SKU": ids, "Stock_On_Hand": [2, 3], "Unit_Cost": [10, 20]})
    result = try_planned_analysis(df, "Calculate total inventory value.")
    # Verify the expected behavior against the test assertion.
    assert "Confirm whether rows" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "**80**" not in result["answer"]


@pytest.mark.parametrize(
    "result, rejected", [(6, False), (5, True), (float("inf"), True), (True, True)]
)
def test_independent_fallback_scalar(result, rejected):
    # Verify that independent fallback scalar behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.calculation_library import validate_fallback_scalar

    df = pd.DataFrame({"X": [1, 2, 3]})
    # Verify the expected behavior against the test assertion.
    assert (
        bool(validate_fallback_scalar(df, "Calculate sum of column X.", result))
        is rejected
    )
    # Verify the expected behavior against the test assertion.
    assert validate_fallback_scalar(df, "Compare X by region", result) is None


@pytest.mark.parametrize(
    "rows,rejected",
    [
        ([{"Region": "A", "Total": 6}, {"Region": "B", "Total": 3}], False),
        ([{"Region": "A", "Total": 5}, {"Region": "B", "Total": 3}], True),
        ([{"Region": "A", "Total": 6}, {"Region": "A", "Total": 6}], True),
        ([{"Region": "A", "Total": 6}], True),
    ],
)
def test_independent_grouped_aggregate(rows, rejected):
    # Verify that independent grouped aggregation rejects incorrect values, duplicate labels and incomplete group coverage while accepting correct results.
    from agent.calculation_library import validate_fallback_grouped

    df = pd.DataFrame({"Region": ["A", "A", "B"], "Sales": [2, 4, 3]})
    assert (
        bool(
            validate_fallback_grouped(
                df, "Calculate sum of column Sales by column Region.", rows
            )
        )
        is rejected
    )


def test_independent_grouped_ratio():
    # Verify that grouped ratios use summed measures rather than averaging row ratios and reject results with inconsistent values.
    from agent.calculation_library import validate_fallback_grouped

    df = pd.DataFrame({"Region": ["A", "A"], "Sales": [2, 8], "Units": [1, 8]})
    question = "Calculate ratio of sum of column Sales to sum of column Units by column Region."
    assert (
        validate_fallback_grouped(df, question, [{"Region": "A", "Ratio": 10 / 9}])
        is None
    )
    assert validate_fallback_grouped(df, question, [{"Region": "A", "Ratio": 1.5}])


@pytest.mark.parametrize(
    "question,result,rejected",
    [
        ('Calculate sum of column Sales where column Region equals "A".', 6, False),
        ('Calculate sum of column Sales where column Region equals "A".', 9, True),
        ('Calculate sum of column Sales where column Region equals "C".', 0, True),
        (
            "Show percentage contribution of column Sales by column Region.",
            [{"Region": "A", "Share": 200 / 3}, {"Region": "B", "Share": 100 / 3}],
            False,
        ),
        (
            "Show percentage contribution of column Sales by column Region.",
            [{"Region": "A", "Share": 50}, {"Region": "B", "Share": 50}],
            True,
        ),
        (
            "Rank groups of column Region by sum of column Sales descending.",
            [{"Region": "A", "Total": 6}, {"Region": "B", "Total": 3}],
            False,
        ),
        (
            "Rank groups of column Region by sum of column Sales descending.",
            [{"Region": "B", "Total": 3}, {"Region": "A", "Total": 6}],
            True,
        ),
    ],
)
def test_extended_fallback_validation(question, result, rejected):
    # Verify independent validation of exact filters, percentage contributions and group ranking order using known source totals and incorrect alternatives.
    from agent.calculation_library import validate_fallback_extended

    df = pd.DataFrame({"Region": ["A", "A", "B"], "Sales": [2, 4, 3]})
    # Compare the validation decision with the independently specified expected outcome.
    assert bool(validate_fallback_extended(df, question, result)) is rejected
