import pytest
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


def test_general_hierarchy_mean():
    # Verify that general hierarchy mean behaves as expected under the supplied
    # test conditions and preserves the required application behavior.
    from agent.grouped_analysis import try_grouped_analysis

    df = pd.DataFrame(
        {"department": ["Ops|A", "Ops|A", "Ops|B", "Sales|A"], "duration": [1, 3, 8, 5]}
    )
    result = try_grouped_analysis(
        df, "Compare average duration across main departments."
    )
    # Verify the expected behavior against the test assertion.
    assert result["table"][1]["Average duration"] == 4
    # Verify the expected behavior against the test assertion.
    assert result["table"][1]["Valid record count"] == 3
    # Verify the expected behavior against the test assertion.
    assert (
        try_grouped_analysis(df, "Compare average duration across subdepartments")
        is None
    )


def test_catalog_hierarchy_mean():
    # Verify that catalog hierarchy mean behaves as expected under the supplied
    # test conditions and preserves the required application behavior.
    from agent.grouped_analysis import try_grouped_analysis

    result = try_grouped_analysis(
        catalog(),
        "Compare the average discount percentages across the main product categories.",
    )
    # Verify the expected behavior against the test assertion.
    assert result["table"][0]["category"] == "A"
    # Verify the expected behavior against the test assertion.
    assert result["table"][0]["Average discount_percentage"] == 50


def test_general_evidence_paragraphs_and_precision():
    # Verify that general evidence paragraphs and precision behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    from agent.result_formatter import (
        structured_evidence_paragraphs,
        format_named_value,
    )

    text = structured_evidence_paragraphs(
        {
            "Strategy": {
                "Description": "Test staffing",
                "Evidence": [{"Records": 328, "Average Sales Per Record": 31.645215}],
            }
        }
    )
    # Verify the expected behavior against the test assertion.
    assert "Test staffing" in text and "328" in text and "31.65" in text
    # Verify the expected behavior against the test assertion.
    assert "\n- " not in text
    # Verify the expected behavior against the test assertion.
    assert format_named_value("Total Sales Revenue", 112245.579999) == "112,245.58"


def test_deep_recommendation_evidence_preserved():
    # Verify that deep recommendation evidence preserved behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    from agent.result_formatter import structured_evidence_paragraphs

    answer = structured_evidence_paragraphs(
        {
            "Recommendations": [
                {
                    "Strategy": "Improve service",
                    "Evidence": [{"Team": "North", "Record Count": 123}],
                }
            ]
        }
    )
    # Verify the expected behavior against the test assertion.
    assert "123" in answer
    # Verify the expected behavior against the test assertion.
    assert "North" in answer
    # Verify the expected behavior against the test assertion.
    assert "omitted" not in answer


def test_compound_deliverables():
    # Verify that compound deliverables behaves as expected under the supplied
    # test conditions and preserves the required application behavior.
    from agent.response_completion import requested_deliverables

    # Verify the expected behavior against the test assertion.
    assert requested_deliverables(
        "Identify the busiest hours and recommend staffing adjustments. Explain limitations."
    ) == ("interpretation", "recommendations", "limitations", "comparison")
    # Verify the expected behavior against the test assertion.
    assert requested_deliverables("Calculate total revenue.") == ()


def test_partial_evidence_preserves_results_without_inventing_currency():
    # Verify that partial evidence preserves results without inventing currency
    # behaves as expected under the supplied test conditions and preserves the
    # required application behavior.
    from agent.response_completion import evidence_fallback

    table = [
        {"Department": "Ops", "Total Revenue": 200},
        {"Department": "Sales", "Total Revenue": 100},
    ]
    answer = evidence_fallback(
        "Compare and explain implications.", table, "Calculated results."
    )
    # Verify the expected behavior against the test assertion.
    assert "Calculated results." in answer
    # Verify the expected behavior against the test assertion.
    assert "Ops has the highest" in answer
    # Verify the expected behavior against the test assertion.
    assert "200.00" in answer and "$" not in answer
    # Verify the expected behavior against the test assertion.
    assert "Partial analysis" in answer


def test_partial_evidence_without_table():
    # Verify that partial evidence without table behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.response_completion import evidence_fallback

    # Verify the expected behavior against the test assertion.
    assert "Partial analysis" in evidence_fallback(
        "Recommend actions.", None, "Evidence"
    )
    # Verify the expected behavior against the test assertion.
    assert evidence_fallback("Calculate total.", None, "Evidence") == "Evidence"


def test_compound_report_cross_domain():
    # Verify that compound report cross domain behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.evidence_report import try_evidence_report

    df = pd.DataFrame(
        {
            "Product": ["A", "A", "B", "B", "B", "C"],
            "Revenue_EUR": [20, 20, 10, 10, 10, 5],
            "Hour": [9, 10, 9, 10, 11, 11],
            "Daypart": [
                "Morning",
                "Morning",
                "Afternoon",
                "Afternoon",
                "Night",
                "Night",
            ],
        }
    )
    answer = try_evidence_report(
        df,
        "Prepare an executive summary with five important findings, three actionable recommendations, and the main limitations of the analysis.",
    )["answer"]
    # Verify the expected behavior against the test assertion.
    assert (
        "Five findings" in answer
        and "Recommendations" in answer
        and "Limitations" in answer
    )
    # Verify the expected behavior against the test assertion.
    assert "€75.00" in answer and "93.33%" in answer
    # Verify the expected behavior against the test assertion.
    assert "09:00" in answer and "11:00" in answer
    # Verify the expected behavior against the test assertion.
    assert (
        try_evidence_report(
            df.assign(Sales=1),
            "Prepare an executive summary with five important findings, three actionable recommendations, and the main limitations of the analysis.",
        )
        is None
    )


def test_compound_monthly_partial_boundary():
    # Verify that compound monthly partial boundary behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.evidence_report import try_evidence_report

    df = pd.DataFrame({"Date": ["2024-12-01", "2025-01-15"], "Revenue": [100, 150]})
    result = try_evidence_report(
        df,
        "Analyze monthly sales revenue trends in chronological order, separating months from different years. Explain the major changes.",
    )
    # Verify the expected behavior against the test assertion.
    assert "boundary month is partial" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert result["table"][1]["MoM Change %"] == 50
    # Verify the expected behavior against the test assertion.
    assert result["table"][0]["MoM Change %"] is None
    # Verify the expected behavior against the test assertion.
    assert "$" not in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "currency unspecified" in str(result["table"])


def test_compound_pricing_preserves_unavailable_research(monkeypatch):
    # Verify that compound pricing preserves unavailable research behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    from agent.evidence_report import try_evidence_report

    monkeypatch.setattr(
        "agent.research.economic_context", lambda q: "External evidence unavailable."
    )
    result = try_evidence_report(
        pd.DataFrame({"Revenue": [100, 200]}),
        "Recommend pricing strategies using this dataset and the latest available inflation and GDP growth data for the United States. Explain how the external evidence relates to your recommendations.",
    )
    # Verify the expected behavior against the test assertion.
    assert "300.00" in result["answer"] and "150.00" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "External evidence unavailable." in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert result["error"] is None


def test_compound_staffing_requires_valid_hours():
    # Verify that compound staffing requires valid hours behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    from agent.evidence_report import try_evidence_report

    q = "Identify the three busiest hours of the day based on sales record counts and recommend staffing adjustments."
    df = pd.DataFrame({"Revenue": [10, 20, 30, 40], "Hour": [9, 9, 10, 11]})
    # Verify the expected behavior against the test assertion.
    assert "100.00%" in try_evidence_report(df, q)["answer"]
    # Verify the expected behavior against the test assertion.
    assert try_evidence_report(df.assign(Hour=[9, 9, 10, 25]), q) is None


def test_compound_report_runner_without_model(tmp_path, monkeypatch):
    # Verify that compound report runner without model behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    from agent.agent_runner import run_analysis

    path = tmp_path / "sales.csv"
    pd.DataFrame({"Revenue": [100, 200], "Date": ["2024-12-01", "2025-01-15"]}).to_csv(
        path, index=False
    )

    def unexpected(*args, **kwargs):
        # produce the result required by the calling code.
        raise AssertionError("Model route must not run for supported report")

    monkeypatch.setattr("agent.agent_runner.run_agent", unexpected)
    result = run_analysis(
        str(path),
        "Analyze monthly sales revenue trends in chronological order, separating months from different years. Explain the major changes.",
        explain=True,
    )
    # Verify the expected behavior against the test assertion.
    assert result["error"] is None and "boundary month is partial" in result["answer"]


def test_paraphrased_monthly_report():
    # Verify that paraphrased monthly report behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.evidence_report import try_evidence_report

    df = pd.DataFrame({"Date": ["2024-12-01", "2025-01-15"], "Revenue": [100, 150]})
    result = try_evidence_report(
        df,
        "Show monthly revenue over time, identify the largest increases and decreases, and flag any incomplete reporting periods.",
    )
    # Verify the expected behavior against the test assertion.
    assert result["table"][1]["MoM Change %"] == 50
    # Verify the expected behavior against the test assertion.
    assert "partial" in result["answer"]


def test_fallback_ignores_technical_index():
    # Verify that fallback ignores technical index behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.response_completion import evidence_fallback

    answer = evidence_fallback(
        "Explain differences",
        [
            {"Group": "A", "index": 0, "Revenue": 5},
            {"Group": "B", "index": 1, "Revenue": 10},
        ],
        "Results",
    )
    # Verify the expected behavior against the test assertion.
    assert "observed index" not in answer
    # Verify the expected behavior against the test assertion.
    assert "observed revenue" in answer


def test_verified_rating_counts():
    # Verify that verified rating counts behaves as expected under the supplied
    # test conditions and preserves the required application behavior.
    from agent.verified_analysis import try_verified_analysis

    result = try_verified_analysis(
        pd.DataFrame(
            {"rating": ["4.0", "5.0", "|"], "rating_count": ["1,000", "2,000", None]}
        ),
        "Evaluate customer satisfaction using ratings and rating counts. Identify important findings and limitations.",
    )
    # Verify the expected behavior against the test assertion.
    assert "3,000" in result["answer"] and "4.67" in result["answer"]


def test_verified_numeric_rejects_malformed_grouping():
    # Verify that verified numeric rejects malformed grouping behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    from agent.verified_analysis import normalized_numeric

    # Verify the expected behavior against the test assertion.
    assert normalized_numeric(pd.Series(["1,23", "1,234", "12%"])).isna().tolist() == [
        True,
        False,
        True,
    ]


def test_verified_multiple_correlations():
    # Verify that verified multiple correlations behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.verified_analysis import try_verified_analysis

    result = try_verified_analysis(
        pd.DataFrame({"Discount_Pct": [1, 2, 3], "Net_Profit_USD": [3, 2, 1]}),
        "Calculate Pearson and Spearman correlations between Discount_Pct and Net_Profit_USD. Explain what the results mean for discount strategy.",
    )
    # Verify the expected behavior against the test assertion.
    assert result["answer"].count("-1.0000") == 2


def test_compound_rating_count_normalization():
    # Verify that compound rating count normalization behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    import pandas as pd
    from agent.compound_analysis import try_compound_analysis

    df = pd.DataFrame({"rating_count": ["1,234", "2", None, "1,2", "3.5"]})
    result = try_compound_analysis(
        df,
        "Calculate the total, mean, and median rating count. Report how many records contain valid, missing, or invalid rating counts.",
    )
    # Verify the expected behavior against the test assertion.
    assert "1,236" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "Valid records: 2; missing: 1; invalid: 2" in result["answer"]


def test_compound_parser_rejects_mixed_percent_units():
    # Verify that compound parser rejects mixed percent units behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    import pandas as pd
    from agent.compound_analysis import parse_numbers

    # Verify the expected behavior against the test assertion.
    assert parse_numbers(pd.Series(["10%", "0.2"]), percent=True).isna().all()


def test_compound_indian_grouping():
    # Verify that compound indian grouping behaves as expected under the supplied
    # test conditions and preserves the required application behavior.
    import pandas as pd
    from agent.compound_analysis import parse_numbers

    values = parse_numbers(pd.Series(["1,28,311", "1,234", "1,2"]))
    # Verify the expected behavior against the test assertion.
    assert values.iloc[0] == 128311
    # Verify the expected behavior against the test assertion.
    assert values.iloc[1] == 1234
    # Verify the expected behavior against the test assertion.
    assert pd.isna(values.iloc[2])


def test_compound_financial_summary_no_false_winners():
    # Verify that compound financial summary no false winners behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    import pandas as pd
    from agent.compound_analysis import try_compound_analysis

    df = pd.DataFrame(
        {"Revenue_USD": [100, 200], "Net_Profit_USD": [20, 40], "Discount_Pct": [5, 15]}
    )
    result = try_compound_analysis(
        df,
        "Summarize the company's financial performance with five numerical findings, three recommendations, and the limitations of the available data.",
    )
    # Verify the expected behavior against the test assertion.
    assert "20.00%" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "10.00%" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "best" not in result["answer"].lower()


def test_reusable_correlation_unfamiliar_columns():
    # Verify that reusable correlation unfamiliar columns behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    from agent.analytical_tasks import try_analytical_tasks

    df = pd.DataFrame({"Hours": [1, 2, 3], "Output": [3, 2, 1]})
    result = try_analytical_tasks(
        df,
        "Compute Spearman and Pearson correlations between Hours and Output. Interpret the results.",
    )
    # Verify the expected behavior against the test assertion.
    assert result["answer"].count("-1.0000") == 2
    # Verify the expected behavior against the test assertion.
    assert "negative" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert (
        try_analytical_tasks(
            df,
            "Compute Pearson and Spearman correlations between Hours and Output for 2025",
        )
        is None
    )


def test_reusable_contribution_ties_and_margin():
    # Verify that reusable contribution ties and margin behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    from agent.analytical_tasks import try_analytical_tasks

    df = pd.DataFrame(
        {
            "Product Type": ["A", "B", "C"],
            "Revenue_USD": [100, 100, 50],
            "Net_Profit_USD": [20, 20, 10],
        }
    )
    result = try_analytical_tasks(
        df,
        "Identify the highest-revenue product category, calculate its contribution to overall revenue, compare its profitability with the other categories, and recommend an appropriate business action.",
    )
    # Verify the expected behavior against the test assertion.
    assert "80.00%" in result["answer"] and "same margin" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "tied" in result["answer"]


def test_reusable_contribution_unknown_currency():
    # Verify that reusable contribution unknown currency behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    from agent.analytical_tasks import try_analytical_tasks

    df = pd.DataFrame({"Product": ["A", "B", "C"], "Revenue": [50, 30, 20]})
    result = try_analytical_tasks(
        df,
        "Identify the two products contributing the most revenue, calculate their combined revenue share, and explain whether management should prioritize them over other beverages.",
    )
    # Verify the expected behavior against the test assertion.
    assert "80.00%" in result["answer"] and "Currency unspecified" in result["answer"]


def test_bounded_answer_preserves_sentence():
    # Verify that bounded answer preserves sentence behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.response_completion import bounded_answer

    # Verify the expected behavior against the test assertion.
    assert (
        bounded_answer("A complete sentence. Another unfinished sentence", 30)
        == "A complete sentence.\n...[answer truncated]"
    )


def test_multi_statistics_pipeline():
    # Verify that multi statistics pipeline behaves as expected under the supplied
    # test conditions and preserves the required application behavior.
    from agent.task_pipeline import try_task_pipeline

    df = pd.DataFrame({"Spend_USD": ["1,000", "2,000", None]})
    result = try_task_pipeline(
        df, "Calculate total, mean, and missing count of column Spend_USD."
    )
    # Verify the expected behavior against the test assertion.
    assert "3,000.00" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "1,500.00" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "**Missing Count:** 1" in result["answer"]


def test_multi_statistics_scope_and_invalid_values():
    # Verify that multi statistics scope and invalid values behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    from agent.task_pipeline import try_task_pipeline

    df = pd.DataFrame({"Score": ["1", "1,2"]})
    # Verify the expected behavior against the test assertion.
    assert try_task_pipeline(df, "Calculate sum and mean of column Score") is None
    # Verify the expected behavior against the test assertion.
    assert try_task_pipeline(df, "Calculate mean and forecast of column Score") is None
    # Verify the expected behavior against the test assertion.
    assert (
        try_task_pipeline(df, "Calculate mean and median of column Score for 2025")
        is None
    )


def test_multi_statistics_percent_guard():
    # Verify that multi statistics percent guard behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.task_pipeline import try_task_pipeline

    df = pd.DataFrame({"Discount_Pct": ["10%", "20%"]})
    # Verify the expected behavior against the test assertion.
    assert (
        try_task_pipeline(df, "Calculate sum and mean of column Discount_Pct") is None
    )
    # Verify the expected behavior against the test assertion.
    assert (
        "15.00%"
        in try_task_pipeline(df, "Calculate mean and median of column Discount_Pct")[
            "answer"
        ]
    )


@pytest.mark.parametrize(
    "question, data, expected",
    [
        (
            "Calculate Pearson and Spearman correlations between discount percentage and product rating. Interpret the relationships and recommend actions.",
            {"discount_percentage": ["10%", "20%", "30%"], "rating": [5, 4, 3]},
            "negative",
        ),
        (
            "Calculate Pearson and Spearman correlations between Discount_Pct and Net_Profit_USD. Explain the business implications.",
            {"Discount_Pct": [10, 20, 30], "Net_Profit_USD": [1, 2, 3]},
            "positive",
        ),
        (
            "Evaluate customer satisfaction using average ratings, rating counts, and rating-count-weighted average ratings. Explain the limitations.",
            {"rating": ["4", "|", "5"], "rating_count": ["1,23,456", "992", "2"]},
            "124,450",
        ),
        (
            "Produce an executive summary with five key financial metrics, three important findings, three actionable recommendations, and relevant limitations.",
            {
                "Revenue_USD": [100, 200],
                "Net_Profit_USD": [20, 40],
                "Discount_Pct": [5, 15],
            },
            "Five financial metrics",
        ),
        (
            "Which regions generate the most revenue, and which have the highest profit margins? Explain any ties and recommend resource allocation.",
            {
                "Region": ["A", "B"],
                "Revenue_USD": [100, 100],
                "Net_Profit_USD": [20, 20],
            },
            "A, B",
        ),
        (
            "Compare weekday and weekend revenue, average daily revenue, average revenue per record, and record counts. Explain the differences and recommend operational improvements.",
            {"Date": ["2024-01-01", "2024-01-06"], "Revenue": [100, 200]},
            "Records per observed day",
        ),
        (
            "Calculate the combined revenue contribution of the two highest-revenue beverages, compare them with the remaining beverages, and recommend business actions.",
            {
                "coffee_name": ["A", "B", "C"],
                "money": [100, 200, 50],
                "cash_type": ["cash"] * 3,
            },
            "85.71%",
        ),
        (
            "Compare average discount percentage, average rating, and record count across main product categories. Identify the strongest and weakest categories and recommend actions.",
            {
                "category": ["A|x", "A|y", "B|z"],
                "discount_percentage": ["10%", "20%", "30%"],
                "rating": [4, 5, 3],
            },
            "Main category comparison",
        ),
    ],
)
def test_live_question_dispatch(tmp_path, monkeypatch, question, data, expected):
    # Verify that live question dispatch behaves as expected under the supplied
    # test conditions and preserves the required application behavior.
    from agent.agent_runner import run_analysis

    path = tmp_path / "input.csv"
    pd.DataFrame(data).to_csv(path, index=False)

    def unexpected(*args, **kwargs):
        # produce the result required by the calling code.
        raise AssertionError("Unexpected model fallback")

    monkeypatch.setattr("agent.agent_runner.run_agent", unexpected)
    result = run_analysis(str(path), question, explain=True)
    # Verify the expected behavior against the test assertion.
    assert result["error"] is None
    # Verify the expected behavior against the test assertion.
    assert expected in result["answer"]


def test_us_inflation_context_alias(monkeypatch):
    # Verify that us inflation context alias behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent import research

    monkeypatch.setattr(
        research, "fetch_indicator", lambda country, indicator: (2024, 2.5)
    )
    # Verify the expected behavior against the test assertion.
    assert "2.50%" in research.economic_context("Research US inflation")


def test_financial_research_dispatch(tmp_path, monkeypatch):
    # Verify that financial research dispatch behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.agent_runner import run_analysis

    path = tmp_path / "financial.csv"
    pd.DataFrame({"Revenue_USD": [100, 200], "Net_Profit_USD": [20, 40]}).to_csv(
        path, index=False
    )
    monkeypatch.setattr(
        research, "fetch_indicator", lambda country, indicator: (2024, 2.5)
    )
    result = run_analysis(
        str(path),
        "Calculate total revenue, total net profit, and net profit margin. Research US inflation and explain how it should inform business planning.",
    )
    # Verify the expected behavior against the test assertion.
    assert "20.00%" in result["answer"] and "2.50%" in result["answer"]


def test_executive_dimension_findings():
    # Verify that executive dimension findings behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.compound_analysis import try_compound_analysis

    df = pd.DataFrame(
        {
            "Revenue_USD": [100, 200, 200, 100],
            "Net_Profit_USD": [20, 40, 40, 20],
            "Discount_Pct": [5, 15, 5, 15],
            "Department": ["A", "B", "B", "A"],
            "Region": ["East", "East", "West", "West"],
        }
    )
    answer = try_compound_analysis(
        df,
        "Produce an executive summary with five key financial metrics, three important findings, three actionable recommendations, and relevant limitations.",
    )["answer"]
    # Verify the expected behavior against the test assertion.
    assert "Revenue leaders by Department: B" in answer
    # Verify the expected behavior against the test assertion.
    assert "same aggregate margin" in answer
    # Verify the expected behavior against the test assertion.
    assert "tie in revenue" in answer


def test_formatted_financial_comparison_accounting_negative():
    # Verify that formatted financial comparison accounting negative behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    from agent.comparison_reports import try_financial_comparison

    df = pd.DataFrame(
        {
            "Revenue_USD": ["$1,000.00", "$500.00"],
            "Net_Profit_USD": ["$200.00", "($50.00)"],
        }
    )
    result = try_financial_comparison(
        df,
        "Calculate total revenue, total profit and profit margin using formatted values.",
    )
    # Verify the expected behavior against the test assertion.
    assert "$150.00" in result["answer"] and "10.00%" in result["answer"]


def test_mixed_currency_comparison_no_conversion():
    # Verify that mixed currency comparison no conversion behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    from agent.comparison_reports import try_financial_comparison

    df = pd.DataFrame({"Revenue": ["EUR 100", "USD 200"], "Region": ["A", "B"]})
    result = try_financial_comparison(
        df, "Can monetary values be combined across groups?"
    )
    # Verify the expected behavior against the test assertion.
    assert "€100.00" in result["answer"] and "$200.00" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert result["table"] is None


def test_exploratory_aggregate_margin():
    # Verify that exploratory aggregate margin behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.comparison_reports import try_financial_comparison

    df = pd.DataFrame(
        {
            "Merchandise_Family": ["A", "A", "B"],
            "Billed_Value_USD": [100, 900, 100],
            "Direct_Expenditure_USD": [0, 900, 50],
            "Items_Dispatched": [1, 9, 1],
        }
    )
    result = try_financial_comparison(
        df,
        "Examine business measures and performance indicators across groups and suggest actions.",
    )
    # Verify the expected behavior against the test assertion.
    assert result["table"][0]["Profit Margin %"] == 10
    # Verify the expected behavior against the test assertion.
    assert result["table"][0]["Cost per Item USD"] == 90


def test_semantic_correlation_request():
    # Verify that semantic correlation request behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.analytical_tasks import try_analytical_tasks

    df = pd.DataFrame(
        {"discount_percentage": ["10%", "20%", "30%"], "rating": [5, 4, 3]}
    )
    result = try_analytical_tasks(
        df, "Do discounts improve ratings? Calculate linear and rank correlations."
    )
    # Verify the expected behavior against the test assertion.
    assert "-1.0000" in result["answer"]


def test_mixed_discount_units_comparison_guard():
    # Verify that mixed discount units comparison guard behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    from agent.comparison_reports import try_financial_comparison

    df = pd.DataFrame({"Discount": [0.15, 20]})
    # Verify the expected behavior against the test assertion.
    assert (
        "ambiguous"
        in try_financial_comparison(df, "Calculate average discount and check units.")[
            "answer"
        ]
    )


def test_equal_margin_actions_do_not_invent_weaker_group():
    # Verify that equal margin actions do not invent weaker group behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    from agent.comparison_reports import try_financial_comparison

    df = pd.DataFrame(
        {
            "Product_Type": ["A", "B"],
            "Revenue_USD": [100, 200],
            "Net_Profit_USD": [20, 40],
            "Discount_Pct": [5, 10],
        }
    )
    result = try_financial_comparison(
        df,
        "Compare categories by revenue contribution profit margin discount and investment.",
    )
    # Verify the expected behavior against the test assertion.
    assert "All groups tie" in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "lower-margin groups" not in result["answer"]
    # Verify the expected behavior against the test assertion.
    assert "Product Type" in result["table"][0]


def test_revenue_quality_distinguishes_missing_and_invalid():
    # Verify that revenue quality distinguishes missing and invalid behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    from agent.verified_analysis import try_verified_analysis

    df = pd.DataFrame({"Revenue_USD": ["5000", "unknown", "3000", None, "2000", "inf"]})
    answer = try_verified_analysis(
        df,
        "Calculate total revenue and report valid, missing and invalid observations.",
    )["answer"]
    # Verify the expected behavior against the test assertion.
    assert "$10,000.00" in answer
    # Verify the expected behavior against the test assertion.
    assert "**Valid observations:** 3" in answer
    # Verify the expected behavior against the test assertion.
    assert "**Missing observations:** 1" in answer
    # Verify the expected behavior against the test assertion.
    assert "**Invalid observations:** 2" in answer


def test_revenue_quality_refuses_ambiguous_units_and_scope():
    # Verify that revenue quality refuses ambiguous units and scope behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    from agent.verified_analysis import try_verified_analysis

    q = "Calculate total revenue and report valid, missing and invalid observations."
    df = pd.DataFrame({"Revenue_USD": ["100", " "], "Sales": [20, 30]})
    # Verify the expected behavior against the test assertion.
    assert "unique revenue" in try_verified_analysis(df, q)["answer"]
    df = df.drop(columns="Sales")
    # Verify the expected behavior against the test assertion.
    assert "**Missing observations:** 1" in try_verified_analysis(df, q)["answer"]
    # Verify the expected behavior against the test assertion.
    assert try_verified_analysis(df, q + " Only for 2025") is None
    # Verify the expected behavior against the test assertion.
    assert (
        "unit markers"
        in try_verified_analysis(pd.DataFrame({"Revenue": ["USD 100", "EUR 200"]}), q)[
            "answer"
        ]
    )


def test_regression_capture_preserves_failure(tmp_path, monkeypatch):
    # Verify that regression capture preserves failure behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    from benchmarks import run_live_benchmark as benchmark
    import sys
    import subprocess

    original = subprocess.Popen
    monkeypatch.setattr(benchmark, "redact", lambda line: line)
    monkeypatch.setattr(
        benchmark.subprocess,
        "Popen",
        lambda args, **kwargs: original(
            [sys.executable, "-c", "print('1 failed, 2 passed'); raise SystemExit(1)"],
            **kwargs
        ),
    )
    path = tmp_path / "regression_results.txt"
    # Verify the expected behavior against the test assertion.
    assert benchmark.run_regression(path) == 1
    # Verify the expected behavior against the test assertion.
    assert "1 failed, 2 passed" in path.read_text()
    # Verify the expected behavior against the test assertion.
    assert "Pytest exit code: 1" in path.read_text()


def test_revenue_quality_pipeline_without_fallback(tmp_path):
    # Verify that revenue quality pipeline without fallback behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    from agent.agent_runner import run_analysis

    path = tmp_path / "quality.csv"
    pd.DataFrame(
        {"Revenue_USD": ["5000", "unknown", "3000", None, "2000", "inf"]}
    ).to_csv(path, index=False)
    answer = run_analysis(
        str(path),
        "Calculate total revenue and report valid, missing and invalid observations.",
    )["answer"]
    # Verify the expected behavior against the test assertion.
    assert "**Invalid observations:** 2" in answer


def test_inflation_budget_sensitivity(monkeypatch):
    # Verify that inflation budget sensitivity behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.comparison_reports import try_comparison_reports

    monkeypatch.setattr(
        research, "economic_context", lambda q: "External context unavailable"
    )
    df = pd.DataFrame({"Revenue_USD": [1000], "Net_Profit_USD": [200]})
    answer = try_comparison_reports(
        df,
        "Assess our financial performance and incorporate US inflation and its implications for budgeting and pricing decisions.",
    )["answer"]
    # Verify the expected behavior against the test assertion.
    assert "$176.00" in answer and "17.60%" in answer and "2.40%" in answer


def test_mixed_currency_quantity_comparison():
    # Verify that mixed currency quantity comparison behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    from agent.comparison_reports import try_financial_comparison

    df = pd.DataFrame(
        {
            "Region": ["A", "A", "B"],
            "Revenue": ["USD 100", "USD 200", "EUR 50"],
            "Quantity": [2, 3, 4],
        }
    )
    answer = try_financial_comparison(
        df,
        "Calculate total revenue and compare financial performance across the available groups. Explain whether the monetary values can legitimately be combined.",
    )["answer"]
    # Verify the expected behavior against the test assertion.
    assert "A: 5.00" in answer and "B: 4.00" in answer
    # Verify the expected behavior against the test assertion.
    assert "cannot be combined" in answer


def test_live_benchmark_preserves_baseline_and_followup():
    # Verify that live benchmark preserves baseline and followup behaves as
    # expected under the supplied test conditions and preserves the required
    # application behavior.
    from benchmarks.run_live_benchmark import CASES, EXTRA_CASES

    # Verify the expected behavior against the test assertion.
    assert sum(map(len, CASES.values())) == 12
    # Verify the expected behavior against the test assertion.
    assert list(EXTRA_CASES)[:3] == [
        "invalid_numeric_values",
        "ambiguous_dates",
        "conflicting_dates",
    ]
    # Verify the expected behavior against the test assertion.
    assert sum(map(len, EXTRA_CASES.values())) == 13
    assert len(EXTRA_CASES["conversation_unfamiliar"]) == 4
    # Verify the expected behavior against the test assertion.
    assert len(EXTRA_CASES["marketing"]) == 2


def test_regression_stream_preserves_nonzero_exit(tmp_path, monkeypatch, capsys):
    # Verify that regression stream preserves nonzero exit behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    from benchmarks import run_live_benchmark as runner

    class Process:
        from io import StringIO

        stdout = StringIO("progress 50%\n1 failed\n")

        def __enter__(self):
            # to produce the result required by the calling code.
            # Return self.
            return self

        def __exit__(self, *args):
            # to produce the result required by the calling code.
            pass

        def wait(self):
            # to produce the result required by the calling code.
            # Return 1.
            return 1

    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(runner, "redact", lambda value: value)
    path = tmp_path / "regression_results.txt"
    # Verify the expected behavior against the test assertion.
    assert runner.run_regression(path) == 1
    # Verify the expected behavior against the test assertion.
    assert "progress 50%" in capsys.readouterr().out
    # Verify the expected behavior against the test assertion.
    assert "Pytest exit code: 1" in path.read_text()


def test_regression_dots_stream_before_newline(tmp_path, monkeypatch, capsys):
    # Verify that regression dots stream before newline behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    from benchmarks import run_live_benchmark as runner
    from io import StringIO

    class Stream(StringIO):
        def read(self, n):
            # to produce the result required by the calling code.
            if self.tell() == 1:
                # Verify the expected behavior against the test
                # assertion.
                assert capsys.readouterr().out.endswith(".")
                # Verify the expected behavior against the test
                # assertion.
                assert path.read_text() == "."
            # Return super().read(n).
            return super().read(n)

    class Process:
        stdout = Stream(".. [100%]\n1 passed\n")

        def __enter__(self):
            # to produce the result required by the calling code.
            # Return self.
            return self

        def __exit__(self, *args):
            # to produce the result required by the calling code.
            pass

        def wait(self):
            # to produce the result required by the calling code.
            # Return 0.
            return 0

    path = tmp_path / "regression_results.txt"
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(runner, "redact", lambda value: value)
    # Verify the expected behavior against the test assertion.
    assert runner.run_regression(path) == 0
    # Verify the expected behavior against the test assertion.
    assert ".. [100%]" in path.read_text()
