import pandas as pd

from agent.contextual_metrics import try_contextual_analysis
from benchmarks.answer_validation import validate_answer


def test_long_context_and_combined_scope():
    df = pd.DataFrame(
        {
            "Team": ["A", "B", "A", "B"],
            "Market": ["US", "US", "EU", "US"],
            "Day": ["2024-01-01", "2024-01-31", "2024-01-15", "2024-02-01"],
            "Amount": [10, 20, 90, 100],
            "Cost": [3, 4, 50, 80],
        }
    )
    questions = [
        "Calculate total of column Amount by column Team where column Market equals US and column Day between 2024-01-01 and 2024-01-31",
        "Which group is highest?",
        "What is its share?",
        "Now show total of column Cost instead.",
        "Which group is highest?",
    ]
    history = []
    for question in questions:
        result = try_contextual_analysis(df, question, history)
        assert result is not None
        assert "Clarification needed" not in result["answer"]
        history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": result["answer"]},
            ]
        )
    result = try_contextual_analysis(df, "What is its share?", history)
    assert "57.14%" in result["answer"]
    assert "**B**" in result["answer"]


def test_fixture_validation_rejects_swapped_values(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame(
        {"Merchandise_Family": ["A", "B"], "Billed_Value_USD": [10, 20]}
    ).to_csv(path, index=False)
    question = "Show total of column Billed_Value_USD by column Merchandise_Family."
    assert (
        validate_answer(
            "conversation_unfamiliar", question, path, "| A | $10.00 |\n| B | $20.00 |"
        )["status"]
        == "passed"
    )
    assert (
        validate_answer(
            "conversation_unfamiliar", question, path, "| A | $20.00 |\n| B | $10.00 |"
        )["status"]
        == "failed"
    )
