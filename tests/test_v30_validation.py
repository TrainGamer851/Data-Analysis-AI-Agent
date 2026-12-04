import pandas as pd

from benchmarks.answer_validation import validate_answer


def test_formatted_financial_validation(tmp_path):
    path = tmp_path / "financial.csv"
    pd.DataFrame(
        {
            "Revenue_USD": ["$1,000.00", "$500.00"],
            "Net_Profit_USD": ["$400.00", "($100.00)"],
        }
    ).to_csv(path, index=False)
    correct = "Revenue $1,500.00. Profit $300.00. Margin 20.00%."
    assert (
        validate_answer("formatted_financials", "Calculate", path, correct)["status"]
        == "passed"
    )
    assert (
        validate_answer(
            "formatted_financials",
            "Calculate",
            path,
            correct.replace("20.00%", "21.00%"),
        )["status"]
        == "failed"
    )


def test_invalid_numeric_counts(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"Revenue_USD": ["100", "inf", None, "bad"]}).to_csv(path, index=False)
    answer = "$100.00\nValid observations: 1\nMissing observations: 1\nInvalid observations: 2"
    assert (
        validate_answer("invalid_numeric_values", "Calculate", path, answer)["status"]
        == "passed"
    )
    assert (
        validate_answer(
            "invalid_numeric_values",
            "Calculate",
            path,
            answer.replace("Invalid observations: 2", "Invalid observations: 20"),
        )["status"]
        == "failed"
    )
