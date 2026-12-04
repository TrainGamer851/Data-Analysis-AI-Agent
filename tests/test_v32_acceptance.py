import pandas as pd

from benchmarks.answer_validation import validate_answer
from benchmarks.retail_acceptance import RETAIL_QUESTIONS, retail_expected


def test_amazon_correlation(tmp_path):
    path = tmp_path / "amazon.csv"
    pd.DataFrame(
        {
            "discount_percentage": ["10%", "20%", "30%", "40%"],
            "rating": ["4", "3", "2", "bad"],
        }
    ).to_csv(path, index=False)
    answer = "Pearson -1.0000\nSpearman -1.0000\nValid paired records: 3; excluded: 1"
    assert (
        validate_answer("amazon", "Does offering", path, answer)["status"] == "passed"
    )
    assert (
        validate_answer(
            "amazon", "Does offering", path, answer.replace("-1.0000", "0.0000")
        )["status"]
        == "failed"
    )


def test_retail_filters(tmp_path):
    path = tmp_path / "retail.csv"
    pd.DataFrame(
        {
            "Quantity": [2, -1, 3, 4],
            "UnitPrice": [10, 10, 10, 10],
            "Country": ["United Kingdom", "United Kingdom", "France", "United Kingdom"],
            "InvoiceDate": [
                "01-12-2010 08:00",
                "02-12-2010 08:00",
                "03-12-2010 08:00",
                "01-01-2011 08:00",
            ],
            "InvoiceNo": ["1", "C2", "3", "4"],
            "CustomerID": [1, None, 3, 4],
        }
    ).to_csv(path, index=False)
    for question, expected in zip(
        RETAIL_QUESTIONS[:5], ["80.00", "50.00", "10.00", "20.00", "1"]
    ):
        assert retail_expected(path, question) == [expected]
        assert (
            validate_answer("online_retail", question, path, expected)["status"]
            == "passed"
        )
        assert (
            validate_answer("online_retail", question, path, "999.99")["status"]
            == "failed"
        )


def test_coffee_daily(tmp_path):
    path = tmp_path / "coffee.csv"
    pd.DataFrame({"Date": ["2024-03-01", "2024-03-02"], "money": [10, 20]}).to_csv(
        path, index=False
    )
    answer = "Weekday | 10.00 | 1 | 1 | 10.00 | 10.00 | 1.00\nWeekend | 20.00 | 1 | 1 | 20.00 | 20.00 | 1.00"
    assert validate_answer("coffee", "Are weekdays", path, answer)["status"] == "passed"
    assert (
        validate_answer(
            "coffee", "Are weekdays", path, answer.replace("20.00", "30.00")
        )["status"]
        == "failed"
    )
