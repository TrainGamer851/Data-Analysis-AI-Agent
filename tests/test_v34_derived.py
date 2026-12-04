import pandas as pd

from agent.derived_metrics import try_derived_metrics
from benchmarks.retail_acceptance import RETAIL_QUESTIONS


def test_retail_filter_chain_and_reset():
    df = pd.DataFrame(
        {
            "Quantity": [2, -1, 3, 4],
            "UnitPrice": [5, 5, 5, 5],
            "Country": ["United Kingdom", "United Kingdom", "United Kingdom", "France"],
            "InvoiceDate": [
                "01-12-2010 10:00",
                "02-12-2010 10:00",
                "01-01-2011 10:00",
                "01-12-2010 10:00",
            ],
            "InvoiceNo": ["1", "C2", "3", "4"],
            "CustomerID": [1, None, 2, 3],
        }
    )
    history = []
    for question, expected in zip(
        RETAIL_QUESTIONS,
        ["40.00", "20.00", "5.00", "10.00", "**1**", "| France | 20.00 |"],
    ):
        result = try_derived_metrics(df, question, history)
        assert expected in result["answer"]
        history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": result["answer"]},
            ]
        )


def test_unsupported_formula_not_intercepted():
    df = pd.DataFrame({"Quantity": [2], "UnitPrice": [5]})
    assert (
        try_derived_metrics(
            df, "Calculate revenue as Quantity times UnitPrice for France"
        )
        is None
    )
