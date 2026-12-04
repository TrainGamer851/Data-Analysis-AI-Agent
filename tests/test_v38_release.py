from benchmarks.answer_validation import matches_exact_number, validate_answer


def test_numeric_equivalence():
    assert matches_exact_number("Total: 300.00", "300")
    assert matches_exact_number("Total: 300", "300.00")
    assert not matches_exact_number("Total: 300.01", "300")
    assert not matches_exact_number("Total: 3,000", "300")
    assert not matches_exact_number("Total: -300", "300")


def test_inventory_validator_preserves_fractional_amount(tmp_path):
    path = tmp_path / "inventory.csv"
    path.write_text("Stock_On_Hand,Unit_Cost\n2,150.25\n")
    assert (
        validate_answer("inventory", "Calculate total inventory value", path, "300.50")[
            "status"
        ]
        == "passed"
    )
    assert (
        validate_answer("inventory", "Calculate total inventory value", path, "300")[
            "status"
        ]
        == "failed"
    )


def test_standalone_revenue_rankings():
    import pandas as pd
    from agent.derived_metrics import try_derived_metrics

    df = pd.DataFrame(
        {
            "Quantity": [2, -1, 4],
            "UnitPrice": [5, 5, 5],
            "StockCode": ["A", "A", "B"],
            "Country": ["UK", "UK", "France"],
        }
    )
    result = try_derived_metrics(
        df, "Which five products generated the highest revenue?"
    )
    assert result["table"] == [
        {"StockCode": "B", "Revenue": 20.0},
        {"StockCode": "A", "Revenue": 5.0},
    ]
    result = try_derived_metrics(
        df, "Create a bar chart of the top 10 countries by revenue, excluding UK."
    )
    assert result["table"] == [{"Country": "France", "Revenue": 20.0}]
    assert (
        try_derived_metrics(
            df.assign(Revenue=1), "Which five products generated the highest revenue?"
        )
        is None
    )
