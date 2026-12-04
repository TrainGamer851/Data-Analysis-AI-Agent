import pandas as pd

import agent.agent_runner as runner


def test_large_csv_is_not_sampled(tmp_path):
    path = tmp_path / "large.csv"
    pd.DataFrame({"Quantity": [2] * 100_001, "UnitPrice": [3] * 100_001}).to_csv(
        path, index=False
    )
    assert runner.check_csv_file(str(path)) is None
    df = runner.load_csv(path)
    assert runner.check_dataframe(df) is None
    assert len(df) == 100_001
    assert (df.Quantity * df.UnitPrice).sum() == 600_006


def test_row_limit_rejects_instead_of_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "MAX_CSV_ROWS", 2)
    path = tmp_path / "large.csv"
    path.write_text("value\n1\n2\n3\n4\n")
    df = runner.load_csv(path)
    assert len(df) == 3
    assert "more than 2 rows" in runner.check_dataframe(df)


def test_memory_limit(monkeypatch):
    monkeypatch.setattr(runner, "MAX_CSV_MEMORY_MB", 1)
    df = pd.DataFrame({"text": ["a" * 2048] * 1000})
    assert "in-memory limit" in runner.check_dataframe(df)


def test_windows_encoded_csv(tmp_path):
    path = tmp_path / "encoded.csv"
    path.write_bytes("name,value\ncafé €,2\n".encode("cp1252"))
    assert runner.load_csv(path).iloc[0, 0] == "café €"
