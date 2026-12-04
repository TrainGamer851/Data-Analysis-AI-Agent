from pathlib import Path

import pandas as pd
import pytest

from app.app import (
    load_csv,
    load_csv_and_reset_chat,
    analyze_question,
    send_message,
)

# Locate the sample CSV relative to the project root.
# This works regardless of where pytest is launched.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_FILE = PROJECT_ROOT / "data" / "superstore_orders.csv"

# ---------------------------------------------------------
# Dataset loading tests
# ---------------------------------------------------------


# Verify that the sample Superstore dataset exists.
def test_csv_exists():
    assert CSV_FILE.exists(), f"CSV file not found at {CSV_FILE}"
    assert CSV_FILE.is_file()


# Verify successful CSV loading and dataset statistics.
def test_csv_loads():
    preview, status, rows, columns, csv_path = load_csv(str(CSV_FILE))

    assert isinstance(preview, pd.DataFrame)
    assert preview.shape == (100, 21)

    assert isinstance(csv_path, str)
    assert Path(csv_path) == CSV_FILE

    assert status == "CSV file loaded successfully!"
    assert rows == "10194"
    assert columns == "21"


# Verify that the dataset preview contains business metrics.
def test_csv_preview():
    preview, _, _, _, _ = load_csv(str(CSV_FILE))

    assert len(preview) == 100

    expected_columns = {
        "Sales",
        "Quantity",
        "Discount",
        "Profit",
        "Category",
    }

    assert expected_columns.issubset(set(preview.columns))


# Verify the UI handles a missing CSV upload gracefully.
def test_no_file_uploaded():
    preview, status, rows, columns, full_df = load_csv(None)

    assert preview.empty
    assert full_df is None
    assert status == "Please upload a CSV file first."
    assert rows == ""
    assert columns == ""


# Verify that an empty CSV is rejected gracefully.
def test_empty_csv(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("Sales,Profit\n", encoding="utf-8")

    preview, status, rows, columns, full_df = load_csv(str(csv_path))

    assert preview.empty
    assert full_df is None
    assert "empty" in status.lower()
    assert rows == ""
    assert columns == ""


# Verify that a nonexistent file produces an error message.
def test_invalid_csv_path():
    preview, status, rows, columns, full_df = load_csv(
        str(PROJECT_ROOT / "data" / "missing_file.csv")
    )

    assert preview.empty
    assert full_df is None
    assert "Error loading CSV:" in status
    assert rows == ""
    assert columns == ""


# ---------------------------------------------------------
# Business analysis interface tests
# ---------------------------------------------------------


# Verify that question without dataset.
def test_question_without_dataset():
    response = analyze_question(
        "What is the total sales?",
        None,
    )

    assert response == "Please upload a CSV file first."


# Verify that empty question.
def test_empty_question():
    response = analyze_question("", str(CSV_FILE))

    assert response == "Please enter a question about your dataset."


# Verify that analysis backend.
def test_analysis_backend(monkeypatch):
    # Return a controlled analysis result for the test.
    def fake_analysis(
        csv_path,
        question,
        explain=True,
        context=None,
    ):
        assert csv_path == str(CSV_FILE)
        assert question == "What is total sales?"
        assert explain is True

        return {
            "answer": "Total sales are $300.00.",
            "table": None,
            "error": None,
        }

    monkeypatch.setattr(
        "app.app.run_analysis",
        fake_analysis,
    )

    response = analyze_question(
        "What is total sales?",
        str(CSV_FILE),
    )

    assert response == "Total sales are $300.00."


# ---------------------------------------------------------
# Chat history tests
# ---------------------------------------------------------


# Verify that send message.
def test_send_message(monkeypatch):
    monkeypatch.setattr(
        "app.app.run_analysis",
        lambda *args, **kwargs: {
            "answer": "Total sales are $300.00.",
            "table": None,
            "error": None,
        },
    )

    history, cleared_input = send_message(
        "What is total sales?",
        [],
        str(CSV_FILE),
    )

    assert len(history) == 2

    assert history[0] == {
        "role": "user",
        "content": "What is total sales?",
    }

    assert history[1] == {
        "role": "assistant",
        "content": "Total sales are $300.00.",
    }

    assert cleared_input == ""


# Verify that chat history preserved.
def test_chat_history_preserved(monkeypatch):
    answers = iter(
        [
            "Total sales are $300.00.",
            "Total profit is $50.00.",
        ]
    )

    monkeypatch.setattr(
        "app.app.run_analysis",
        lambda *args, **kwargs: {
            "answer": next(answers),
            "table": None,
            "error": None,
        },
    )

    history, _ = send_message(
        "What is total sales?",
        [],
        str(CSV_FILE),
    )

    updated_history, _ = send_message(
        "What about profit?",
        history,
        str(CSV_FILE),
    )

    assert len(updated_history) == 4

    assert updated_history[0]["content"] == "What is total sales?"
    assert updated_history[1]["content"] == "Total sales are $300.00."
    assert updated_history[2]["content"] == "What about profit?"
    assert updated_history[3]["content"] == "Total profit is $50.00."

    assert updated_history[1]["role"] == "assistant"
    assert updated_history[3]["role"] == "assistant"


# Verify that empty chat message.
def test_empty_chat_message():
    history, cleared_input = send_message(
        "   ",
        [],
        str(CSV_FILE),
    )

    assert history == []
    assert cleared_input == ""


# Verify that the chatbot requests a dataset when none is loaded.
def test_chat_without_dataset():
    history, _ = send_message(
        "Which category has the highest profit?",
        [],
        None,
    )

    assert len(history) == 2
    assert history[1]["role"] == "assistant"
    assert "Please upload a CSV file first." in history[1]["content"]


# ---------------------------------------------------------
# Dataset and conversation reset tests
# ---------------------------------------------------------


# Verify that load dataset resets chat.
def test_load_dataset_resets_chat():
    preview, status, rows, columns, csv_path, history = load_csv_and_reset_chat(
        str(CSV_FILE)
    )

    assert status == "CSV file loaded successfully!"
    assert preview.shape == (100, 21)
    assert Path(csv_path) == CSV_FILE
    assert rows == "10194"
    assert columns == "21"
    assert history == []


# Verify that missing dataset resets chat.
def test_missing_dataset_resets_chat():
    preview, status, rows, columns, csv_path, history = load_csv_and_reset_chat(None)

    assert preview.empty
    assert csv_path is None
    assert history == []
    assert status == "Please upload a CSV file first."


# ------------------------------------------------------------
# Frontend cancellation tests
# ------------------------------------------------------------

from types import SimpleNamespace
from unittest.mock import patch

import app.app as frontend


# Verify that controlled message success.
def test_controlled_message_success():
    request = SimpleNamespace(session_hash="test-success")

    with patch.object(
        frontend,
        "analyze_question_with_chart",
        return_value=("Total sales: 300.00", None),
    ):
        updates = list(
            frontend.send_controlled_message(
                "What are total sales?",
                [],
                "orders.csv",
                request,
            )
        )

    history = updates[-1][0]

    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Total sales: 300.00"
    assert request.session_hash not in frontend._active_jobs


# Verify that controlled message cancellation.
def test_controlled_message_cancellation():
    request = SimpleNamespace(session_hash="test-cancellation")

    # Return a controlled analysis result for the test.
    def fake_analysis(
        question,
        csv_path,
        job=None,
        context=None,
    ):
        frontend.cancel_active_analysis(request)

        assert job.cancelled is True

        return "This result should not appear.", None

    with patch.object(
        frontend,
        "analyze_question_with_chart",
        side_effect=fake_analysis,
    ):
        updates = list(
            frontend.send_controlled_message(
                "Analyze business performance",
                [],
                "orders.csv",
                request,
            )
        )

    history = updates[-1][0]

    assert history[-1]["content"] == "Analysis stopped."
    assert request.session_hash not in frontend._active_jobs


# Verify that cancellation is session specific.
def test_cancellation_is_session_specific():
    first_request = SimpleNamespace(session_hash="test-session-one")

    second_request = SimpleNamespace(session_hash="test-session-two")

    first_job = frontend.AnalysisJob()
    second_job = frontend.AnalysisJob()

    with frontend._jobs_lock:
        frontend._active_jobs[first_request.session_hash] = first_job
        frontend._active_jobs[second_request.session_hash] = second_job

    try:
        frontend.cancel_active_analysis(first_request)

        assert first_job.cancelled is True
        assert second_job.cancelled is False

    finally:
        with frontend._jobs_lock:
            frontend._active_jobs.pop(first_request.session_hash, None)
            frontend._active_jobs.pop(second_request.session_hash, None)


# Verify that cancel without active job.
def test_cancel_without_active_job():
    request = SimpleNamespace(session_hash="test-no-active-job")

    frontend.cancel_active_analysis(request)

    assert request.session_hash not in frontend._active_jobs


# Verify that controlled message rejects duplicate job.
def test_controlled_message_rejects_duplicate_job():
    request = SimpleNamespace(session_hash="test-duplicate-job")

    existing_job = frontend.AnalysisJob()

    with frontend._jobs_lock:
        frontend._active_jobs[request.session_hash] = existing_job

    try:
        with patch.object(
            frontend,
            "analyze_question",
        ) as mock_analysis:
            updates = list(
                frontend.send_controlled_message(
                    "Another question",
                    [],
                    "orders.csv",
                    request,
                )
            )

        assert updates == []
        mock_analysis.assert_not_called()

        assert frontend._active_jobs[request.session_hash] is existing_job

    finally:
        with frontend._jobs_lock:
            frontend._active_jobs.pop(request.session_hash, None)


# Verify that analysis with chart.
def test_analysis_with_chart():
    response = {
        "answer": "Profit by category.",
        "table": [
            {"Category": "Technology", "Profit": 1000},
            {"Category": "Furniture", "Profit": 200},
        ],
        "error": None,
    }

    with patch.object(
        frontend,
        "run_analysis",
        return_value=response,
    ):
        answer, figure = frontend.analyze_question_with_chart(
            "Show profit by category.",
            "orders.csv",
        )

    assert "Profit by category." in answer
    assert "Supporting Data" not in answer
    assert "Technology" in answer
    assert "Furniture" in answer
    # Verify the expected behavior against the test assertion.
    assert "1,000.00" in answer
    # Verify the expected behavior against the test assertion.
    assert "200.00" in answer
    # Verify the expected behavior against the test assertion.
    assert figure is not None
    assert figure.data[0].type == "bar"


# Verify that analysis without chart.
def test_analysis_without_chart():
    response = {
        "answer": "Total sales: $1,000.00",
        "table": None,
        "error": None,
    }

    with patch.object(
        frontend,
        "run_analysis",
        return_value=response,
    ):
        answer, figure = frontend.analyze_question_with_chart(
            "What are the total sales?",
            "orders.csv",
        )

    assert answer == "Total sales: $1,000.00"
    assert figure is None


# Verify that chart failure preserves answer.
def test_chart_failure_preserves_answer():
    response = {
        "answer": "Profit by category.",
        "table": [
            {"Category": "Technology", "Profit": 1000},
            {"Category": "Furniture", "Profit": 200},
        ],
        "error": None,
    }

    with patch.object(
        frontend,
        "run_analysis",
        return_value=response,
    ):
        with patch.object(
            frontend,
            "build_chart",
            side_effect=RuntimeError("Chart failed"),
        ):
            answer, figure = frontend.analyze_question_with_chart(
                "Show profit by category.",
                "orders.csv",
            )

    assert "Profit by category." in answer
    assert "Supporting Data" not in answer
    assert "Technology" in answer
    assert "Furniture" in answer
    # Verify the expected behavior against the test assertion.
    assert "1,000.00" in answer
    # Verify the expected behavior against the test assertion.
    assert "200.00" in answer
    # Verify the expected behavior against the test assertion.
    assert figure is None


# Verify that followup receives previous context.
def test_followup_receives_previous_context():
    request = SimpleNamespace(session_hash="test-followup")

    history = [
        {
            "role": "user",
            "content": "Which region has the highest profit?",
        },
        {
            "role": "assistant",
            "content": "West has the highest profit.",
        },
    ]

    with patch.object(
        frontend,
        "analyze_question_with_chart",
        return_value=("West exceeds East.", None),
    ) as mock_analysis:

        updates = list(
            frontend.send_controlled_message(
                "How much higher is it than East?",
                history,
                "orders.csv",
                request,
            )
        )

    context = mock_analysis.call_args.kwargs["context"]

    assert len(context) == 2
    assert context[1]["content"] == ("West has the highest profit.")

    assert updates[-1][0][-1]["content"] == ("West exceeds East.")


# Verify that first question has no context.
def test_first_question_has_no_context():
    request = SimpleNamespace(session_hash="test-no-context")

    with patch.object(
        frontend,
        "analyze_question_with_chart",
        return_value=("Total sales: $300.", None),
    ) as mock_analysis:

        list(
            frontend.send_controlled_message(
                "What are total sales?",
                [],
                "orders.csv",
                request,
            )
        )

    assert mock_analysis.call_args.kwargs["context"] == []


# Verify that cancelled turn not sent as context.
def test_cancelled_turn_not_sent_as_context():
    request = SimpleNamespace(session_hash="test-cancelled-context")

    history = [
        {
            "role": "user",
            "content": "Analyze everything.",
        },
        {
            "role": "assistant",
            "content": "Analysis stopped.",
        },
    ]

    with patch.object(
        frontend,
        "analyze_question_with_chart",
        return_value=("Total profit: $100.", None),
    ) as mock_analysis:

        list(
            frontend.send_controlled_message(
                "What is total profit?",
                history,
                "orders.csv",
                request,
            )
        )

    assert mock_analysis.call_args.kwargs["context"] == []


def test_chart_updates_preserve_previous_chart_without_new_figure():
    # Verify that chart updates preserve previous chart without new figure behaves
    # as expected under the supplied test conditions and preserves the required
    # application behavior.
    # Verify the expected behavior against the test assertion.
    assert frontend.chart_updates(None, "New question") == (
        frontend.gr.skip(),
        frontend.gr.skip(),
    )


def test_chart_updates_keep_prompt_outside_figure():
    # Verify that chart updates keep prompt outside figure behaves as expected
    # under the supplied test conditions and preserves the required application
    # behavior.
    import plotly.graph_objects as go

    figure = go.Figure(go.Bar(x=["A"], y=[1]))
    before = figure.to_json()
    plot, label = frontend.chart_updates(figure, "Compare categories")
    # Verify the expected behavior against the test assertion.
    assert plot["value"] is figure
    # Verify the expected behavior against the test assertion.
    assert label["value"] == "Compare categories"
    # Verify the expected behavior against the test assertion.
    assert figure.to_json() == before


def test_chart_reset_clears_figure_and_question():
    # Verify that chart reset clears figure and question behaves as expected under
    # the supplied test conditions and preserves the required application
    # behavior.
    plot, label = frontend.clear_chart()
    # Verify the expected behavior against the test assertion.
    assert plot["value"] is None and not plot["visible"]
    # Verify the expected behavior against the test assertion.
    assert label["value"] == "" and not label["visible"]


def test_chart_history_navigation_and_reset():
    # Verify that chart history navigation and reset behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    import plotly.graph_objects as go

    first = go.Figure(go.Bar(x=["A"], y=[1]))
    second = go.Figure(go.Bar(x=["B"], y=[2]))
    state = ([(first, "First"), (second, "Second")], 1)
    result = frontend.navigate_charts(state, -1)
    # Verify the expected behavior against the test assertion.
    assert result[0]["value"] is first
    # Verify the expected behavior against the test assertion.
    assert result[1]["value"] == "First"
    # Verify the expected behavior against the test assertion.
    assert result[3]["value"] == "1 / 2"
    # Verify the expected behavior against the test assertion.
    assert frontend.navigate_charts(result[2], 1)[1]["value"] == "Second"
    # Verify the expected behavior against the test assertion.
    assert frontend.navigate_charts(None)[2] == ([], -1)


def test_chart_history_appends_only_once():
    # Verify that chart history appends only once behaves as expected under the
    # supplied test conditions and preserves the required application behavior.
    import plotly.graph_objects as go

    figure = go.Figure(go.Bar(x=["A"], y=[1]))
    # Manage the resources required for the following operations.
    with patch.object(
        frontend, "analyze_question_with_chart", return_value=("Answer", figure)
    ):
        updates = list(
            frontend.send_with_chart_history(
                "Compare",
                [],
                "orders.csv",
                ([], -1),
                SimpleNamespace(session_hash="chart-history-test"),
            )
        )
    entries, index = updates[-1][9]
    # Verify the expected behavior against the test assertion.
    assert len(entries) == 1
    # Verify the expected behavior against the test assertion.
    assert index == 0
    # Verify the expected behavior against the test assertion.
    assert entries[0][1] == "Compare"
