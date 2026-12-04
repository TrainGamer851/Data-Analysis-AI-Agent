"""Run the real chatbot pipeline and package its outputs without a browser UI."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "coffee": [
        "How has monthly sales performance changed over time? Highlight the biggest gains and losses in both monetary and percentage terms, account for incomplete months, and suggest operational actions.",
        "Are weekdays genuinely busier than weekends? Compare total revenue, daily revenue, revenue per record, total record counts and records per observed day. Recommend staffing improvements.",
    ],
    "amazon": [
        "Which major product categories deserve the most attention based on discount levels, customer ratings and listing counts? Distinguish reliable findings from small-sample observations.",
        "Does offering deeper discounts appear to improve customer ratings? Calculate both linear and rank correlations, explain their strength, and recommend a pricing experiment.",
    ],
    "large_business_dataset": [
        "Prepare a management briefing containing five financial KPIs, three findings about product or regional performance, three evidence-based recommendations and data limitations.",
        "Compare product categories by total revenue, percentage contribution to revenue, total net profit, profit margin and average discount. Which categories should receive additional investment?",
        "Assess our financial performance and incorporate US inflation and its implications for budgeting and pricing decisions.",
    ],
    "formatted_financials": [
        "Calculate total revenue, total profit and overall profit margin. Account for formatted monetary values and explain any excluded observations."
    ],
    "mixed_currencies": [
        "Calculate total revenue and compare financial performance across the available groups. Explain whether the monetary values can legitimately be combined."
    ],
    "unfamiliar_schema": [
        "Examine the available business measures, identify the most useful performance indicators, compare meaningful groups and recommend three actions supported by the data."
    ],
    "mixed_discount_scales": [
        "Calculate the average discount percentage and assess whether the recorded discount values use consistent units. Explain how any ambiguity affects the result."
    ],
    "ambiguous_revenue": [
        "Calculate total business revenue and explain which revenue field should be used. Identify any ambiguity that prevents a reliable calculation."
    ],
}

# Append new cases after the original twelve to preserve baseline numbering.
EXTRA_CASES = {
    "invalid_numeric_values": [
        "Calculate total revenue and report valid, missing and invalid observations."
    ],
    "ambiguous_dates": [
        "Compare monthly revenue trends and explain whether the date format is unambiguous."
    ],
    "conflicting_dates": [
        "Summarize revenue by month and identify conflicting date formats before calculating."
    ],
    "marketing": [
        "Calculate return on advertising spend (ROAS).",
        "Now calculate marketing ROI using the same data.",
    ],
    "inventory": ["Calculate total inventory value."],
    "hr": ["Calculate headcount."],
    "inventory_duplicates": ["Calculate total inventory value."],
    "marketing_fallback": [
        "Which campaign has the highest revenue per impression? Show the ratio for each campaign."
    ],
    "conversation_unfamiliar": [
        "Show total of column Billed_Value_USD by column Merchandise_Family.",
        "Which group has the highest total?",
        "What percentage does that group contribute?",
        "Now show total of column Direct_Expenditure_USD instead.",
    ],
}


def redact(value):
    from dotenv import dotenv_values

    secrets = {**dotenv_values(ROOT / ".env"), **os.environ}
    for key, secret in secrets.items():
        if (
            secret
            and len(secret) >= 4
            and re.search(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|AUTH", key, re.I)
        ):
            value = value.replace(secret, "[REDACTED]")
    value = re.sub(r"(?i)(bearer\s+)[\w.\-+/=]+", r"\1[REDACTED]", value)
    # Return value.
    return value


def locate(name, explicit):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    # 'Downloads').
    for directory in (ROOT, ROOT / "data", Path.home() / "Downloads"):
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"{name}: supply its path with --coffee or --amazon")


def worker(manifest, output):
    from app.app import (
        analyze_question_with_chart,
        AnalysisJob,
        build_conversation_context,
        shutdown_application,
    )

    results = []
    (output / "charts").mkdir()
    try:
        for dataset, path, questions in manifest:
            history = []
            for question in questions:
                number = len(results) + 1
                print(f"\n[BENCHMARK] {number}: {dataset}: {question}", flush=True)
                start = time.perf_counter()
                # Handle failures from the following operations
                # through the associated exception handlers.
                try:
                    answer, figure = analyze_question_with_chart(
                        question,
                        path,
                        job=AnalysisJob(),
                        context=build_conversation_context(history),
                    )
                except Exception as exc:
                    answer, figure = (
                        f"**Analysis Error:** {type(exc).__name__}: {exc}",
                        None,
                    )
                elapsed = time.perf_counter() - start
                history.extend(
                    [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ]
                )
                row = dict(
                    number=number,
                    dataset=dataset,
                    question=question,
                    answer=answer,
                    seconds=round(elapsed, 3),
                    status=(
                        "error"
                        if "analysis error" in answer.lower()
                        or "unexpected analysis error" in answer.lower()
                        else (
                            "partial"
                            if "partial analysis" in answer.lower()
                            else "returned"
                        )
                    ),
                    chart=None,
                    chart_error=None,
                )
                # Check whether figure is not None before applying
                # this branch.
                if figure is not None:
                    stem = output / "charts" / f"{number:02d}_{dataset}"
                    # Handle failures from the following
                    # operations through the associated exception
                    # handlers.
                    try:
                        figure.write_html(
                            str(stem.with_suffix(".html")), include_plotlyjs=True
                        )
                        row["chart"] = f"charts/{stem.name}.html"
                        figure.write_image(str(stem.with_suffix(".png")), scale=2)
                        row["chart"] = f"charts/{stem.name}.png"
                    except Exception as exc:
                        row["chart_error"] = f"{type(exc).__name__}: {exc}"
                from benchmarks.answer_validation import validate_answer

                check = validate_answer(dataset, question, path, answer)
                if check is not None:
                    if (
                        question.lower().startswith("create a bar chart")
                        and figure is None
                    ):
                        check["status"] = "failed"
                        check["missing"].append("Requested chart")
                    row["accuracy_check"] = (
                        check["status"] if row["status"] == "returned" else "failed"
                    )
                    row["accuracy_details"] = check
                results.append(row)
                (output / "results.json").write_text(
                    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(
                    f'[BENCHMARK] {number} {row["status"]} | {elapsed:.2f}s | chart: {row["chart"]}',
                    flush=True,
                )
    finally:
        shutdown_application()


def run_regression(path):
    # Stream pytest output and preserve it even on a nonzero exit using the
    # supplied inputs and returning the appropriate result for the calling code.
    print("[REGRESSION] Starting pytest; progress is shown below.", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    # Manage the resources required for the following operations.
    with path.open("w", encoding="utf-8") as handle:
        # Manage the resources required for the following operations.
        with subprocess.Popen(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rs",
                "-o",
                "console_output_style=progress",
            ],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        ) as process:
            # Emit pytest's leading progress dots immediately. Buffer other
            # text until newline so credential redaction cannot split a token.
            pending = ""
            progress = True

            def emit(value):
                # rules to produce the result required by the calling
                # code.
                handle.write(value)
                handle.flush()
                print(value, end="", flush=True)

            # Continue processing while True.
            while True:
                char = process.stdout.read(1)
                if not char:
                    break
                # Check whether progress and char == '.' before
                # applying this branch.
                if progress and char == ".":
                    emit(char)
                    continue
                progress = False
                pending += char
                if char == "\n":
                    emit(redact(pending))
                    pending = ""
                    progress = True
            if pending:
                emit(redact(pending))
            code = process.wait()
        handle.write(f"\nPytest exit code: {code}\n")
    # Return code.
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-regression",
        action="store_true",
        help="Run pytest and include its output in the results ZIP",
    )
    parser.add_argument("--coffee")
    parser.add_argument("--amazon")
    parser.add_argument("--retail", help="Optional Online Retail acceptance CSV")
    parser.add_argument("--dataset", help="Custom CSV (requires --question)")
    parser.add_argument("--question", action="append")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        manifest, output = map(Path, args.worker)
        worker(json.loads(manifest.read_text(encoding="utf-8")), output)
        return
    if bool(args.dataset) != bool(args.question):
        parser.error("--dataset and --question must be supplied together")
    os.chdir(ROOT)
    if args.dataset:
        manifest = [("custom", str(locate("", args.dataset)), args.question)]
    else:
        coffee = locate("Coffee Sales.csv", args.coffee)
        amazon = locate("amazon.csv", args.amazon)
        from benchmarks.generate_challenging_datasets import main as generate

        generate()
        manifest = [
            (
                name,
                str(
                    coffee
                    if name == "coffee"
                    else (
                        amazon
                        if name == "amazon"
                        else ROOT
                        / "benchmarks"
                        / "challenging_datasets"
                        / f"{ {'marketing_fallback': 'marketing', 'conversation_unfamiliar': 'unfamiliar_schema'}.get(name, name)}.csv"
                    )
                ),
                questions,
            )
            for name, questions in {**CASES, **EXTRA_CASES}.items()
        ]
    if args.retail:
        from benchmarks.retail_acceptance import RETAIL_QUESTIONS

        manifest.append(
            ("online_retail", str(locate("", args.retail)), RETAIL_QUESTIONS)
        )
    destination = Path.home() / "Downloads" / "benchmark_results.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Manage the resources required for the following operations.
    with tempfile.TemporaryDirectory(prefix="live_benchmark_") as temp:
        output = Path(temp)
        regression_code = 0
        if args.with_regression:
            regression_code = run_regression(output / "regression_results.txt")
        manifest_path = output / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        log = output / "terminal_debug.log"
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        # Manage the resources required for the following operations.
        with log.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.run_live_benchmark",
                    "--worker",
                    str(manifest_path),
                    str(output),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            for line in process.stdout:
                safe = redact(line)
                handle.write(safe)
                print(safe, end="", flush=True)
            code = process.wait()
        result_path = output / "results.json"
        results = (
            json.loads(result_path.read_text(encoding="utf-8"))
            if result_path.exists()
            else []
        )
        result_path.write_text(
            redact(json.dumps(results, ensure_ascii=False, indent=2)), encoding="utf-8"
        )
        transcript = "\n\n".join(
            f'[{r["dataset"]}]\nuser: {r["question"]}\n\nassistant: {r["answer"]}'
            for r in results
        )
        (output / "chatbot_transcript.txt").write_text(
            redact(transcript), encoding="utf-8"
        )
        summary = [
            (
                f"Regression exit code: {regression_code}"
                if args.with_regression
                else "Regression not requested"
            ),
            f"Worker exit code: {code}",
            f"Completed: {len(results)}/{sum(len(q) for _, _, q in manifest)}",
            "Returned means a response was produced, not that it is correct.",
        ]
        summary.extend(
            f'{r["number"]:02d} {r["dataset"]}: {r["status"]} | {r["seconds"]:.3f}s | chart: {r["chart"]} | export error: {r["chart_error"]}'
            for r in results
        )
        checks = [r["accuracy_check"] for r in results if "accuracy_check" in r]
        summary.append(
            f"Independent fixture content checks: {checks.count('passed')}/{len(checks)} passed (not full benchmark accuracy)"
        )
        (output / "benchmark_summary.txt").write_text(
            redact("\n".join(summary)), encoding="utf-8"
        )
        temporary_zip = destination.with_suffix(".tmp")
        # Manage the resources required for the following operations.
        with ZipFile(temporary_zip, "w", ZIP_DEFLATED) as archive:
            for path in sorted(output.rglob("*")):
                # Check whether path.is_file() and path !=
                # manifest_path before applying this branch.
                if path.is_file() and path != manifest_path:
                    archive.write(path, path.relative_to(output).as_posix())
        temporary_zip.replace(destination)
    print(f"\nBenchmark archive: {destination}")
    if regression_code or code:
        raise SystemExit(regression_code or code)


if __name__ == "__main__":
    main()
