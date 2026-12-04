# CS179M Data Analysis Agent

**Team:** Glen Bautista, Shafin Kazi, Ivan Garcia-Mora, Truong Le

A Gradio application for natural-language business analysis of CSV datasets. It uses deterministic pandas calculations for supported requests and model-generated Python through mini-swe-agent for other requests. Results may include tables, charts, explanations and recommendations.

## 1. Prerequisites and installation

Install Git, Python (use the version supported by the installed dependencies; the development team used Windows), and either Ollama or access to an NRP API account. Docker Desktop or Docker Engine is optional for isolated generated-code execution. Run all commands from the repository root. Clone the submitted repository using its actual Git URL, or extract the submitted source archive.

Windows Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

On macOS/Linux use `source .venv/bin/activate` instead. On Windows PowerShell use `.venv\Scripts\Activate.ps1` and `Copy-Item .env.example .env`. The commands below use Git Bash syntax. The dependency file includes pytest and Black; no separate development requirements file is needed.

## 2. Configure a model provider

Edit `.env` in the project root. Do not commit credentials.

### Local Ollama

Install Ollama from https://ollama.com/ and start its service. Download the model:

```bash
ollama pull qwen3:4b
ollama list
```

Use these settings:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen3:4b
OLLAMA_API_BASE=http://localhost:11434/v1
SANDBOX_BACKEND=local
```

If the service is not running, start it with `ollama serve` in a separate terminal. Local inference requires sufficient RAM and may be slower on CPU-only systems.

### Hosted NRP

Obtain an authorized API key from your NRP administrator and configure:

```dotenv
LLM_PROVIDER=nrp
NRP_API_KEY=YOUR_OWN_KEY
NRP_API_BASE=https://ellm.nrp-nautilus.io/v1
NRP_MODEL=qwen3
SANDBOX_BACKEND=local
```

Model availability depends on your account. `NRP_DISABLE_THINKING=1` is an optional provider setting. Use only approved data with hosted services.

## 3. Deploy and run the agent

For local deployment, activate the environment, start the selected provider, and run:

```bash
python -m app.app
```

Open the local URL printed by Gradio (normally http://127.0.0.1:7860). Keep the terminal running. Press Ctrl+C to shut down.

For Docker-backed generated-code execution, start Docker, verify `docker info` succeeds, and set `SANDBOX_BACKEND=docker` in `.env` before launching. Prepare the sandbox before submitting the first question to avoid spending the analysis time budget on image construction:

```bash
python -c "from agent.execution_env import prepare_sandbox; error = prepare_sandbox(); assert error is None, error"
docker run --rm --entrypoint python data-agent-sandbox -c "import pandas, numpy, pyarrow, scipy; print('Sandbox dependencies OK')"
```

The application also builds its sandbox image using `docker/Dockerfile` when needed; the Gradio application itself still runs on the host. Docker is not a substitute for a production security review. The local subprocess backend is for development, not a security boundary.

## 4. Use the application

1. Select a CSV and click **Load Dataset**. Inspect the preview.
2. Enter a business question and send it. Review the result, calculation, units and any caveats.
3. Ask follow-up questions to refine supported filters or metrics. Explicitly request the entire dataset to reset filters.
4. Inspect charts when available and use the chart navigation controls. Use Stop to cancel a slow request and clear the conversation when starting a new analysis.

Example questions: `Calculate ROAS.`, `Calculate Pearson correlation of columns Discount_Pct and Net_Profit_USD.`, `Research inflation for US.`, `Recommend actions based on net profit margin with inflation for US.` Adapt column names to your dataset. Research-only requests do not require a CSV.

Supported tasks include financial totals and margins, grouped comparisons and trends, marketing return proxies, inventory valuation, headcount, correlations, missing/invalid data checks, derived metrics, grouped ratios, date and category filters, and evidence-based recommendations. Fixed-source World Bank research supports annual inflation, GDP growth and unemployment for US, GB, CA, DE, FR, IN, JP, AU, MX and BR.

## 5. Test the agent

Install the dependencies and configure the provider as above. Keep the test datasets available. Run from the repository root:

```bash
python -m pytest -q
python -m black --check agent app benchmarks evaluation tests
```

For a focused test run:

```bash
python -m pytest tests/test_app.py tests/test_v35_presentation.py -q
```

Docker tests require a running Docker service and may skip when it is unavailable. Provider-dependent tests require valid configuration or their test mocks. The application tests use `data/superstore_orders.csv`; preserve that fixture or obtain the original approved copy. Do not substitute arbitrary data and expect the same results.

### Live benchmark and independent validation

Static PNG export requires Kaleido and a compatible Chrome or Chromium installation. If Chrome is unavailable, run `plotly_get_chrome` in the activated environment. HTML exports do not require Chrome.

The original suite uses Coffee Sales and Amazon CSVs plus generated business fixtures. Adding Online Retail expands it to 34 questions. Obtain the approved dataset versions separately and place them under `data/` (the source does not establish redistribution rights or authoritative download links).

```bash
python -m benchmarks.run_live_benchmark \
  --coffee data/coffee_sales.csv \
  --amazon data/amazon.csv \
  --retail data/online_retail.csv \
  --with-regression
```

Use explicit paths if the datasets are stored elsewhere. Omit `--retail` for the original 25-question suite. The runner generates challenging fixtures automatically. It writes `benchmark_results.zip` in the user's Downloads directory (ensure that directory exists), containing regression output, results JSON, chatbot transcript, summary, debug log and chart exports when available. Inspect the content-check results as well as process exit codes; a returned response is not proof of correctness.

To test a custom CSV:

```bash
python -m benchmarks.run_live_benchmark --dataset data/superstore_orders.csv --question "Show total sales"
```

Custom questions do not automatically acquire independent expected answers. The separate evaluation runner supports the included Superstore question set:

```bash
python -m evaluation.run_benchmarks --csv data/superstore_orders.csv --questions evaluation/benchmark_questions.json
```

### Manual acceptance tests

Verify dataset loading, preview, a numerical question, a chart, a follow-up with retained filters, an explicit filter reset, research without a CSV, combined recommendations, cancellation followed by a successful request, and shutdown. Check narrow-screen layout and long-chat scrolling. For Docker, verify no job containers remain after cancellation or shutdown.

### Recorded V39 release verification

The reported release-environment regression run passed 1,185 tests with no failures or skips in 507.80 seconds. A separate live benchmark run completed 34/34 questions and passed 34/34 independent fixture content checks, with ten PNG and ten HTML chart exports and no export errors. The largest tested dataset had 541,909 rows. Thirty-two questions completed in under five seconds; two ranking requests took 48.41 and 89.94 seconds. These checks do not establish the correctness of every generated statement or guarantee results on other datasets, providers or machines. Repeat verification after changes.

## 6. Architecture and project structure

The Gradio UI passes questions and dataset context to the analysis agent. Supported deterministic routes calculate results using pandas; other requests may use the configured model and generated-code execution backend. Results are formatted for the UI, with optional chart and research evidence.

| Directory | Responsibility |
|---|---|
| `app/` | Gradio interface, chart and table formatting |
| `agent/` | Routing, calculations, schema, conversation context, provider, research and execution |
| `benchmarks/` | Fixture generators, live runner and independent validators |
| `evaluation/` | Separate benchmark question set and evaluation runner |
| `tests/` | Automated regression tests |
| `data/` | Local datasets and test fixtures |
| `docker/` | Generated-code sandbox image |

## 7. Limits, security and troubleshooting

Default CSV limits are 100 MiB (`MAX_CSV_MB`), 1,000,000 rows (`MAX_CSV_ROWS`), 512 MiB estimated DataFrame memory (`MAX_CSV_MEMORY_MB`), and 200 columns. Capacity overrides must be positive integers. The memory check occurs after parsing and is not a hard process-memory cap. CSV loading supports UTF-8 and a Windows-1252 fallback. Supported calculations use the full accepted dataset rather than only the preview.

Ambiguous fields, currencies, dates or discount scales may require clarification. Revenue-based marketing ROI is a proxy, not profit ROI. World Bank observations can lag the current year; combined research and dataset findings do not establish causality. Model-generated results require independent review. Unknown currencies must not be assumed to be USD. Product-code rankings may include postage or other service charges; clarify whether to include them before interpreting merchandise performance. Generated recommendations can contain unsupported assumptions about demand, pricing or customer segments; verify those claims independently. Fallback requests can take 45–90 seconds or longer depending on the provider and dataset.

| Problem | Action |
|---|---|
| Missing Python module | Activate the environment and reinstall `requirements.txt`. |
| Missing NRP key | Check `.env`, provider selection and API authorization. |
| Ollama connection/model error | Start Ollama and confirm the model with `ollama list`. |
| CSV not found | Use the actual path and filename, quoted if it contains spaces. |
| CSV rejected | Check file size, row/column count, encoding and memory limits. |
| Docker unavailable | Start Docker and check `docker info`; use local mode only for trusted development. |
| Incorrect or ambiguous result | Specify columns, units, dates and filters; verify independently. |

Never commit API keys, `.env`, private datasets, logs or generated archives. Questions, schema and sample values may be sent to the selected provider; debug logs may contain analysis details. Do not expose the application publicly without authentication, TLS, resource controls and an independent security review. Before public release, confirm dataset redistribution rights, choose a license with the team and inspect Git history for secrets. No license is asserted by this README.
