# ReconAI

**[Open the live ReconAI demo](https://reconai-qluf.onrender.com/)** · No installation or files required

ReconAI compares a bank statement with a company's accounting records (the general ledger). It suggests which transactions belong together and flags entries that need review, such as possible duplicates, missing matches, or differences in amount.

## Try the live demo

Use the built-in sample data on the public site. Keep real bank statements and confidential records off the hosted demo.

### 1. Run the demo and check the overview

Select **Run synthetic demo** in the sidebar. In the example below, ReconAI compared 240 bank rows with 220 ledger rows. It proposed 180 matched pairs and flagged 130 individual rows for review.

![ReconAI Overview showing matching methods and reasons for review](docs/screenshots/overview.png)

### 2. Inspect a match

Open **Transactions** and compare the first two rows. B100 and L100 have the same amount. B102 and L102 matched by reference, but `delta_cents` is negative, meaning the bank amount is lower. Scroll down to **Review flags** to filter by issue type.

![Transactions tab showing proposed bank and ledger pairs in the Matches table](docs/screenshots/transactions.png)

### 3. Ask about the results

Open **Investigation** and ask **How many duplicates?** The assistant found 20 in this demo run. To try a policy question, ask **What is the policy for reviewing amount discrepancies?** and check the cited sample policies.

![Investigation showing the duplicate count of 20 and the supporting query result](docs/screenshots/investigation.png)

## Run locally on Windows

Use Python 3.12. With Python 3.12 already installed, run these commands from the project folder in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If the environment is already set up, run only the last command. Open [ReconAI locally](http://127.0.0.1:8501) and follow the demo steps above, or upload a bank CSV and a ledger CSV and select **Reconcile uploads**. See the [CSV requirements](#csv-requirements) below.

To recreate the project-local environment with uv instead of using a system Python installation, run:

```powershell
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.python"
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Optional local model and semantic retrieval

- Enter an installed Ollama model in the sidebar. The integration uses native tool calls where supported and JSON tool selection for models that reject native tool calls. An unavailable model or a response without a valid tool proposal falls back to the offline planner. The dashboard shows which planner served each request.
- To enable semantic retrieval, download the embedding model once into the project and check **Use local semantic policy search**. Retrieval uses Sentence Transformers with ChromaDB. The default offline retrieval uses TF-IDF. Run model downloads only when network access is authorized.

```powershell
$env:HF_HOME = "$PWD\artifacts\hf-cache"
.\.venv\Scripts\hf.exe download sentence-transformers/all-MiniLM-L6-v2 config.json config_sentence_transformers.json model.safetensors modules.json sentence_bert_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt 1_Pooling/config.json --local-dir artifacts/embedding-model
```

### API

```powershell
.\.venv\Scripts\python.exe -m uvicorn reconai.api:app --host 127.0.0.1 --port 8000
```

Open [FastAPI interactive docs](http://127.0.0.1:8000/docs). Use `GET /health`, `POST /demo` or `POST /reconcile` with multipart files named `bank` and `ledger`. The Streamlit app and the API call the same reconciliation service. Streamlit owns its per-run SQLite snapshot and investigation history.

## CSV requirements

Each CSV must contain `id,date,amount,currency,description,reference`. IDs must be unique within each source and are read as text. Dates use ISO 8601 and normalize to UTC date. Supply signed amounts with up to two decimal places in INR, USD, EUR or GBP. Use a consistent sign convention across sources. Descriptions and references can be empty. Each file is limited to 2 MiB and 5,000 rows. Dense candidate searches can require smaller date batches.

The dashboard tables display signed integer minor units. Match variance is bank minus ledger. An unmatched row is an investigation lead and may reflect posting timing. A duplicate flag is based on the same nonempty reference, date, currency, amount and normalized description. Each SQLite file contains its own results and tool audit trail under `artifacts/runs`. Handle snapshots as financial data.

## Generate data, test and evaluate

```powershell
.\.venv\Scripts\python.exe -m reconai.demo
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m reconai.evaluate --output artifacts/evaluation.json
.\.venv\Scripts\python.exe -m reconai.evaluate --model qwen2:0.5b --semantic --output artifacts/evaluation-local.json
```

The demo generator writes `bank.csv`, `ledger.csv` and `ground_truth.csv` under `artifacts/demo`. Evaluation reports micro-averaged pair metrics across five held-out seeds, method-level counts, agent task accuracy, guard results, audit event counts, planner modes and timings. Agent checks use a small hand-authored fixture. Matching scores measure the synthetic generator distribution. See [Progress](PROGRESS.md) for execution results and [Interview guide](INTERVIEW_GUIDE.md) for the design.

## Local trust boundary

The dashboard is a single-user desktop prototype. Keep the server on loopback. The agent can call two allowlisted, read-only investigation tools against the current run. Model calls receive the user question and tool descriptions. Query results and policy excerpts are rendered directly by the application. SQLite read-only mode, authorizer rules, execution budgets and result caps enforce the data boundary independently of prompt filtering. Deployment for multiple users requires authentication, tenant isolation, retention controls and operational monitoring.
