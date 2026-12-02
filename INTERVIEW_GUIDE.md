# ReconAI interview guide

## Two-minute walkthrough

Run the synthetic demo. Explain that a payment and its posting may have different text, settlement dates, or amounts. Show the match-method and exception charts, then trace one discrepancy in the transactions tab. Ask **How many duplicates?** and show that the answer comes from the current SQLite snapshot. Ask for the discrepancy review policy and show the cited excerpt. Finish with the held-out evaluation and the audit log.

## Module map

| Module | Responsibility |
| --- | --- |
| `synthetic.py` | Reproducible bank and ledger CSV-shaped data with shared invoices, date shifts, reference loss, duplicates, missing rows and amount differences. Shuffles each source independently. |
| `etl.py` | Validates schema and IDs, parses ISO dates, normalizes text, enforces supported currencies and converts signed amounts to integer cents. |
| `matching.py` | Candidate blocking, conservative reference and fuzzy matching, supervised pair classification, duplicate and unmatched detection, discrepancies, Isolation Forest flags. |
| `service.py` | Bounded CSV parsing, cached training, shared reconciliation, safe CSV export. |
| `storage.py` | Per-run SQLite snapshot, read-only query guard and append-only application audit interface. |
| `policies.py` | Four source-identified synthetic policies, TF-IDF lexical retrieval and Sentence Transformers embeddings backed by in-memory ChromaDB. |
| `agent.py` | LangGraph planning, constrained tool dispatch and evidence rendering. Uses local Ollama or an offline question-to-tool router. |
| `api.py` | FastAPI health, demo and multipart reconciliation endpoints. |
| `app.py` | Streamlit upload, run metrics, chart, match and issue tables, and investigation interface. |
| `demo.py`, `evaluate.py` | Export ground truth and compute matching plus agent metrics. |
| `tests/` | Unit and integration coverage for validation, matching, snapshot access, agent restrictions, FastAPI and Streamlit. |

## Design decisions and likely questions

**Why stage the matcher?** Known references make decisions explainable. Reference matching accepts close dates and records amount differences separately. The fuzzy stage requires equal signed amounts, close dates and RapidFuzz token-set similarity. The ML stage explores remaining pairs with missing references or amount differences. Every stage enforces one-to-one matching. Its mutual margin check abstains when several edges are indistinguishable. Greedy stage precedence can miss globally optimal assignments. Compare it with weighted bipartite assignment on a larger, labeled corpus if recall becomes a priority.

**How do you control candidate volume?** Block by currency and a three-day window with an amount window of 8% or 100 minor units, whichever is larger. A shared reference can add a candidate outside that initial window. Conflicting nonempty references discard the candidate. Dense searches have an inspection budget. Report blocking recall when tuning the candidate rules, because downstream classifiers only see surviving pairs.

**Why logistic regression?** Reference equality, date gap, exact amount, relative amount distance and description similarity provide a small feature set. Standardization and logistic regression are fast to train and easy to inspect. Negatives come from plausible candidate pairs. The score threshold is a decision rule on synthetic data. Real-world calibration and threshold selection require a separate validation split and labeled transactions.

**How are discrepancies and duplicate payments represented?** The signed variance is bank minus ledger, in cents. The strong duplicate fingerprint includes a nonempty reference. One row is retained using deterministic ID order. In production, choose the canonical entry via source ordering and subject the classification to review. Same-reference recurring transactions can still be legitimate.

**Why Isolation Forest?** Labels for anomalies are scarce. The model isolates unusual combinations of log absolute amount, direction and weekday within each currency on each source. It requires at least 30 rows and uses 2.5% contamination. That setting influences the flag rate. Use investigator feedback and injected outlier labels to assess flag quality.

**How does RAG work?** Each short policy file is a retrieval unit. The default vectorizer computes TF-IDF similarity. The semantic path embeds the query and documents with MiniLM and searches ChromaDB by vector similarity. The application renders retrieved excerpts with source IDs so the cited claim can be checked. The agent evaluation checks retrieval hits against expected policy IDs.

**How does tool calling work?** LangGraph runs plan, execute and respond. The planner nominates up to two calls to query or policy search. Tool names and argument keys are checked by application code. Query rows and retrieved excerpts remain data and are rendered without feeding their text back to a planner. User text triggers a basic prompt guard. The executor remains the enforcement point when the filter misses a case.

**How is SQL restricted?** Model-generated SQL runs on a query-only SQLite connection opened with `mode=ro`. Only a single SELECT is accepted. An SQLite authorizer enforces allowed tables and functions, excluding audit rows and metadata. The progress handler bounds database work and the result reader caps rows. The offline planner builds queries from fixed syntax and an internal mapping of issue names.

**What do your metrics show?** Compare exact bank/ledger ID pairs against ground truth. Precision asks how many predicted pairs were correct. Recall asks how many true pairs were recovered. F1 weights both equally. F0.5 favors precision because a wrong link can hide two real exceptions. Train on seeds 11–15 and evaluate on 101–105. All seeds share a generator, so held-out scores capture scenario repeatability. The agent suite independently checks numeric answers, policy source hits and guard behavior. Show planner mode when presenting model results.

The held-out run recovered 900 of 1,000 labeled pairs with zero false positives. Logistic regression recovered 148 of those pairs after the earlier stages. The offline planner passed nine of nine agent cases. The installed 0.5B Ollama model with semantic retrieval passed six of nine, including a model-generated SQL count and two policy citations. Use these numbers to discuss the reliability tradeoff between a fixed, testable question set and open-ended model planning.

**What would you change before a production rollout?** Obtain representative labels, test blocking and calibration across institutions, add reviewer decisions and immutable audit retention, enforce tenant-scoped permissions, and define upload processing and retention budgets. Measure false matches by subgroup and downstream financial impact.
