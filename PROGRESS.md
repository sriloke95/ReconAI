# Progress

## Built

- Project-local Python 3.12 environment and the requested dependencies.
- Reproducible bank, ledger and ground-truth CSVs under `artifacts/demo`.
- Schema validation, amount and date normalization, reference/fuzzy/ML matching, exception detection and Isolation Forest review flags.
- FastAPI service and Streamlit analyst workspace.
- Synthetic financial policies, local TF-IDF and MiniLM/Chroma retrieval paths, and a bounded LangGraph investigation workflow with optional local Ollama tool planning.
- Per-run SQLite results, read-only SQL enforcement, agent tool restrictions and audit events.
- Pytest coverage, executable benchmarks, setup instructions and interview guide.

## Verification

- Demo CSV export completed.
- Streamlit reported a successful loopback startup and returned a healthy HTTP response.
- FastAPI health and demo returned successful loopback responses. The demo returned 180 matches and 132 review flags.
- All 22 pytest tests passed on Windows with Python 3.12.13. Coverage includes dashboard demo and chat, multipart API upload and validation errors, duplicate/ambiguity behavior, query restrictions, policy retrieval and model tool permissions.
- Five held-out synthetic seeds produced 900 true positives, no false positives and 100 false negatives. Precision was 100.00%, recall 90.00%, F1 94.74% and F0.5 97.83%.
- The offline agent passed all nine benchmark cases, with three data questions, three citation checks and three guard checks. The benchmark recorded nine audit events.
- With `qwen2:0.5b`, the structured Ollama planner and local MiniLM/Chroma retrieval passed six of nine benchmark cases. A model-generated duplicate count, two cited policy answers and all three guard cases passed. The local model missed two data questions and one policy question. The dashboard defaults to its offline planner.
