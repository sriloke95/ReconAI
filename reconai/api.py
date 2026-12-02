"""Local FastAPI service for stateless reconciliation and CSV uploads."""
from fastapi import FastAPI, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from .service import MAX_BYTES, read_csv, run
from .synthetic import generate

app = FastAPI(title="ReconAI", version="1.0.0")


def response(bank, ledger):
    matches, issues = run(bank, ledger)
    return {"matches": matches.to_dict("records"), "issues": issues.to_dict("records")}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/demo")
def demo():
    bank, ledger, _ = generate()
    return response(bank, ledger)


@app.post("/reconcile")
async def upload(bank: UploadFile = File(...), ledger: UploadFile = File(...)):
    try:
        bank_data = await bank.read(MAX_BYTES + 1)
        ledger_data = await ledger.read(MAX_BYTES + 1)
        return await run_in_threadpool(lambda: response(read_csv(bank_data), read_csv(ledger_data)))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
