"""Export reproducible CSV inputs and expected match labels."""
from pathlib import Path

import pandas as pd

from .synthetic import generate


if __name__ == "__main__":
    output = Path("artifacts") / "demo"
    output.mkdir(parents=True, exist_ok=True)
    bank, ledger, truth = generate()
    bank.to_csv(output / "bank.csv", index=False)
    ledger.to_csv(output / "ledger.csv", index=False)
    pd.DataFrame(sorted(truth), columns=["bank_id", "ledger_id"]).to_csv(
        output / "ground_truth.csv", index=False)
    print(f"Wrote labeled demo files to {output}")
