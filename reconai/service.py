"""Shared application entry point for CSV parsing and reconciliation."""
import csv
from functools import lru_cache
from io import StringIO

import pandas as pd

from .etl import MAX_ROWS
from .matching import reconcile, train

MAX_BYTES = 2 * 1024 * 1024


@lru_cache(maxsize=1)
def trained_model():
    return train()


def read_csv(payload):
    if len(payload) > MAX_BYTES:
        raise ValueError("Each CSV must be 2 MiB or smaller")
    reader = csv.reader(StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    try:
        header = next(reader, [])
        if not header or not all(header) or len(header) != len(set(header)):
            raise ValueError("CSV headers must be nonempty and unique")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"CSV record ending on line {reader.line_num} has the wrong number of fields")
            rows.append(row)
            if len(rows) > MAX_ROWS:
                raise ValueError(f"Each CSV can contain at most {MAX_ROWS} rows")
    except csv.Error:
        raise ValueError(f"Malformed CSV near line {reader.line_num}") from None
    return pd.DataFrame(rows, columns=header)


def export_csv(frame):
    """Escape spreadsheet formula prefixes in untrusted text cells."""
    safe = frame.copy()
    for column in safe.select_dtypes(include=["object", "string"]):
        safe[column] = safe[column].map(
            lambda value: "'" + value if isinstance(value, str) and
            (value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@")))
            else value
        )
    return safe.to_csv(index=False, lineterminator="\n")


def run(bank, ledger):
    return reconcile(bank, ledger, model=trained_model())
