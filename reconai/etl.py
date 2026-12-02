"""Validate source data before matching. Amounts use integer minor units."""
from decimal import Decimal, InvalidOperation
import re
import unicodedata

import pandas as pd

REQUIRED = ["id", "date", "amount", "currency", "description", "reference"]
CURRENCIES = {"INR", "USD", "EUR", "GBP"}
MAX_ROWS = 5000


def normalize_text(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def minor_units(raw):
    try:
        value = Decimal(str(raw))
        if not value.is_finite() or abs(value) > Decimal("100000000000"):
            raise ValueError
        rounded = value.quantize(Decimal("0.01"))
        if rounded != value:
            raise ValueError
        return int(rounded * 100)
    except (InvalidOperation, ValueError):
        raise ValueError("Amount must be finite, within bounds and have at most two decimals") from None


def clean(frame):
    if not frame.columns.is_unique or set(REQUIRED) - set(frame.columns):
        raise ValueError("Expected unique columns including " + ", ".join(REQUIRED))
    if not 0 < len(frame) <= MAX_ROWS:
        raise ValueError(f"Expected 1–{MAX_ROWS} rows per source")
    result = frame[REQUIRED].fillna("").astype(str).apply(lambda col: col.str.strip())
    if not result["id"].is_unique or result["id"].eq("").any():
        raise ValueError("IDs must be nonempty and unique within each source")
    if result.apply(lambda col: col.str.len().gt(500).any()).any():
        raise ValueError("Fields must be no longer than 500 characters")
    result["date"] = pd.to_datetime(result["date"], format="ISO8601", errors="raise", utc=True).dt.normalize()
    if result["date"].isna().any():
        raise ValueError("Dates must be valid ISO 8601 values")
    result["cents"] = result.pop("amount").map(minor_units)
    result["currency"] = result["currency"].str.upper()
    if not result["currency"].isin(CURRENCIES).all():
        raise ValueError("Supported currencies are INR, USD, EUR and GBP")
    result["description"] = result["description"].map(normalize_text)
    result["reference"] = result["reference"].str.upper()
    return result.sort_values("id").reset_index(drop=True)
