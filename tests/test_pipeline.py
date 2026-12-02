import pandas as pd
import pytest

from reconai.etl import clean
from reconai.matching import detect_anomalies
from reconai.service import export_csv, read_csv, run
from reconai.synthetic import generate


def test_demo_round_trip_and_issue_types():
    bank, ledger, truth = generate()
    matches, issues = run(read_csv(bank.to_csv(index=False).encode()), ledger)
    predicted = set(zip(matches.bank_id, matches.ledger_id))
    assert len(predicted & truth) > .75 * len(truth)
    assert matches.bank_id.is_unique and matches.ledger_id.is_unique
    assert set(matches.method) == {"exact_reference", "fuzzy", "ml"}
    assert set(issues.kind) == {"duplicate", "unmatched", "anomaly", "amount_discrepancy"}
    assert matches.delta_cents.ne(0).any()
    assert "D2" in set(issues.loc[issues.kind == "duplicate", "id"])


@pytest.mark.parametrize("column, bad", [("amount", "0.001"), ("amount", "Infinity"),
                                         ("currency", "JPY"), ("date", ""), ("id", "")])
def test_invalid_fields(column, bad):
    bank, _, _ = generate(size=12)
    bank[column] = bank[column].astype(str)
    bank.loc[0, column] = bad
    with pytest.raises(ValueError):
        clean(bank)


def test_exact_cents_and_normalization():
    frame = pd.DataFrame([["001", "2026-10-02", "-10.21", " inr ", "Cedar-Telecom!", " a "]],
                         columns=["id", "date", "amount", "currency", "description", "reference"])
    row = clean(frame).iloc[0]
    assert (row.id, row.cents, row.currency, row.description, row.reference) == (
        "001", -1021, "INR", "cedar telecom", "A")
    assert detect_anomalies(clean(frame)) == []


def test_csv_rejects_duplicate_header_and_escapes_formula_cells():
    with pytest.raises(ValueError, match="unique"):
        read_csv(b"id,id\na,b\n")
    assert export_csv(pd.DataFrame({"id": ["=2+2"], "cents": [-123]})) == "id,cents\n'=2+2,-123\n"


def test_tie_abstains_and_currencies_do_not_mix():
    bank, ledger, _ = generate(size=12)
    bank = bank.loc[bank.id == "B3"].copy()
    ledger = ledger.loc[ledger.id == "L3"].copy()
    ledger = pd.concat([ledger, ledger.assign(id="ALT", description=ledger.description + " copy")],
                       ignore_index=True)
    matches, issues = run(bank, ledger)
    assert matches.empty
    assert issues.kind.eq("unmatched").all()
    matches, _ = run(bank, ledger.iloc[:1].assign(currency="EUR"))
    assert matches.empty
