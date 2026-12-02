"""Generate independent, reproducible reconciliation scenarios."""
import numpy as np
import pandas as pd

VENDORS = ("Aster Cloud", "Lotus Freight", "Cedar Telecom", "Orchid Supplies",
           "Meridian Services", "Blue Harbor", "Silver Oak", "Delta Systems")


def generate(seed=42, size=240):
    rng = np.random.default_rng(seed)
    bank, ledger, truth = [], [], set()
    for i in range(size):
        vendor = str(rng.choice(VENDORS))
        date = pd.Timestamp("2026-10-01") + pd.Timedelta(days=int(rng.integers(0, 22)))
        amount = round(float(rng.lognormal(8, 1.1)), 2)
        currency = "USD" if i % 19 == 0 else "INR"
        if i % 23 == 0:
            amount = -amount
        ref = f"INV-{seed}-{i:05}"
        b = (f"B{i}", date, amount, currency, vendor + " invoice", ref)
        mode = i % 12
        if mode != 0:
            bank.append(b)
        if mode != 1:
            ledger.append((
                f"L{i}", date + pd.Timedelta(days=mode % 3 if mode >= 4 else 0),
                round(amount * (1.04 if mode in (7, 8) else 1), 2), currency,
                vendor.replace(" ", "-") + (" settlement" if mode >= 6 else " invoice"),
                ref if mode < 5 or mode == 7 else "",
            ))
        if mode not in (0, 1):
            truth.add((f"B{i}", f"L{i}"))
        if mode == 2:
            bank.append((f"D{i}", *b[1:]))
    columns = ["id", "date", "amount", "currency", "description", "reference"]
    # Shuffle independently so row order carries no correspondence.
    return (*(pd.DataFrame(rows, columns=columns).sample(frac=1, random_state=seed)
              .reset_index(drop=True) for rows in (bank, ledger)), truth)
