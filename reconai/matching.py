"""Conservative staged one-to-one matching with abstention."""
from collections import defaultdict

import numpy as np
import pandas as pd
from rapidfuzz.fuzz import token_set_ratio
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .etl import clean
from .synthetic import generate

MATCH_COLUMNS = ["bank_id", "ledger_id", "method", "score", "delta_cents", "currency"]
ISSUE_COLUMNS = ["kind", "source", "id", "currency", "cents", "detail"]
DUPLICATE_KEY = ["date", "cents", "currency", "description", "reference"]


def deduplicate(frame):
    # Only strong, nonempty-reference duplicates are automatically excluded.
    duplicate = frame.reference.ne("") & frame.duplicated(DUPLICATE_KEY)
    return frame[~duplicate], frame[duplicate]


def candidates(bank, ledger):
    buckets = defaultdict(list)
    refs = defaultdict(list)
    for row in ledger.itertuples(index=False):
        buckets[row.currency, row.date.toordinal()].append(row)
        if row.reference:
            refs[row.currency, row.reference].append(row)
    inspected = yielded = 0
    for b in bank.itertuples(index=False):
        options = {row.id: row for row in refs[b.currency, b.reference]} if b.reference else {}
        for day in range(b.date.toordinal() - 3, b.date.toordinal() + 4):
            for row in buckets[b.currency, day]:
                inspected += 1
                if inspected > 750_000:
                    raise ValueError("Candidate search is too dense. Reconcile smaller date batches.")
                if abs(b.cents - row.cents) <= max(100, .08 * max(abs(b.cents), abs(row.cents))):
                    options[row.id] = row
        for l in options.values():
            if b.reference and l.reference and b.reference != l.reference:
                continue
            yielded += 1
            if yielded > 100_000:
                raise ValueError("Too many candidate pairs. Reconcile smaller date batches.")
            yield b, l, features(b, l)


def features(b, l):
    return (
        int(bool(b.reference) and b.reference == l.reference),
        abs((b.date - l.date).days),
        int(b.cents == l.cents),
        abs(b.cents - l.cents) / max(100, abs(b.cents), abs(l.cents)),
        token_set_ratio(b.description, l.description) / 100,
    )


def train(seeds=(11, 12, 13, 14, 15)):
    x, y = [], []
    for seed in seeds:
        bank, ledger, truth = generate(seed)
        for b, l, f in candidates(deduplicate(clean(bank))[0], clean(ledger)):
            x.append(f)
            y.append((b.id, l.id) in truth)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(x, y)


def select(edges, used_b, used_l, margin):
    by_bank, by_ledger = defaultdict(list), defaultdict(list)
    for score, b, l in edges:
        if b.id not in used_b and l.id not in used_l:
            by_bank[b.id].append((score, l.id))
            by_ledger[l.id].append((score, b.id))
    for score, b, l in sorted(edges, key=lambda edge: (-edge[0], edge[1].id, edge[2].id)):
        if b.id in used_b or l.id in used_l:
            continue
        if any(any(other != target and score - value <= margin + 1e-9 for value, other in options)
               for options, target in ((by_bank[b.id], l.id), (by_ledger[l.id], b.id))):
            continue
        used_b.add(b.id)
        used_l.add(l.id)
        yield score, b, l


def detect_anomalies(frame):
    results = []
    for _, group in frame.groupby("currency"):
        if len(group) < 30:
            continue
        magnitude = np.log1p(group.cents.abs().to_numpy())
        weekday = group.date.dt.day_of_week.to_numpy()
        x = np.column_stack((magnitude, np.sign(group.cents), weekday))
        flags = IsolationForest(contamination=.025, random_state=42, n_jobs=1).fit_predict(x)
        results.extend(group.loc[flags == -1].itertuples(index=False))
    return results


def reconcile(bank, ledger, model=None):
    bank, dup_b = deduplicate(clean(bank))
    ledger, dup_l = deduplicate(clean(ledger))
    model = train() if model is None else model
    pairs = list(candidates(bank, ledger))
    exact, fuzzy, ml = [], [], []
    for b, l, (ref, days, same_amount, relative, similarity) in pairs:
        if ref and days <= 3:
            exact.append((1., b, l))
        elif same_amount and days <= 2 and similarity >= .75:
            fuzzy.append((.8 * similarity + .2 * (1 - days / 3), b, l))
    used_b, used_l, matches, issues = set(), set(), [], []

    def record(method, edges, margin):
        for score, b, l in select(edges, used_b, used_l, margin):
            delta = b.cents - l.cents
            matches.append((b.id, l.id, method, score, delta, b.currency))
            if delta:
                issues.append(("amount_discrepancy", "bank", b.id, b.currency, delta, l.id))

    record("exact_reference", exact, 0)
    record("fuzzy", fuzzy, .04)
    remaining = [(b, l, f) for b, l, f in pairs if b.id not in used_b and l.id not in used_l]
    if remaining:
        probabilities = model.predict_proba([f for _, _, f in remaining])[:, 1]
        ml = [(float(p), b, l) for p, (b, l, _) in zip(probabilities, remaining) if p >= .80]
    record("ml", ml, .05)

    for source, frame, duplicates, used in (("bank", bank, dup_b, used_b), ("ledger", ledger, dup_l, used_l)):
        for row in duplicates.itertuples(index=False):
            issues.append(("duplicate", source, row.id, row.currency, row.cents, "Repeated source signature"))
        for row in frame[~frame.id.isin(used)].itertuples(index=False):
            issues.append(("unmatched", source, row.id, row.currency, row.cents, "No confident counterpart"))
        for row in detect_anomalies(frame):
            issues.append(("anomaly", source, row.id, row.currency, row.cents, "Isolation Forest review flag"))
    return pd.DataFrame(matches, columns=MATCH_COLUMNS), pd.DataFrame(issues, columns=ISSUE_COLUMNS)
