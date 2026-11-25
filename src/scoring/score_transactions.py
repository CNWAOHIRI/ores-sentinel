from pathlib import Path
import argparse
import json
import time

import duckdb
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DB = ROOT / "data/processed/sentinel.duckdb"
DATA = ROOT / "data/features/advanced_features.parquet"
MODEL = ROOT / "models/trained/advanced_xgboost.joblib"
REPORT = ROOT / "reports/scored_transactions.json"

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=1000)
args = parser.parse_args()

if args.count < 1 or args.count > 88581:
    parser.error("--count must be between 1 and 88581")

print("Loading trained fraud model...", flush=True)

bundle = joblib.load(MODEL)

model = bundle["model"]
features = bundle["features"]
threshold = bundle["threshold"]
category_maps = bundle["category_maps"]

con = duckdb.connect(str(DB), read_only=True)
con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")

print("Retrieving transactions...", flush=True)

df = con.execute("""
SELECT * EXCLUDE (fraud_label)
FROM read_parquet(?)
ORDER BY transaction_time DESC, transaction_id DESC
LIMIT ?
""", [str(DATA), args.count]).df()

con.close()

df = df.sort_values(
    ["transaction_time", "transaction_id"]
).reset_index(drop=True)

for col, mapping in category_maps.items():
    df[col] = df[col].map(mapping).fillna(-1)

X = df[features].astype("float32")

print(f"Scoring {len(X):,} transactions...", flush=True)

start = time.perf_counter()

scores = model.predict_proba(X)[:, 1]

elapsed = time.perf_counter() - start

records = []

for i, score in enumerate(scores):

    if score >= threshold:
        decision = "REVIEW"
    else:
        decision = "PASS"

    records.append({
        "transaction_id": int(
            df.iloc[i]["transaction_id"]
        ),
        "amount": round(float(
            df.iloc[i]["amount"]
        ), 2),
        "risk_score": round(float(score) * 100, 2),
        "decision": decision
    })

flagged = [
    r for r in records
    if r["decision"] == "REVIEW"
]

flagged.sort(
    key=lambda r: r["risk_score"],
    reverse=True
)

summary = {
    "transactions_processed": len(records),
    "flagged_for_review": len(flagged),
    "passed_screening": len(records) - len(flagged),
    "flagged_value": round(
        sum(r["amount"] for r in flagged), 2
    ),
    "review_threshold": round(threshold * 100, 4),
    "scoring_seconds": round(elapsed, 4),
    "average_batch_scoring_ms": round(
        elapsed * 1000 / len(records), 4
    )
}

REPORT.write_text(
    json.dumps({
        "summary": summary,
        "transactions": records
    }, indent=2)
)

print("\nORES SENTINEL - SCORING REPORT")
print("=" * 60)
print(json.dumps(summary, indent=2))

print("\nTOP 10 PRIORITY INVESTIGATIONS")
print("=" * 60)

for record in flagged[:10]:
    print(
        f"TX {record['transaction_id']} | "
        f"Amount: {record['amount']:,.2f} | "
        f"Risk: {record['risk_score']:.2f}/100 | "
        f"{record['decision']}"
    )

print(f"\nReport saved to: {REPORT}")
