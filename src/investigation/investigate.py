from pathlib import Path
import argparse
import json

import duckdb
import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/features/advanced_features.parquet"
MODEL = ROOT / "models/trained/advanced_xgboost.joblib"
POLICY = ROOT / "reports/recommended_policy.json"
REPORTS = ROOT / "reports/investigations"

REPORTS.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--id", type=int, required=True)
args = parser.parse_args()

print("Loading fraud intelligence model...", flush=True)

bundle = joblib.load(MODEL)
model = bundle["model"]
features = bundle["features"]

policy = json.loads(POLICY.read_text())
threshold = policy["recommended_policy"]["threshold"]

con = duckdb.connect()
con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")

print("Retrieving transaction evidence...", flush=True)

df = con.execute("""
SELECT * EXCLUDE (fraud_label)
FROM read_parquet(?)
WHERE transaction_id = ?
""", [str(DATA), args.id]).df()

if df.empty:
    raise SystemExit("Transaction not found.")

raw = df.iloc[0].copy()

history = con.execute("""
SELECT
    COUNT(*) AS previous_matching_transactions,
    ROUND(AVG(amount), 2) AS average_amount,
    ROUND(MAX(amount), 2) AS maximum_amount,
    COUNT(*) FILTER (
        WHERE transaction_time >= ? - 86400
    ) AS matching_transactions_last_24h
FROM read_parquet(?)
WHERE card1 = ?
AND card2 = ?
AND transaction_time < ?
""", [
    int(raw["transaction_time"]),
    str(DATA),
    float(raw["card1"]),
    float(raw["card2"]),
    int(raw["transaction_time"])
]).df()

con.close()

for col, mapping in bundle["category_maps"].items():
    df[col] = df[col].map(mapping).fillna(-1)

X = df[features].astype("float32")

score = float(model.predict_proba(X)[0, 1])

print("Calculating individual SHAP contributions...",
      flush=True)

booster = model.get_booster()[
    :model.best_iteration + 1
]

explainer = shap.TreeExplainer(booster)
values = np.asarray(
    explainer.shap_values(X)
).reshape(-1)

indices = np.argsort(np.abs(values))[::-1][:10]

contributions = []

for idx in indices:
    feature = features[idx]
    contribution = float(values[idx])
    original = raw[feature]

    if pd.isna(original):
        original = None
    elif isinstance(original, np.generic):
        original = original.item()

    contributions.append({
        "feature": feature,
        "observed_value": original,
        "shap_contribution": round(contribution, 6),
        "direction": (
            "INCREASES_MODEL_SCORE"
            if contribution > 0
            else "DECREASES_MODEL_SCORE"
        )
    })

evidence = {
    "transaction_id": args.id,
    "amount": float(raw["amount"]),
    "product": str(raw["product"]),
    "card_type": str(raw["card_type"]),
    "card_network": str(raw["card_network"]),
    "identity_available": bool(raw["has_identity"]),
    "risk_score": round(score * 100, 4),
    "review_threshold": threshold * 100,
    "policy_status": "SIMULATION_ONLY",
    "decision": (
        "REVIEW" if score >= threshold else "PASS"
    ),
    "historical_evidence": json.loads(
        history.iloc[0].to_json()
    ),
    "model_explanations": contributions,
    "limitations": [
        "Risk score is not a calibrated probability.",
        "SHAP contributions are in model log-odds units.",
        "Anonymised features have limited interpretation.",
        "Matching card attributes do not prove identity.",
        "A review recommendation is not proof of fraud.",
        "Historical replay is not live payment processing."
    ]
}

output = REPORTS / f"{args.id}_evidence.json"

output.write_text(
    json.dumps(evidence, indent=2),
    encoding="utf-8"
)

print("\nORES SENTINEL - INVESTIGATION EVIDENCE")
print(json.dumps(evidence, indent=2))
print(f"\nEvidence saved to: {output}")
