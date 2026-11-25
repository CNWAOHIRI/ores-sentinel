from pathlib import Path
import argparse
import json

import duckdb
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/features/advanced_features.parquet"
MODEL = ROOT / "models/trained/advanced_xgboost.joblib"
REPORTS = ROOT / "reports"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--review-cost", type=float, default=5
)
parser.add_argument(
    "--false-alert-cost", type=float, default=10
)
parser.add_argument(
    "--recovery-rate", type=float, default=0.70
)
parser.add_argument(
    "--max-alert-rate", type=float, default=0.05
)

args = parser.parse_args()

if not 0 <= args.recovery_rate <= 1:
    parser.error("Recovery rate must be between 0 and 1")

if not 0 <= args.max_alert_rate <= 1:
    parser.error("Max alert rate must be between 0 and 1")

if args.review_cost < 0 or args.false_alert_cost < 0:
    parser.error("Costs must be non-negative")

print("Loading trained model...", flush=True)

bundle = joblib.load(MODEL)
model = bundle["model"]
features = bundle["features"]

con = duckdb.connect()
con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")

print("Retrieving validation portfolio...", flush=True)

# Use the same chronological boundaries as training.
n = con.execute(
    "SELECT COUNT(*) FROM read_parquet(?)",
    [str(DATA)]
).fetchone()[0]

def boundary(offset):
    return con.execute("""
        SELECT transaction_time
        FROM read_parquet(?)
        ORDER BY transaction_time, transaction_id
        LIMIT 1 OFFSET ?
    """, [str(DATA), offset]).fetchone()[0]

cut1 = boundary(int(n * 0.70))
cut2 = boundary(int(n * 0.85))

df = con.execute("""
    SELECT *
    FROM read_parquet(?)
    WHERE transaction_time >= ?
      AND transaction_time < ?
""", [str(DATA), cut1, cut2]).df()

con.close()

for col, mapping in bundle["category_maps"].items():
    df[col] = df[col].map(mapping).fillna(-1)

X = df[features].astype("float32")

print("Generating risk scores...", flush=True)

scores = model.predict_proba(X)[:, 1]
actual = df["fraud_label"].to_numpy()
amounts = df["amount"].to_numpy()

results = []

thresholds = sorted(set(
    np.arange(0.05, 1.00, 0.05).tolist()
    + [bundle["threshold"], 1.01]
))

for threshold in thresholds:

    flagged = scores >= threshold

    tp = int(np.sum(flagged & (actual == 1)))
    fp = int(np.sum(flagged & (actual == 0)))
    fn = int(np.sum(~flagged & (actual == 1)))

    detected_value = float(
        amounts[flagged & (actual == 1)].sum()
    )

    missed_value = float(
        amounts[~flagged & (actual == 1)].sum()
    )

    alerts = tp + fp
    alert_rate = alerts / len(actual)

    review_cost = alerts * args.review_cost

    false_alert_cost = (
        fp * args.false_alert_cost
    )

    estimated_recovery = (
        detected_value * args.recovery_rate
    )

    net_benefit = (
        estimated_recovery
        - review_cost
        - false_alert_cost
    )

    results.append({
        "threshold": float(threshold),
        "alerts": alerts,
        "alert_rate": alert_rate,
        "fraud_detected": tp,
        "fraud_missed": fn,
        "false_alerts": fp,
        "precision": tp / max(alerts, 1),
        "recall": tp / max(tp + fn, 1),
        "detected_value": round(detected_value, 2),
        "missed_value": round(missed_value, 2),
        "review_cost": round(review_cost, 2),
        "false_alert_cost": round(false_alert_cost, 2),
        "estimated_recovery": round(
            estimated_recovery, 2
        ),
        "estimated_net_benefit": round(
            net_benefit, 2
        ),
        "within_capacity": bool(
            alert_rate <= args.max_alert_rate
        )
    })

comparison = pd.DataFrame(results)

eligible = comparison[
    comparison["within_capacity"]
]

best = eligible.sort_values(
    "estimated_net_benefit",
    ascending=False
).iloc[0]

comparison.to_csv(
    REPORTS / "policy_comparison.csv",
    index=False
)

policy = {
    "status": "SIMULATION_ONLY",
    "dataset": "chronological_validation",
    "transactions": len(df),
    "assumptions": vars(args),
    "recommended_policy": json.loads(
        best.to_json()
    )
}

(REPORTS / "recommended_policy.json").write_text(
    json.dumps(policy, indent=2)
)

print("\nORES SENTINEL - POLICY SIMULATION")
print("=" * 65)

print(comparison[[
    "threshold",
    "alerts",
    "fraud_detected",
    "false_alerts",
    "detected_value",
    "estimated_net_benefit",
    "within_capacity"
]].round(4).to_string(index=False))

print("\nRECOMMENDED OPERATING POLICY")
print(json.dumps(policy, indent=2))

print("\nReports saved to:", REPORTS)
