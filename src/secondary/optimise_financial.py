from pathlib import Path
import json

import duckdb
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

primary = joblib.load(
    ROOT / "models/trained/advanced_xgboost.joblib"
)

secondary = joblib.load(
    ROOT / "models/trained/secondary_catboost.joblib"
)

REVIEW_COST = 10
FALSE_ALERT_COST = 10
RECOVERY_RATE = 0.70
MIN_RETENTION = 0.95

con = duckdb.connect()

source = str(
    ROOT / "data/features/advanced_features.parquet"
)

total = con.execute(
    "SELECT COUNT(*) FROM read_parquet(?)",
    [source]
).fetchone()[0]

df = con.execute("""
    SELECT *
    FROM read_parquet(?)
    ORDER BY transaction_time, transaction_id
    LIMIT ? OFFSET ?
""", [
    source,
    int(total * 0.85) - int(total * 0.70),
    int(total * 0.70)
]).df()

con.close()

X = df[primary["features"]].copy()

for col, mapping in primary["category_maps"].items():
    X[col] = X[col].map(mapping).fillna(-1)

df["primary_risk_score"] = (
    primary["model"].predict_proba(
        X.astype("float32")
    )[:, 1]
)

alerts = df.loc[
    df["primary_risk_score"]
    >= secondary["primary_threshold"]
].copy()

X2 = alerts[secondary["features"]].copy()

for col in X2.columns:
    if col in secondary["categorical_features"]:
        X2[col] = X2[col].fillna("UNKNOWN").astype(str)
    else:
        X2[col] = pd.to_numeric(
            X2[col], errors="coerce"
        ).replace(
            [np.inf, -np.inf], np.nan
        ).astype("float32")

scores = secondary["model"].predict_proba(X2)[:, 1]

y = alerts["fraud_label"].to_numpy()
amount = alerts["amount"].to_numpy()

baseline_tp = int((y == 1).sum())
baseline_fp = int((y == 0).sum())

baseline_value = float(amount[y == 1].sum())

baseline_net = (
    baseline_value * RECOVERY_RATE
    - len(alerts) * REVIEW_COST
    - baseline_fp * FALSE_ALERT_COST
)

results = []

for threshold in np.linspace(0, 1, 1001):

    keep = scores >= threshold

    tp = int(((y == 1) & keep).sum())
    fp = int(((y == 0) & keep).sum())

    detected_value = float(
        amount[(y == 1) & keep].sum()
    )

    net = (
        detected_value * RECOVERY_RATE
        - (tp + fp) * REVIEW_COST
        - fp * FALSE_ALERT_COST
    )

    results.append({
        "threshold": float(threshold),
        "human_reviews": tp + fp,
        "genuine_fraud_retained": tp,
        "false_alerts_retained": fp,
        "additional_fraud_missed": baseline_tp - tp,
        "fraud_retention": tp / baseline_tp,
        "fraud_value_retention": (
            detected_value / baseline_value
        ),
        "additional_missed_value": (
            baseline_value - detected_value
        ),
        "false_alert_reduction": (
            (baseline_fp - fp) / baseline_fp
        ),
        "estimated_net_benefit": net,
        "incremental_benefit": net - baseline_net
    })

eligible = [
    r for r in results
    if r["fraud_retention"] >= MIN_RETENTION
]

best = max(
    eligible,
    key=lambda r: r["estimated_net_benefit"]
)

unconstrained = max(
    results,
    key=lambda r: r["estimated_net_benefit"]
)

report = {
    "status": "SIMULATION_ONLY",
    "dataset": "chronological_validation",
    "primary_model_net_benefit": baseline_net,
    "minimum_fraud_retention": MIN_RETENTION,
    "financially_optimised_policy": best,
    "unconstrained_policy_for_comparison": unconstrained,
    "assumptions": {
        "review_cost": REVIEW_COST,
        "false_alert_cost": FALSE_ALERT_COST,
        "recovery_rate": RECOVERY_RATE
    }
}

pd.DataFrame(results).to_csv(
    ROOT / "reports/secondary_financial_comparison.csv",
    index=False
)

(ROOT / "reports/secondary_financial_policy.json").write_text(
    json.dumps(report, indent=2)
)

print("\nORES SENTINEL - DUAL ML FINANCIAL OPTIMISATION")
print("=" * 60)
print(json.dumps(report, indent=2))
