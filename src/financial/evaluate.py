from pathlib import Path
import json
import time
import duckdb
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
start = time.perf_counter()

con = duckdb.connect()
con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

source = str(ROOT / "data/features/advanced_features.parquet")

primary = joblib.load(
    ROOT / "models/trained/advanced_xgboost.joblib"
)

policy = json.loads(
    (ROOT / "reports/recommended_policy.json").read_text()
)

primary_threshold = policy["recommended_policy"]["threshold"]

total = con.execute(
    "SELECT COUNT(*) FROM read_parquet(?)",
    [source]
).fetchone()[0]

lo = int(total * .70)
hi = int(total * .85)

df = con.execute("""
    SELECT *
    FROM read_parquet(?)
    ORDER BY transaction_time, transaction_id
    LIMIT ? OFFSET ?
""", [source, hi - lo, lo]).df()

X = df[primary["features"]].copy()

for col, mapping in primary["category_maps"].items():
    X[col] = X[col].map(mapping).fillna(-1)

scores = primary["model"].predict_proba(
    X.astype("float32")
)[:, 1]

population = df[[
    "transaction_id",
    "fraud_label",
    "amount"
]].copy()

population["primary_risk_score"] = scores
population["primary_alert"] = scores >= primary_threshold

del df, X

con.register("population", population)

r = con.execute("""
    SELECT
        p.*,
        b.* EXCLUDE (transaction_id, transaction_time),
        v.* EXCLUDE (transaction_id, transaction_time),
        f.* EXCLUDE (transaction_id, transaction_time)
    FROM population p
    JOIN read_parquet(?) b USING (transaction_id)
    JOIN read_parquet(?) v USING (transaction_id)
    JOIN read_parquet(?) f USING (transaction_id)
""", [
    str(ROOT / "data/features/behavioural_signals.parquet"),
    str(ROOT / "data/features/velocity_signals.parquet"),
    str(ROOT / "data/features/financial_signals.parquet")
]).df()

con.close()

assert len(r) == hi - lo
assert r["transaction_id"].is_unique

fraud = r["fraud_label"].to_numpy() == 1
primary_alert = r["primary_alert"].to_numpy()
amount = r["amount"].to_numpy()

n = len(r)
baseline_fraud = int((fraud & primary_alert).sum())
baseline_alerts = int(primary_alert.sum())
missed_fraud = int((fraud & ~primary_alert).sum())

print("\nORES SENTINEL - INCREMENTAL FRAUD DISCOVERY")
print("=" * 70)
print(f"Validation transactions: {n:,}")
print(f"Total fraud: {fraud.sum():,}")
print(f"Primary alerts: {baseline_alerts:,}")
print(f"Primary fraud detected: {baseline_fraud:,}")
print(f"Primary fraud missed: {missed_fraud:,}")

# Ensure we are comparing against the established baseline.

assert baseline_alerts == 3636, "Primary alert baseline changed"
assert baseline_fraud == 1653, "Primary fraud baseline changed"

results = []

def evaluate(name, signal):

    signal = np.asarray(signal, dtype=bool)

    additional = signal & ~primary_alert

    new_tp = int((additional & fraud).sum())
    new_fp = int((additional & ~fraud).sum())

    additional_value = float(
        amount[additional & fraud].sum()
    )

    combined = primary_alert | signal

    # Same hypothetical economics as earlier experiments.

    incremental_benefit = (
        additional_value * .70
        - (new_tp + new_fp) * 10
        - new_fp * 10
    )

    results.append({
        "signal": name,
        "standalone_alerts": int(signal.sum()),
        "standalone_fraud": int((signal & fraud).sum()),
        "already_detected_fraud": int(
            (signal & fraud & primary_alert).sum()
        ),
        "new_fraud": new_tp,
        "new_false_alerts": new_fp,
        "new_alerts": new_tp + new_fp,
        "new_precision_pct": round(
            100 * new_tp / max(new_tp + new_fp, 1), 2
        ),
        "missed_fraud_recovered_pct": round(
            100 * new_tp / missed_fraud, 2
        ),
        "combined_recall_pct": round(
            100 * (combined & fraud).sum() / fraud.sum(), 2
        ),
        "combined_alert_rate_pct": round(
            100 * combined.mean(), 2
        ),
        "additional_fraud_value": round(additional_value, 2),
        "incremental_benefit": round(incremental_benefit, 2)
    })

for prefix, count in [("B", 15), ("V", 20), ("F", 20)]:

    for i in range(1, count + 1):

        rule = f"{prefix}{i:02d}"
        evaluate(rule, r[rule])

# Evaluate cross-module compound conditions.

b = r["behavioural_categories_triggered"]
v = r["velocity_categories_triggered"]

evaluate("Behavioural_2plus", b >= 2)
evaluate("Velocity_2plus", v >= 2)
evaluate("Velocity_3plus", v >= 3)

evaluate("Behavioural_AND_Velocity", (b >= 1) & (v >= 1))
evaluate("Combined_3plus", (b + v) >= 3)
evaluate("Combined_4plus", (b + v) >= 4)
evaluate("Combined_5plus", (b + v) >= 5)

f = r["financial_categories_triggered"]

evaluate("Financial_2plus", f >= 2)
evaluate("Financial_3plus", f >= 3)

evaluate("Financial_AND_Behavioural",
         (f >= 1) & (b >= 1))

evaluate("Financial_AND_Velocity",
         (f >= 1) & (v >= 1))

evaluate("All_Three_Modules",
         (f >= 1) & (b >= 1) & (v >= 1))

evaluate("Total_Categories_3plus", (b + v + f) >= 3)
evaluate("Total_Categories_4plus", (b + v + f) >= 4)
evaluate("Total_Categories_5plus", (b + v + f) >= 5)
evaluate("Total_Categories_6plus", (b + v + f) >= 6)

table = pd.DataFrame(results)

table = table.sort_values(
    "incremental_benefit",
    ascending=False
)

table.to_csv(
    ROOT / "reports/financial/incremental_evaluation.csv",
    index=False
)

columns = [
    "signal",
    "new_fraud",
    "new_false_alerts",
    "new_precision_pct",
    "combined_recall_pct",
    "combined_alert_rate_pct",
    "additional_fraud_value",
    "incremental_benefit"
]

print("\nTOP 15 CONDITIONS BY ESTIMATED FINANCIAL BENEFIT")
print(table[columns].head(15).to_string(index=False))

print("\nTOP 10 CONDITIONS BY ADDITIONAL FRAUD DETECTED")

print(
    table.sort_values("new_fraud", ascending=False)
    [columns].head(10).to_string(index=False)
)

print("\nFINANCIAL CONDITIONS")

print(
    table.loc[
        table["signal"].str.match(r"^F[0-9]{2}$"),
        columns
    ].to_string(index=False)
)

print("\nCROSS-MODULE COMPOUND CONDITIONS")

print(
    table.loc[
        table["signal"].str.contains("_"),
        columns
    ].to_string(index=False)
)

print(f"\nElapsed: {time.perf_counter() - start:.2f}s")
print("Status: DEVELOPMENT_VALIDATION_ONLY")
