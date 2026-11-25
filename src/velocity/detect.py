from pathlib import Path
import json
import time
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
start = time.perf_counter()

con = duckdb.connect()
con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

v = con.execute("""
    SELECT
        v.*,
        b.amount,
        b.amount_mean_ratio,
        b.hours_since_last_transaction,
        b.prior_count
    FROM read_parquet(?) v
    JOIN read_parquet(?) b
        USING (transaction_id)
    ORDER BY v.transaction_time, v.transaction_id
""", [
    str(ROOT / "data/features/velocity_features.parquet"),
    str(ROOT / "data/features/behavioural_profiles.parquet")
]).df()

con.close()

assert v["transaction_id"].is_unique

# Compare recent activity with the preceding,
# non-overlapping observation period.

v["frequency_acceleration"] = (
    v["count_10m"] * 5
    / (v["count_1h"] - v["count_10m"]).clip(lower=1)
)

v["spending_acceleration"] = (
    v["spend_1h"].fillna(0) * 23
    / (
        v["spend_24h"].fillna(0)
        - v["spend_1h"].fillna(0)
    ).clip(lower=1)
)

# Thresholds are derived exclusively from training data.

train = v.iloc[:int(len(v) * 0.70)]
train = train.loc[train["entity_available"]]

thresholds = {}

def threshold(column, percentile, minimum=1):
    value = train[column].dropna().quantile(percentile)

    if not np.isfinite(value):
        raise ValueError(f"No valid threshold: {column}")

    result = max(float(value), minimum)
    thresholds[column] = result
    return result

s = v[["transaction_id", "transaction_time"]].copy()

# A. Transaction frequency

s["V01"] = v["count_1m"] >= threshold("count_1m", .99, 2)
s["V02"] = v["count_10m"] >= threshold("count_10m", .99, 2)
s["V03"] = v["count_1h"] >= threshold("count_1h", .95, 3)
s["V04"] = v["count_24h"] >= threshold("count_24h", .99)
s["V05"] = v["count_7d"] >= threshold("count_7d", .99)

# B. Repeated transaction amounts

s["V06"] = v["repeated_amount_1m"] >= threshold(
    "repeated_amount_1m", .99, 2
)

s["V07"] = v["repeated_amount_10m"] >= threshold(
    "repeated_amount_10m", .99, 2
)

s["V08"] = v["repeated_amount_1h"] >= threshold(
    "repeated_amount_1h", .99, 3
)

# C. Financial velocity

s["V09"] = v["spend_10m"] >= threshold("spend_10m", .99)
s["V10"] = v["spend_1h"] >= threshold("spend_1h", .99)
s["V11"] = v["spend_24h"] >= threshold("spend_24h", .99)

# D. Acceleration and product diversity

s["V12"] = (
    (v["frequency_acceleration"] >= threshold(
        "frequency_acceleration", .99, 3
    ))
    & (v["count_10m"] >= 3)
)

s["V13"] = (
    (v["spending_acceleration"] >= threshold(
        "spending_acceleration", .99, 3
    ))
    & (v["count_1h"] >= 3)
)

s["V14"] = v["products_10m"] >= threshold(
    "products_10m", .99, 2
)

s["V15"] = v["products_1h"] >= threshold(
    "products_1h", .99, 3
)

# E. Compound intelligence

frequency = s[["V01", "V02", "V03", "V04", "V05"]].any(axis=1)
repetition = s[["V06", "V07", "V08"]].any(axis=1)
financial = s[["V09", "V10", "V11"]].any(axis=1)
acceleration = s[["V12", "V13"]].any(axis=1)
diversity = s[["V14", "V15"]].any(axis=1)

s["V16"] = frequency & (v["amount_mean_ratio"] >= 3)
s["V17"] = frequency & repetition
s["V18"] = frequency & diversity

# A short activity burst after limited recent activity.
# This is a proxy for reactivation, not proof of dormancy.

s["V19"] = (
    (v["prior_count"] >= 10)
    & (v["count_10m"] >= 2)
    & (v["count_7d"] == v["count_10m"])
)

s["velocity_categories_triggered"] = (
    frequency.astype(int)
    + repetition.astype(int)
    + financial.astype(int)
    + acceleration.astype(int)
    + diversity.astype(int)
)

s["V20"] = s["velocity_categories_triggered"] >= 3

s["entity_available"] = v["entity_available"]

rules = [f"V{i:02d}" for i in range(1, 21)]

s[rules] = s[rules].fillna(False).astype(bool)
s.loc[~s["entity_available"], rules] = False

s.loc[
    ~s["entity_available"],
    "velocity_categories_triggered"
] = 0

output = ROOT / "data/features/velocity_signals.parquet"

con = duckdb.connect()
con.register("signals", s)

con.execute("""
    COPY signals TO ?
    (FORMAT PARQUET, COMPRESSION ZSTD)
""", [str(output)])

con.close()

report = {
    "status": "DEVELOPMENT_ONLY",
    "transactions": len(s),
    "training_records_with_entity": len(train),
    "conditions": len(rules),
    "thresholds": thresholds,
    "elapsed_seconds": round(time.perf_counter() - start, 2)
}

(ROOT / "reports/velocity/detection_policy.json").write_text(
    json.dumps(report, indent=2)
)

print("\nORES SENTINEL - VELOCITY DETECTION")
print("=" * 65)
print(json.dumps(report, indent=2))

print("\nSIGNAL COVERAGE")

for rule in rules:
    count = int(s[rule].sum())
    print(f"{rule}: {count:>8,} ({count / len(s):.2%})")

print("\nVELOCITY CATEGORY DISTRIBUTION")
print(
    s["velocity_categories_triggered"]
    .value_counts()
    .sort_index()
    .to_string()
)

print(f"\nSaved: {output}")
