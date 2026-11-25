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

df = con.execute("""
    SELECT
        f.*,
        b.behavioural_categories_triggered,
        v.velocity_categories_triggered,
        v.V06,
        v.V07,
        v.V08,
        v.V19,
        p.hours_since_last_transaction

    FROM read_parquet(?) f

    JOIN read_parquet(?) b USING (transaction_id)
    JOIN read_parquet(?) v USING (transaction_id)
    JOIN read_parquet(?) p USING (transaction_id)

    ORDER BY f.transaction_time, f.transaction_id
""", [
    str(ROOT / "data/features/financial_features.parquet"),
    str(ROOT / "data/features/behavioural_signals.parquet"),
    str(ROOT / "data/features/velocity_signals.parquet"),
    str(ROOT / "data/features/behavioural_profiles.parquet")
]).df()

con.close()

assert df["transaction_id"].is_unique

train = df.iloc[:int(len(df) * .70)]
history = train.loc[
    train["sufficient_financial_history"]
]

thresholds = {}

def threshold(column, q, population=history):

    value = float(population[column].dropna().quantile(q))

    if not np.isfinite(value):
        raise ValueError(f"Invalid threshold: {column}")

    thresholds[f"{column}_p{int(q*100)}"] = value

    return value

median95 = threshold("median_amount_ratio", .95)
median99 = threshold("median_amount_ratio", .99)

p95_extreme = threshold("historical_p95_ratio", .99)
p99_extreme = threshold("historical_p99_ratio", .99)

robust99 = threshold("robust_deviation", .99)

peer_median99 = threshold("peer_median_ratio", .99)
peer_robust99 = threshold("peer_robust_deviation", .99)

high_value = threshold("amount", .99, train)

# Historical spending variability

df["relative_iqr"] = (
    df["historical_iqr"]
    / df["historical_median"].replace(0, np.nan)
)

low_variability = float(
    df.iloc[:len(train)]
    .loc[train["sufficient_financial_history"],
         "relative_iqr"]
    .dropna()
    .quantile(.25)
)

thresholds["relative_iqr_p25"] = low_variability

h = df["sufficient_financial_history"]
b = df["behavioural_categories_triggered"]
v = df["velocity_categories_triggered"]

s = df[["transaction_id", "transaction_time"]].copy()

# A. Historical financial deviations

s["F01"] = h & (
    df["median_amount_ratio"] >= median99
)

s["F02"] = h & (
    df["historical_p95_ratio"] >= p95_extreme
)

s["F03"] = h & (
    df["historical_p99_ratio"] >= p99_extreme
)

s["F04"] = h & (
    df["robust_deviation"] >= robust99
)

s["F05"] = (
    h
    & (df["relative_iqr"] <= low_variability)
    & (df["median_amount_ratio"] >= median95)
)

# B. Peer-group financial deviations

s["F06"] = (
    df["peer_median_ratio"] >= peer_median99
)

s["F07"] = (
    df["peer_p99_ratio"] > 1
)

s["F08"] = (
    df["peer_robust_deviation"] >= peer_robust99
)

historical = s[
    ["F01", "F02", "F03", "F04", "F05"]
].any(axis=1)

peer = s[
    ["F06", "F07", "F08"]
].any(axis=1)

s["F09"] = historical & peer

# C. Financial exposure

s["F10"] = df["amount"] >= high_value

# D. Cross-module financial intelligence

s["F11"] = historical & (v >= 1)

s["F12"] = historical & (b >= 1)

repetition = df[
    ["V06", "V07", "V08"]
].any(axis=1)

s["F13"] = historical & repetition

s["F14"] = s["F10"] & ~h

s["F15"] = historical & (
    (df["hours_since_last_transaction"] >= 168)
    | df["V19"]
)

s["F16"] = (
    s["F10"] & historical & peer
)

s["F17"] = (
    (historical | peer) & (b >= 2)
)

s["F18"] = (
    (historical | peer) & (v >= 2)
)

s["F19"] = (
    (historical | peer)
    & (b >= 1)
    & (v >= 1)
)

s["F20"] = (
    s["F10"]
    & (historical | peer)
    & ((b >= 1) | (v >= 1))
)

s["financial_categories_triggered"] = (
    historical.astype(int)
    + peer.astype(int)
    + s["F10"].astype(int)
)

rules = [f"F{i:02d}" for i in range(1, 21)]

s[rules] = s[rules].fillna(False).astype(bool)

con = duckdb.connect()
con.register("signals", s)

output = ROOT / "data/features/financial_signals.parquet"

con.execute("""
    COPY signals TO ?
    (FORMAT PARQUET, COMPRESSION ZSTD)
""", [str(output)])

con.close()

report = {
    "status": "DEVELOPMENT_ONLY",
    "transactions": len(s),
    "conditions": len(rules),
    "thresholds": thresholds,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

(ROOT / "reports/financial/detection_policy.json").write_text(
    json.dumps(report, indent=2)
)

print("\nORES SENTINEL - FINANCIAL DETECTION")
print("=" * 65)
print(json.dumps(report, indent=2))

print("\nFINANCIAL SIGNAL COVERAGE")

for rule in rules:

    count = int(s[rule].sum())

    print(f"{rule}: {count:>8,} ({count/len(s):.2%})")

print("\nFINANCIAL CATEGORY DISTRIBUTION")

print(
    s["financial_categories_triggered"]
    .value_counts()
    .sort_index()
    .to_string()
)

print(f"\nSaved: {output}")
