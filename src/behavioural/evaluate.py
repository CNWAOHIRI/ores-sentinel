from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SOURCE = str(
    ROOT / "data/features/advanced_features.parquet"
)

SIGNALS = str(
    ROOT / "data/features/behavioural_signals.parquet"
)

con = duckdb.connect()

total = con.execute("""
    SELECT COUNT(*) FROM read_parquet(?)
""", [SOURCE]).fetchone()[0]

start = int(total * 0.70)
end = int(total * 0.85)

con.execute("""
    CREATE TEMP TABLE validation AS

    WITH population AS (

        SELECT
            transaction_id,
            fraud_label,
            amount

        FROM read_parquet(?)

        ORDER BY transaction_time, transaction_id

        LIMIT ? OFFSET ?
    )

    SELECT
        p.fraud_label,
        p.amount,
        s.*

    FROM population p

    INNER JOIN read_parquet(?) s
        USING (transaction_id)
""", [SOURCE, end - start, start, SIGNALS])

n, fraud, fraud_value = con.execute("""
    SELECT
        COUNT(*),
        SUM(fraud_label),
        SUM(amount) FILTER (WHERE fraud_label = 1)
    FROM validation
""").fetchone()

assert n == end - start

base_rate = fraud / n

print("ORES SENTINEL - BEHAVIOURAL EVALUATION")
print("=" * 65)

print(f"Validation transactions: {n:,}")
print(f"Genuine fraud: {fraud:,}")
print(f"Baseline fraud rate: {base_rate:.2%}")

results = []

for i in range(1, 16):

    signal = f"B{i:02d}"

    alerts, detected, value = con.execute(f"""
        SELECT
            COUNT(*),
            COALESCE(SUM(fraud_label), 0),
            COALESCE(
                SUM(amount) FILTER (
                    WHERE fraud_label = 1
                ), 0
            )
        FROM validation
        WHERE {signal}
    """).fetchone()

    precision = detected / alerts if alerts else 0

    results.append({
        "signal": signal,
        "alerts": alerts,
        "fraud_detected": detected,
        "false_alerts": alerts - detected,
        "precision_pct": round(precision * 100, 2),
        "recall_pct": round(detected / fraud * 100, 2),
        "alert_rate_pct": round(alerts / n * 100, 2),
        "fraud_lift": round(precision / base_rate, 2),
        "fraud_value_covered": round(float(value), 2)
    })

df = pd.DataFrame(results)

df = df.sort_values(
    "fraud_lift",
    ascending=False
)

print("\nSIGNAL PERFORMANCE")
print(df.to_string(index=False))

df.to_csv(
    ROOT / "reports/behavioural/signal_evaluation.csv",
    index=False
)

print("\nCOMBINED BEHAVIOURAL COVERAGE")

print(con.execute("""
    SELECT
        behavioural_categories_triggered AS categories,
        COUNT(*) AS transactions,
        SUM(fraud_label) AS genuine_fraud,
        ROUND(AVG(fraud_label) * 100, 2) AS fraud_rate_pct
    FROM validation
    GROUP BY categories
    ORDER BY categories
""").df().to_string(index=False))

con.close()
