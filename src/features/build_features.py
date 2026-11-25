from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data/processed/sentinel.duckdb"
OUTPUT = ROOT / "data/features/baseline_features.parquet"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(str(DB))
con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")

print("Building baseline ML features...", flush=True)

con.execute("""
CREATE OR REPLACE TABLE baseline_features AS
SELECT
    t.TransactionID AS transaction_id,
    t.TransactionDT AS transaction_time,
    t.isFraud AS fraud_label,

    CAST(t.TransactionAmt AS DOUBLE) AS amount,
    LN(1 + t.TransactionAmt) AS log_amount,

    t.TransactionAmt - FLOOR(t.TransactionAmt)
        AS fractional_amount,

    CAST(FLOOR(t.TransactionDT / 3600) AS BIGINT) % 24
        AS relative_hour,

    FLOOR(t.TransactionDT / 86400)
        AS relative_day,

    COALESCE(CAST(t.ProductCD AS VARCHAR), 'unknown')
        AS product,

    COALESCE(CAST(t.card4 AS VARCHAR), 'unknown')
        AS card_network,

    COALESCE(CAST(t.card6 AS VARCHAR), 'unknown')
        AS card_type,

    CASE WHEN i.TransactionID IS NOT NULL
        THEN 1 ELSE 0
    END AS has_identity,

    CASE WHEN t.addr1 IS NULL
        THEN 1 ELSE 0
    END AS missing_address,

    CASE WHEN t.P_emaildomain IS NULL
        THEN 1 ELSE 0
    END AS missing_email

FROM train_transactions t

LEFT JOIN (
    SELECT DISTINCT TransactionID
    FROM train_identity
) i

ON t.TransactionID = i.TransactionID

ORDER BY t.TransactionDT, t.TransactionID
""")

rows = con.execute("""
SELECT COUNT(*) FROM baseline_features
""").fetchone()[0]

print(f"Feature records created: {rows:,}")

print("\nFeature preview:")
print(con.execute("""
SELECT * FROM baseline_features LIMIT 5
""").df().to_string(index=False))

print("\nFeature quality check:")
print(con.execute("""
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT transaction_id) AS unique_ids,
    SUM(fraud_label) AS fraud_cases,
    COUNT(*) FILTER (
        WHERE amount IS NULL
        OR transaction_time IS NULL
        OR fraud_label IS NULL
    ) AS invalid_rows
FROM baseline_features
""").df().to_string(index=False))

con.execute(
    "COPY baseline_features TO ? (FORMAT PARQUET)",
    [str(OUTPUT)]
)

con.close()

print("\nFeature engineering complete.")
print(f"Feature dataset: {OUTPUT}")
