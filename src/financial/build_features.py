from pathlib import Path
import json
import time
import duckdb

ROOT = Path(__file__).resolve().parents[2]
start = time.perf_counter()

SOURCE = str(
    ROOT / "data/features/behavioural_profiles.parquet"
)

OUTPUT = str(
    ROOT / "data/features/financial_features.parquet"
)

con = duckdb.connect()
con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

print("ORES SENTINEL - FINANCIAL INTELLIGENCE")
print("=" * 65)

con.execute("""
    CREATE TEMP TABLE transactions AS
    SELECT
        transaction_id,
        transaction_time,
        entity_key,
        amount,
        product
    FROM read_parquet(?)
""", [SOURCE])

total = con.execute("""
    SELECT COUNT(*) FROM transactions
""").fetchone()[0]

training_count = int(total * .70)

print(f"Transactions: {total:,}")
print(f"Training population: {training_count:,}")

print("\nBuilding historical spending distributions...")

con.execute("""
    CREATE TEMP TABLE historical AS

    SELECT
        transaction_id,

        COUNT(amount) OVER w AS financial_history_count,

        QUANTILE_CONT(amount, 0.25)
            OVER w AS historical_p25,

        QUANTILE_CONT(amount, 0.50)
            OVER w AS historical_median,

        QUANTILE_CONT(amount, 0.75)
            OVER w AS historical_p75,

        QUANTILE_CONT(amount, 0.95)
            OVER w AS historical_p95,

        QUANTILE_CONT(amount, 0.99)
            OVER w AS historical_p99,

        STDDEV_SAMP(amount)
            OVER w AS historical_stddev

    FROM transactions

    WHERE entity_key IS NOT NULL

    WINDOW w AS (
        PARTITION BY entity_key
        ORDER BY transaction_time
        RANGE BETWEEN UNBOUNDED PRECEDING
        AND 1 PRECEDING
    )
""")

print("Building training-only peer profiles...")

con.execute("""
    CREATE TEMP TABLE training AS
    SELECT *
    FROM transactions
    ORDER BY transaction_time, transaction_id
    LIMIT ?
""", [training_count])

con.execute("""
    CREATE TEMP TABLE peers AS

    SELECT
        product,
        COUNT(*) AS peer_count,
        MEDIAN(amount) AS peer_median,
        QUANTILE_CONT(amount, 0.25) AS peer_p25,
        QUANTILE_CONT(amount, 0.75) AS peer_p75,
        QUANTILE_CONT(amount, 0.95) AS peer_p95,
        QUANTILE_CONT(amount, 0.99) AS peer_p99

    FROM training

    GROUP BY product
""")

print("Calculating financial deviations...")

con.execute("""
    CREATE TEMP TABLE financial AS

    SELECT
        t.transaction_id,
        t.transaction_time,
        t.amount,
        t.product,

        h.* EXCLUDE (transaction_id),

        historical_p75 - historical_p25
            AS historical_iqr,

        t.amount / NULLIF(historical_median, 0)
            AS median_amount_ratio,

        t.amount / NULLIF(historical_p95, 0)
            AS historical_p95_ratio,

        t.amount / NULLIF(historical_p99, 0)
            AS historical_p99_ratio,

        (t.amount - historical_median)
        / NULLIF(
            historical_p75 - historical_p25, 0
        ) AS robust_deviation,

        p.* EXCLUDE (product),

        t.amount / NULLIF(peer_median, 0)
            AS peer_median_ratio,

        t.amount / NULLIF(peer_p99, 0)
            AS peer_p99_ratio,

        (t.amount - peer_median)
        / NULLIF(peer_p75 - peer_p25, 0)
            AS peer_robust_deviation,

        CASE
            WHEN financial_history_count >= 20
            THEN TRUE
            ELSE FALSE
        END AS sufficient_financial_history

    FROM transactions t

    LEFT JOIN historical h
        USING (transaction_id)

    LEFT JOIN peers p
        USING (product)
""")

print("Running integrity checks...")

rows, unique = con.execute("""
    SELECT
        COUNT(*),
        COUNT(DISTINCT transaction_id)
    FROM financial
""").fetchone()

assert rows == unique == total

invalid = con.execute("""
    SELECT COUNT(*)
    FROM financial
    WHERE historical_p25 > historical_median
       OR historical_median > historical_p75
       OR historical_p75 > historical_p95
       OR historical_p95 > historical_p99
""").fetchone()[0]

assert invalid == 0

sufficient = con.execute("""
    SELECT COUNT(*)
    FROM financial
    WHERE sufficient_financial_history
""").fetchone()[0]

con.execute("""
    COPY financial TO ?
    (FORMAT PARQUET, COMPRESSION ZSTD)
""", [OUTPUT])

summary = {
    "status": "DEVELOPMENT_ONLY",
    "transactions": rows,
    "training_population": training_count,
    "sufficient_history_records": sufficient,
    "sufficient_history_pct": round(
        100 * sufficient / rows, 2
    ),
    "invalid_records": invalid,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

(ROOT / "reports/financial/feature_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nFINANCIAL FEATURE SUMMARY")
print(json.dumps(summary, indent=2))

print("\nPEER GROUP FINANCIAL PROFILES")

print(con.execute("""
    SELECT *
    FROM peers
    ORDER BY peer_count DESC
""").df().to_string(index=False))

print("\nTRAINING FINANCIAL DEVIATION DISTRIBUTIONS")

columns = [
    "median_amount_ratio",
    "historical_p95_ratio",
    "historical_p99_ratio",
    "robust_deviation",
    "peer_median_ratio",
    "peer_p99_ratio",
    "peer_robust_deviation"
]

con.execute("""
    CREATE TEMP TABLE training_financial AS
    SELECT f.*
    FROM financial f
    JOIN training t USING (transaction_id)
    WHERE sufficient_financial_history
""")

for col in columns:

    print(f"\nFeature: {col}")

    print(con.execute(f"""
        SELECT
            COUNT({col}) AS observations,
            ROUND(
                QUANTILE_CONT({col}, .50), 3
            ) AS median,
            ROUND(
                QUANTILE_CONT({col}, .95), 3
            ) AS p95,
            ROUND(
                QUANTILE_CONT({col}, .99), 3
            ) AS p99,
            ROUND(MAX({col}), 3) AS maximum
        FROM training_financial
    """).df().to_string(index=False))

print(f"\nSaved: {OUTPUT}")

con.close()
