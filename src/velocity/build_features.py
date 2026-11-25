from pathlib import Path
import json
import time
import duckdb

ROOT = Path(__file__).resolve().parents[2]

SOURCE = str(
    ROOT / "data/features/behavioural_profiles.parquet"
)

OUTPUT = str(
    ROOT / "data/features/velocity_features.parquet"
)

start = time.perf_counter()

con = duckdb.connect()
con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

windows = {
    "1m": 60,
    "10m": 600,
    "1h": 3600,
    "24h": 86400,
    "7d": 604800,
    "30d": 2592000
}

print("ORES SENTINEL - VELOCITY INTELLIGENCE")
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

expressions = []

for name, seconds in windows.items():

    frame = f"""
        PARTITION BY entity_key
        ORDER BY transaction_time
        RANGE BETWEEN {seconds} PRECEDING
        AND 1 PRECEDING
    """

    amount_frame = f"""
        PARTITION BY entity_key, amount
        ORDER BY transaction_time
        RANGE BETWEEN {seconds} PRECEDING
        AND 1 PRECEDING
    """

    expressions.extend([
        f"COUNT(*) OVER ({frame}) AS count_{name}",
        f"SUM(amount) OVER ({frame}) AS spend_{name}",
        f"AVG(amount) OVER ({frame}) AS avg_{name}",
        f"MAX(amount) OVER ({frame}) AS max_{name}",
        f"COUNT(DISTINCT product) OVER ({frame}) AS products_{name}",
        f"COUNT(*) OVER ({amount_frame}) AS repeated_amount_{name}"
    ])

    print(f"Configured window: {name}")

print("\nCalculating 36 rolling features...", flush=True)

query = """
    CREATE TEMP TABLE velocity AS
    SELECT
        transaction_id,
        """ + ",\n".join(expressions) + """
    FROM transactions
    WHERE entity_key IS NOT NULL
"""

con.execute(query)

print("Joining velocity features...", flush=True)

con.execute("""
    CREATE TEMP TABLE final_features AS

    SELECT
        t.transaction_id,
        t.transaction_time,
        t.entity_key IS NOT NULL AS entity_available,
        v.* EXCLUDE (transaction_id)

    FROM transactions t

    LEFT JOIN velocity v
        USING (transaction_id)
""")

total, unique = con.execute("""
    SELECT
        COUNT(*),
        COUNT(DISTINCT transaction_id)
    FROM final_features
""").fetchone()

source_count = con.execute("""
    SELECT COUNT(*) FROM transactions
""").fetchone()[0]

assert total == unique == source_count

invalid = con.execute("""
    SELECT COUNT(*)
    FROM final_features
    WHERE count_1m > count_10m
       OR count_10m > count_1h
       OR count_1h > count_24h
       OR count_24h > count_7d
       OR count_7d > count_30d
""").fetchone()[0]

assert invalid == 0

con.execute("""
    COPY final_features
    TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
""", [OUTPUT])

summary = {
    "status": "DEVELOPMENT_ONLY",
    "transactions": total,
    "time_windows": len(windows),
    "velocity_features": len(expressions),
    "invalid_records": invalid,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

(ROOT / "reports/velocity/feature_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nVELOCITY FEATURE SUMMARY")
print(json.dumps(summary, indent=2))

print("\nTRANSACTION VELOCITY DISTRIBUTION")

for name in windows:

    print(f"\nWindow: {name}")

    print(con.execute(f"""
        SELECT
            ROUND(AVG(count_{name}), 2) AS average,
            QUANTILE_CONT(count_{name}, 0.50) AS median,
            QUANTILE_CONT(count_{name}, 0.95) AS p95,
            QUANTILE_CONT(count_{name}, 0.99) AS p99,
            MAX(count_{name}) AS maximum
        FROM final_features
        WHERE entity_available
    """).df().to_string(index=False))

print(f"\nSaved: {OUTPUT}")

con.close()
