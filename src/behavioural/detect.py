from pathlib import Path
import time
import duckdb

ROOT = Path(__file__).resolve().parents[2]

SOURCE = str(
    ROOT / "data/features/behavioural_profiles.parquet"
)

OUTPUT = str(
    ROOT / "data/features/behavioural_signals.parquet"
)

start = time.perf_counter()

con = duckdb.connect()

con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

print("ORES SENTINEL - BEHAVIOURAL DETECTION")
print("=" * 65)

con.execute("""
    CREATE TEMP TABLE signals AS

    SELECT
        transaction_id,
        transaction_time,
        prior_count,

        COALESCE(
            prior_count >= 5
            AND amount_mean_ratio >= 3,
            FALSE
        ) AS B01,

        COALESCE(
            prior_count >= 5
            AND amount_maximum_ratio >= 1.5,
            FALSE
        ) AS B02,

        COALESCE(
            prior_count >= 10
            AND amount_zscore >= 3,
            FALSE
        ) AS B03,

        COALESCE(
            prior_count >= 5
            AND previous_amount_ratio >= 5,
            FALSE
        ) AS B04,

        COALESCE(
            prior_count >= 10
            AND new_product,
            FALSE
        ) AS B05,

        COALESCE(
            prior_count >= 20
            AND product_frequency > 0
            AND product_frequency <= 0.05,
            FALSE
        ) AS B06,

        COALESCE(
            prior_count >= 20
            AND new_activity_hour,
            FALSE
        ) AS B07,

        COALESCE(
            prior_count >= 20
            AND hour_frequency > 0
            AND hour_frequency <= 0.03,
            FALSE
        ) AS B08,

        COALESCE(
            prior_count >= 5
            AND hours_since_last_transaction >= 720,
            FALSE
        ) AS B09,

        COALESCE(
            prior_count >= 5
            AND hours_since_last_transaction >= 168
            AND amount_mean_ratio >= 2,
            FALSE
        ) AS B10,

        COALESCE(
            prior_count >= 10
            AND new_product
            AND amount_mean_ratio >= 2,
            FALSE
        ) AS B11,

        COALESCE(
            prior_count >= 20
            AND new_activity_hour
            AND amount_mean_ratio >= 2,
            FALSE
        ) AS B12,

        prior_count < 5 AS B14,

        NOT entity_available AS B15

    FROM read_parquet(?)
""", [SOURCE])

con.execute("""
    CREATE TEMP TABLE final_signals AS

    SELECT *,

        (
            CAST(B01 OR B02 OR B03 OR B04 AS INTEGER)
            + CAST(B05 OR B06 AS INTEGER)
            + CAST(B07 OR B08 AS INTEGER)
            + CAST(B09 AS INTEGER)
        ) >= 3 AS B13,

        (
            CAST(B01 OR B02 OR B03 OR B04 AS INTEGER)
            + CAST(B05 OR B06 AS INTEGER)
            + CAST(B07 OR B08 AS INTEGER)
            + CAST(B09 AS INTEGER)
        ) AS behavioural_categories_triggered

    FROM signals
""")

con.execute("""
    COPY final_signals
    TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
""", [OUTPUT])

total = con.execute("""
    SELECT COUNT(*) FROM final_signals
""").fetchone()[0]

print(f"Transactions analysed: {total:,}")
print("\nINDIVIDUAL SIGNAL COVERAGE")

for i in range(1, 16):

    name = f"B{i:02d}"

    count = con.execute(f"""
        SELECT COUNT(*)
        FROM final_signals
        WHERE {name}
    """).fetchone()[0]

    print(
        f"{name}: {count:>8,} "
        f"({count / total:.2%})"
    )

print("\nBEHAVIOURAL CATEGORY DISTRIBUTION")

print(con.execute("""
    SELECT
        behavioural_categories_triggered AS categories,
        COUNT(*) AS transactions
    FROM final_signals
    GROUP BY categories
    ORDER BY categories
""").df().to_string(index=False))

print(f"\nElapsed: {time.perf_counter() - start:.2f}s")
print(f"Signals saved: {OUTPUT}")

con.close()
