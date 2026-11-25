from pathlib import Path
import json
import time
import duckdb

ROOT = Path(__file__).resolve().parents[2]

SOURCE = str(
    ROOT / "data/features/advanced_features.parquet"
)

OUTPUT = str(
    ROOT / "data/features/behavioural_profiles.parquet"
)

start = time.perf_counter()

con = duckdb.connect()

con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

print("ORES SENTINEL - BEHAVIOURAL INTELLIGENCE")
print("=" * 65)

print("Stage 1: Establishing proxy entities", flush=True)

con.execute("""
    CREATE TEMP TABLE transactions AS

    SELECT
        transaction_id,
        transaction_time,
        amount,
        product,
        relative_hour,
        fraud_label,

        CASE
            WHEN card1 IS NULL
              OR card2 IS NULL
              OR NOT isfinite(card1)
              OR NOT isfinite(card2)
            THEN NULL

            ELSE CONCAT(
                CAST(card1 AS VARCHAR),
                ':',
                CAST(card2 AS VARCHAR)
            )
        END AS entity_key

    FROM read_parquet(?)
""", [SOURCE])

total = con.execute("""
    SELECT COUNT(*) FROM transactions
""").fetchone()[0]

print(f"Transactions loaded: {total:,}")

print("Stage 2: Calculating historical profiles", flush=True)

con.execute("""
    CREATE TEMP TABLE historical AS

    SELECT
        transaction_id,
        transaction_time,
        amount,
        product,
        relative_hour,
        entity_key,

        COUNT(*) OVER entity_history
            AS prior_count,

        AVG(amount) OVER entity_history
            AS historical_mean,

        STDDEV_SAMP(amount) OVER entity_history
            AS historical_stddev,

        MIN(amount) OVER entity_history
            AS historical_minimum,

        MAX(amount) OVER entity_history
            AS historical_maximum,

        SUM(amount) OVER entity_history
            AS historical_total,

        MIN(transaction_time) OVER entity_history
            AS first_seen,

        MAX(transaction_time) OVER entity_history
            AS last_seen,

        ARG_MAX(amount, transaction_time)
            OVER entity_history
            AS previous_amount,

        COUNT(*) OVER product_history
            AS prior_same_product,

        COUNT(*) OVER hour_history
            AS prior_same_hour

    FROM transactions

    WHERE entity_key IS NOT NULL

    WINDOW

        entity_history AS (
            PARTITION BY entity_key
            ORDER BY transaction_time
            RANGE BETWEEN UNBOUNDED PRECEDING
            AND 1 PRECEDING
        ),

        product_history AS (
            PARTITION BY entity_key, product
            ORDER BY transaction_time
            RANGE BETWEEN UNBOUNDED PRECEDING
            AND 1 PRECEDING
        ),

        hour_history AS (
            PARTITION BY entity_key, relative_hour
            ORDER BY transaction_time
            RANGE BETWEEN UNBOUNDED PRECEDING
            AND 1 PRECEDING
        )
""")

print("Stage 3: Calculating behavioural deviations", flush=True)

con.execute("""
    CREATE TEMP TABLE profiles AS

    SELECT
        t.transaction_id,
        t.transaction_time,
        t.amount,
        t.product,
        t.relative_hour,
        t.entity_key,

        t.entity_key IS NOT NULL
            AS entity_available,

        COALESCE(h.prior_count, 0)
            AS prior_count,

        h.historical_mean,
        h.historical_stddev,
        h.historical_minimum,
        h.historical_maximum,
        h.historical_total,
        h.previous_amount,

        t.amount / NULLIF(h.historical_mean, 0)
            AS amount_mean_ratio,

        t.amount / NULLIF(h.historical_maximum, 0)
            AS amount_maximum_ratio,

        (
            t.amount - h.historical_mean
        ) / NULLIF(h.historical_stddev, 0)
            AS amount_zscore,

        t.amount / NULLIF(h.previous_amount, 0)
            AS previous_amount_ratio,

        (
            t.transaction_time - h.first_seen
        ) / 86400.0
            AS entity_age_days,

        (
            t.transaction_time - h.last_seen
        ) / 3600.0
            AS hours_since_last_transaction,

        h.prior_same_product,

        h.prior_same_product * 1.0
            / NULLIF(h.prior_count, 0)
            AS product_frequency,

        CASE
            WHEN h.prior_count > 0
             AND t.product IS NOT NULL
            THEN h.prior_same_product = 0
            ELSE NULL
        END AS new_product,

        h.prior_same_hour,

        h.prior_same_hour * 1.0
            / NULLIF(h.prior_count, 0)
            AS hour_frequency,

        CASE
            WHEN h.prior_count > 0
             AND t.relative_hour IS NOT NULL
            THEN h.prior_same_hour = 0
            ELSE NULL
        END AS new_activity_hour

    FROM transactions t

    LEFT JOIN historical h
        USING (transaction_id)
""")

print("Stage 4: Validating feature integrity", flush=True)

count, unique_count = con.execute("""
    SELECT
        COUNT(*),
        COUNT(DISTINCT transaction_id)
    FROM profiles
""").fetchone()

assert count == total
assert unique_count == total

invalid = con.execute("""
    SELECT COUNT(*)
    FROM profiles
    WHERE prior_count < 0
       OR hours_since_last_transaction <= 0
       OR product_frequency < 0
       OR product_frequency > 1
       OR hour_frequency < 0
       OR hour_frequency > 1
""").fetchone()[0]

assert invalid == 0

print("Stage 5: Saving behavioural feature store", flush=True)

con.execute("""
    COPY (
        SELECT *
        FROM profiles
        ORDER BY transaction_time, transaction_id
    )
    TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
""", [OUTPUT])

summary = con.execute("""
    SELECT
        COUNT(*) AS transactions,

        COUNT(DISTINCT entity_key)
            AS unique_proxy_entities,

        COUNT(*) FILTER (
            WHERE entity_available
        ) AS identifiable_transactions,

        COUNT(*) FILTER (
            WHERE NOT entity_available
        ) AS missing_entity,

        COUNT(*) FILTER (
            WHERE prior_count = 0
        ) AS no_prior_history,

        COUNT(*) FILTER (
            WHERE prior_count >= 5
        ) AS history_5_plus,

        COUNT(*) FILTER (
            WHERE prior_count >= 20
        ) AS history_20_plus,

        COUNT(*) FILTER (
            WHERE prior_count >= 100
        ) AS history_100_plus,

        COUNT(*) FILTER (
            WHERE new_product
        ) AS new_product_transactions,

        COUNT(*) FILTER (
            WHERE new_activity_hour
        ) AS new_hour_transactions,

        ROUND(AVG(prior_count), 2)
            AS average_history_count,

        MAX(prior_count)
            AS maximum_history_count

    FROM profiles
""").df().iloc[0].to_dict()

summary["invalid_records"] = invalid

summary["elapsed_seconds"] = round(
    time.perf_counter() - start, 2
)

summary["status"] = "DEVELOPMENT_ONLY"

(ROOT / "reports/behavioural/profile_summary.json").write_text(
    json.dumps(summary, indent=2, default=str)
)

print("\nBEHAVIOURAL PROFILE SUMMARY")
print("=" * 65)
print(json.dumps(summary, indent=2, default=str))

print(f"\nFeature store saved: {OUTPUT}")

con.close()
