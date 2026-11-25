from pathlib import Path
import duckdb
import pandas as pd
import time

ROOT = Path(__file__).resolve().parents[2]
start = time.perf_counter()

con = duckdb.connect(
    str(ROOT / "data/processed/sentinel.duckdb"),
    read_only=True
)

con.execute("SET threads = 4")
con.execute("SET memory_limit = '4GB'")

print("ORES SENTINEL - IDENTITY INTELLIGENCE")
print("=" * 65)

con.execute("""
    CREATE TEMP TABLE training AS
    SELECT *
    FROM train_transactions
    ORDER BY TransactionDT, TransactionID
    LIMIT 413378
""")

total = con.execute("""
    SELECT COUNT(*) FROM training
""").fetchone()[0]

con.execute("""
    CREATE TEMP TABLE identity_profile AS
    SELECT
        t.TransactionID,
        t.isFraud,
        t.TransactionAmt,
        t.card1,
        t.card2,
        t.addr1,
        t.addr2,
        t.P_emaildomain,
        t.R_emaildomain,
        i.* EXCLUDE (TransactionID),

        i.TransactionID IS NOT NULL
            AS has_identity

    FROM training t

    LEFT JOIN train_identity i
        USING (TransactionID)
""")

rows, unique = con.execute("""
    SELECT
        COUNT(*),
        COUNT(DISTINCT TransactionID)
    FROM identity_profile
""").fetchone()

assert rows == unique == total

print(f"Training transactions: {total:,}")

print("\nIDENTITY AVAILABILITY")

print(con.execute("""
    SELECT
        has_identity,
        COUNT(*) AS transactions,
        SUM(isFraud) AS fraud,
        ROUND(100 * AVG(isFraud), 2)
            AS fraud_rate_pct

    FROM identity_profile

    GROUP BY has_identity
""").df().to_string(index=False))

columns = [
    r[0] for r in con.execute("""
        DESCRIBE identity_profile
    """).fetchall()
]

attributes = [
    c for c in columns
    if c.startswith("id_")
    or c in [
        "DeviceType",
        "DeviceInfo",
        "P_emaildomain",
        "R_emaildomain",
        "addr1",
        "addr2"
    ]
]

results = []

for col in attributes:

    field = '"' + col + '"'

    row = con.execute(f"""
        SELECT
            COUNT({field}),
            COUNT(DISTINCT {field}),

            AVG(
                CASE WHEN {field} IS NOT NULL
                THEN isFraud END
            ),

            AVG(
                CASE WHEN {field} IS NULL
                THEN isFraud END
            )

        FROM identity_profile
    """).fetchone()

    results.append({
        "attribute": col,
        "available": row[0],
        "coverage_pct": round(
            100 * row[0] / total, 2
        ),
        "distinct_values": row[1],
        "present_fraud_pct": round(
            100 * row[2], 2
        ) if row[2] is not None else None,
        "missing_fraud_pct": round(
            100 * row[3], 2
        ) if row[3] is not None else None
    })

report = pd.DataFrame(results)

report.to_csv(
    ROOT / "reports/identity/attribute_profile.csv",
    index=False
)

print("\nIDENTITY ATTRIBUTE COVERAGE")
print(report.to_string(index=False))

for col in [
    "DeviceType",
    "DeviceInfo",
    "P_emaildomain",
    "R_emaildomain",
    "id_30",
    "id_31",
    "id_33"
]:

    if col not in columns:
        continue

    field = '"' + col + '"'

    print(f"\nATTRIBUTE: {col}")

    print(con.execute(f"""
        SELECT
            {field} AS attribute_value,
            COUNT(*) AS transactions,
            SUM(isFraud) AS fraud,
            ROUND(
                100 * AVG(isFraud), 2
            ) AS fraud_rate_pct

        FROM identity_profile

        WHERE {field} IS NOT NULL

        GROUP BY {field}

        HAVING COUNT(*) >= 100

        ORDER BY transactions DESC

        LIMIT 15
    """).df().to_string(index=False))

print("\nEMAIL DOMAIN CONSISTENCY")

print(con.execute("""
    SELECT

        CASE
            WHEN P_emaildomain IS NULL
              OR R_emaildomain IS NULL
            THEN 'INSUFFICIENT_DATA'

            WHEN P_emaildomain = R_emaildomain
            THEN 'MATCH'

            ELSE 'DIFFERENT'
        END AS email_relationship,

        COUNT(*) AS transactions,
        SUM(isFraud) AS fraud,
        ROUND(
            100 * AVG(isFraud), 2
        ) AS fraud_rate_pct

    FROM identity_profile

    GROUP BY 1

    ORDER BY transactions DESC
""").df().to_string(index=False))

print(f"\nElapsed: {time.perf_counter() - start:.2f}s")
print("Status: TRAINING_PROFILE_ONLY")

con.close()
