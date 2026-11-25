from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data/processed/sentinel.duckdb"
OUTPUT = ROOT / "data/features/advanced_features.parquet"

con = duckdb.connect(str(DB), read_only=True)
con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")

print("Inspecting available features...", flush=True)

schema = con.execute(
    "DESCRIBE train_transactions"
).fetchall()

available = {row[0] for row in schema}

candidates = (
    [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
    + [f"V{i}" for i in range(1, 340)]
    + ["card1", "card2", "card3", "card5",
       "addr1", "addr2", "dist1", "dist2"]
)

selected = [
    c for c in candidates if c in available
]

expressions = [
    f'TRY_CAST(t."{c}" AS FLOAT) AS "{c}"'
    for c in selected
]

extra_sql = ",\n".join(expressions)

query = f"""
SELECT
    b.*,
    {extra_sql}
FROM baseline_features b
JOIN train_transactions t
ON b.transaction_id = t.TransactionID
ORDER BY b.transaction_time, b.transaction_id
"""

print(f"Additional features: {len(selected)}")
print("Building advanced dataset...", flush=True)

con.execute(
    f"COPY ({query}) TO ? "
    "(FORMAT PARQUET, COMPRESSION ZSTD)",
    [str(OUTPUT)]
)

summary = con.execute("""
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT transaction_id) AS unique_ids,
    SUM(fraud_label) AS fraud_cases
FROM read_parquet(?)
""", [str(OUTPUT)]).df()

print("\nDataset validation:")
print(summary.to_string(index=False))

print(f"\nTotal candidate features: {11 + len(selected)}")
print(f"Dataset size: {OUTPUT.stat().st_size / 1024**2:.2f} MB")
print(f"Saved to: {OUTPUT}")

con.close()
print("\nAdvanced feature engineering complete.")
