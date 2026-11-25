from pathlib import Path
import duckdb
import time

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DB = ROOT / "data" / "processed" / "sentinel.duckdb"

DB.parent.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(str(DB))

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")

tables = {
    "train_transactions": "train_transaction.csv",
    "train_identity": "train_identity.csv",
    "test_transactions": "test_transaction.csv",
    "test_identity": "test_identity.csv"
}

start = time.time()

for table, filename in tables.items():
    path = RAW / filename

    if not path.exists():
        raise FileNotFoundError(path)

    print(f"Ingesting {filename}...", flush=True)

    con.execute(
        f"""
        CREATE OR REPLACE TABLE {table} AS
        SELECT * FROM read_csv_auto(?, sample_size=-1)
        """,
        [str(path)]
    )

    count = con.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    print(f"Completed: {count:,} records")

con.execute("CHECKPOINT")
con.close()

print("\nORES Sentinel database ready")
print(f"Database: {DB}")
print(f"Time elapsed: {time.time() - start:.2f} seconds")
