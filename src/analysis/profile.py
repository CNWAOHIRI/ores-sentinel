from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data/processed/sentinel.duckdb"
REPORT = ROOT / "reports/data_profile.txt"

con = duckdb.connect(str(DB), read_only=True)
con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")

sections = []

def analyse(title, query):
    result = con.execute(query).df()
    output = f"\n{'=' * 65}\n{title}\n{'=' * 65}\n"
    output += result.to_string(index=False)
    print(output, flush=True)
    sections.append(output)

analyse("1. TRANSACTION PORTFOLIO", """
SELECT
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END)
        AS fraudulent_transactions,
    SUM(CASE WHEN isFraud = 0 THEN 1 ELSE 0 END)
        AS legitimate_transactions,
    ROUND(100.0 * AVG(isFraud), 2) AS fraud_rate_pct,
    ROUND(SUM(TransactionAmt), 2) AS total_value,
    ROUND(SUM(CASE WHEN isFraud = 1
        THEN TransactionAmt ELSE 0 END), 2) AS fraud_value
FROM train_transactions
""")

analyse("2. FRAUD VS LEGITIMATE TRANSACTIONS", """
SELECT
    CASE WHEN isFraud = 1 THEN 'Fraud'
         ELSE 'Legitimate' END AS classification,
    COUNT(*) AS transactions,
    ROUND(AVG(TransactionAmt), 2) AS average_amount,
    ROUND(MEDIAN(TransactionAmt), 2) AS median_amount,
    ROUND(MAX(TransactionAmt), 2) AS largest_amount
FROM train_transactions
WHERE isFraud IN (0, 1)
GROUP BY isFraud
""")

analyse("3. FRAUD BY PRODUCT CATEGORY", """
SELECT
    ProductCD AS product,
    COUNT(*) AS transactions,
    SUM(isFraud) AS fraud_cases,
    ROUND(100.0 * AVG(isFraud), 2) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN isFraud = 1
        THEN TransactionAmt ELSE 0 END), 2) AS fraud_value
FROM train_transactions
GROUP BY ProductCD
ORDER BY fraud_rate_pct DESC
""")

analyse("4. FRAUD BY CARD TYPE", """
SELECT
    card6 AS card_type,
    COUNT(*) AS transactions,
    SUM(isFraud) AS fraud_cases,
    ROUND(100.0 * AVG(isFraud), 2) AS fraud_rate_pct
FROM train_transactions
GROUP BY card6
ORDER BY transactions DESC
""")

analyse("5. IDENTITY DATA COVERAGE", """
SELECT
    COUNT(*) AS total_transactions,
    COUNT(i.TransactionID) AS matched_identity,
    COUNT(*) - COUNT(i.TransactionID) AS missing_identity,
    ROUND(100.0 * COUNT(i.TransactionID)
        / COUNT(*), 2) AS coverage_pct
FROM train_transactions t
LEFT JOIN (
    SELECT DISTINCT TransactionID
    FROM train_identity
) i
ON t.TransactionID = i.TransactionID
""")

analyse("6. DATA QUALITY CHECK", """
SELECT
    COUNT(*) - COUNT(DISTINCT TransactionID)
        AS duplicate_or_missing_ids,
    COUNT(*) FILTER (
        WHERE TransactionAmt IS NULL
    ) AS missing_amounts,
    COUNT(*) FILTER (
        WHERE TransactionAmt <= 0
    ) AS non_positive_amounts,
    COUNT(*) FILTER (
        WHERE isFraud IS NULL
        OR isFraud NOT IN (0, 1)
    ) AS invalid_fraud_labels
FROM train_transactions
""")

analyse("7. IDENTITY TABLE QUALITY", """
SELECT
    COUNT(*) - COUNT(DISTINCT TransactionID)
        AS duplicate_or_missing_ids
FROM train_identity
""")

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(
    "ORES SENTINEL - DATA INTELLIGENCE REPORT\n"
    + "\n".join(sections),
    encoding="utf-8"
)

con.close()

print("\nAnalysis complete.")
print(f"Report saved to: {REPORT}")
