"""Summarise the saved evaluation, or a fresh run in the same format."""
import json
from pathlib import Path


def main():
    path = Path(__file__).resolve().parents[1] / "reports/v2/chronological_evaluation.json"
    report = json.loads(path.read_text())
    base = report["primary_model"]
    policy = report["sentinel_v2"]
    print(f"Reused historical sample | {base['transactions']:,} transactions")
    for name, row in [("Original model", base), ("Model plus financial rule", policy)]:
        print(f"{name}: {row['alerts']:,} alerts ({row['alert_rate']:.2%}), "
              f"{row['fraud_detected']:,} frauds detected, {row['false_alerts']:,} false alerts")
    print(f"Additional frauds detected: {policy['fraud_detected'] - base['fraud_detected']:,}")
    print(f"Additional false alerts: {policy['false_alerts'] - base['false_alerts']:,}")
    print("Within the 5% review limit:", policy["alert_rate"] <= 0.05)
    print("This reads saved results. It does not retrain the model.")


if __name__ == "__main__":
    main()
