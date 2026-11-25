from pathlib import Path
import argparse
import json
import math
import time

import duckdb
import joblib

ROOT = Path(__file__).resolve().parents[2]

DATA = str(
    ROOT / "data/features/advanced_features.parquet"
)

POLICY = json.loads(
    (ROOT / "config/deterministic_policy.json").read_text()
)

PRIMARY = joblib.load(
    ROOT / "models/trained/advanced_xgboost.joblib"
)

con = duckdb.connect()
con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 4")


def investigate(tx_id):

    start = time.perf_counter()

    df = con.execute("""
        SELECT * EXCLUDE (fraud_label)
        FROM read_parquet(?)
        WHERE transaction_id = ?
    """, [DATA, tx_id]).df()

    if len(df) != 1:
        raise ValueError("Transaction missing or duplicated")

    row = df.iloc[0]

    X = df[PRIMARY["features"]].copy()

    for col, mapping in PRIMARY["category_maps"].items():
        X[col] = X[col].map(mapping).fillna(-1)

    risk = float(
        PRIMARY["model"].predict_proba(
            X.astype("float32")
        )[0, 1] * 100
    )

    amount = float(row["amount"])
    tx_time = float(row["transaction_time"])

    history = con.execute("""
        SELECT
            COUNT(*),
            AVG(amount),
            MEDIAN(amount),
            MAX(amount),
            STDDEV_SAMP(amount),
            COUNT(*) FILTER (
                WHERE transaction_time >= ? - 3600
            ),
            COUNT(*) FILTER (
                WHERE transaction_time >= ? - 86400
            )
        FROM read_parquet(?)
        WHERE card1 = ?
          AND card2 = ?
          AND transaction_time < ?
    """, [
        tx_time,
        tx_time,
        DATA,
        float(row["card1"]) if not math.isnan(float(row["card1"])) else None,
        float(row["card2"]) if not math.isnan(float(row["card2"])) else None,
        tx_time
    ]).fetchone()

    count, avg, median, maximum, std, hour, day = history

    def finite(value):
        return value is not None and math.isfinite(float(value))

    avg_ratio = (
        amount / avg
        if finite(avg) and avg > 0 else None
    )

    max_ratio = (
        amount / maximum
        if finite(maximum) and maximum > 0 else None
    )

    z_score = (
        (amount - avg) / std
        if finite(avg) and finite(std) and std > 0
        else None
    )

    evidence = {
        "primary_risk_score": risk,
        "transaction_amount": amount,
        "historical_count": count,
        "historical_average": avg,
        "historical_median": median,
        "historical_maximum": maximum,
        "historical_stddev": std,
        "amount_average_ratio": avg_ratio,
        "amount_maximum_ratio": max_ratio,
        "amount_z_score": z_score,
        "prior_hour_transactions": hour,
        "prior_day_transactions": day
    }

    rules = []

    def check(name, triggered, explanation):

        rules.append({
            "rule": name,
            "triggered": bool(triggered),
            "explanation": explanation
        })

    check(
        "HIGH_PRIMARY_RISK",
        risk >= POLICY["high_risk_threshold"],
        f"Primary risk score: {risk:.4f}/100"
    )

    check(
        "UNUSUAL_SPENDING",
        avg_ratio is not None
        and avg_ratio >= POLICY["amount_average_multiplier"],
        f"Amount-to-average ratio: {avg_ratio}"
    )

    check(
        "HISTORICAL_DEVIATION",
        max_ratio is not None
        and max_ratio >= POLICY["amount_maximum_multiplier"],
        f"Amount-to-maximum ratio: {max_ratio}"
    )

    check(
        "HIGH_VELOCITY",
        hour >= POLICY["hourly_velocity_threshold"],
        f"Matching transactions in prior hour: {hour}"
    )

    check(
        "INSUFFICIENT_HISTORY",
        count < POLICY["minimum_history"],
        f"Matching historical transactions: {count}"
    )

    check(
        "MISSING_EVIDENCE",
        not all(finite(v) for v in [
            row["card1"], row["card2"],
            risk, amount, avg_ratio, max_ratio
        ]),
        "Required evidence completeness check"
    )

    triggered = [
        rule for rule in rules
        if rule["triggered"]
    ]

    decision = "ESCALATE" if triggered else "MONITOR"

    report = {
        "transaction_id": int(tx_id),
        "architecture": "PURE_DETERMINISTIC",
        "status": "SIMULATION_ONLY",
        "policy_version": POLICY["version"],
        "evidence": evidence,
        "rules_evaluated": rules,
        "triggered_rules": triggered,
        "final_decision": decision,
        "llm_calls": 0,
        "limitations": [
            "Matching card attributes do not establish identity.",
            "Primary score is not a calibrated probability.",
            "Rules are experimental, not validated banking policy.",
            "Monitoring does not establish legitimacy."
        ],
        "elapsed_seconds": round(
            time.perf_counter() - start, 4
        )
    }

    return report


def save_report(report):

    tx_id = report["transaction_id"]

    folder = ROOT / "reports/deterministic"

    folder.mkdir(parents=True, exist_ok=True)

    (folder / f"{tx_id}_investigation.json").write_text(
        json.dumps(report, indent=2, default=str)
    )

    evidence = report["evidence"]

    lines = [
        "# ORES SENTINEL - Investigation",
        "",
        f"Transaction: {tx_id}",
        f"Decision: {report['final_decision']}",
        f"Policy: {report['policy_version']}",
        "Status: SIMULATION ONLY",
        "",
        "## Transaction evidence",
        ""
    ]

    for key, value in evidence.items():

        if isinstance(value, float):
            value = round(value, 4)

        lines.append(
            f"- {key.replace('_', ' ').capitalize()}: {value}"
        )

    lines.extend(["", "## Decision rationale", ""])

    if report["triggered_rules"]:

        for rule in report["triggered_rules"]:
            lines.append(
                f"- {rule['rule']}: {rule['explanation']}"
            )

    else:
        lines.append(
            "No configured escalation rule was triggered."
        )

    lines.extend(["", "## Limitations", ""])

    for limitation in report["limitations"]:
        lines.append(f"- {limitation}")

    lines.extend([
        "",
        f"Processing time: {report['elapsed_seconds']} seconds",
        "LLM calls: 0"
    ])

    (folder / f"{tx_id}_report.md").write_text(
        "\n".join(lines)
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=int, required=True)
    args = parser.parse_args()

    report = investigate(args.id)
    save_report(report)

    print("\nORES SENTINEL - DETERMINISTIC INVESTIGATION")
    print("=" * 60)
    print(json.dumps(report, indent=2, default=str))

    con.close()
