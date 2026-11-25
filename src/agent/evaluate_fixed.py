from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

import duckdb
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=30)
args = parser.parse_args()

if args.count < 1:
    raise SystemExit("Count must be positive.")

start = time.perf_counter()

primary = joblib.load(
    ROOT / "models/trained/advanced_xgboost.joblib"
)

policy = json.loads(
    (ROOT / "reports/recommended_policy.json").read_text()
)

threshold = policy["recommended_policy"]["threshold"]

con = duckdb.connect()

source = str(
    ROOT / "data/features/advanced_features.parquet"
)

total = con.execute(
    "SELECT COUNT(*) FROM read_parquet(?)",
    [source]
).fetchone()[0]

df = con.execute("""
    SELECT *
    FROM read_parquet(?)
    ORDER BY transaction_time, transaction_id
    LIMIT ? OFFSET ?
""", [
    source,
    int(total * 0.85) - int(total * 0.70),
    int(total * 0.70)
]).df()

con.close()

X = df[primary["features"]].copy()

for col, mapping in primary["category_maps"].items():
    X[col] = X[col].map(mapping).fillna(-1)

df["primary_risk_score"] = (
    primary["model"].predict_proba(
        X.astype("float32")
    )[:, 1]
)

alerts = df.loc[
    df["primary_risk_score"] >= threshold
].copy()


original = pd.read_csv(
    ROOT / "reports/agent_batch_results.csv"
)

sample = alerts.loc[
    alerts["transaction_id"].isin(
        original["transaction_id"]
    )
].sort_values("transaction_time")

assert len(sample) == len(original)
assert set(sample["transaction_id"]) == set(
    original["transaction_id"]
)

results = []

print("ORES SENTINEL - FIXED WORKFLOW BENCHMARK")
print("=" * 60)
print(f"Available primary alerts: {len(alerts):,}")
print(f"Selected investigations: {len(sample):,}")
print("Fraud labels withheld from agent.")

for i, (_, row) in enumerate(
    sample.iterrows(), start=1
):

    tx_id = int(row["transaction_id"])

    print(
        f"\n[{i}/{len(sample)}] "
        f"Investigating transaction {tx_id}",
        flush=True
    )

    case_start = time.perf_counter()

    report_path = (
        ROOT / "reports/agent_fixed"
        / f"{tx_id}_investigation.json"
    )

    # Remove stale results before running.
    if report_path.exists():
        report_path.unlink()

    try:

        process = subprocess.run([
            sys.executable,
            str(ROOT / "src/agent/investigate_fixed.py"),
            "--id",
            str(tx_id)
        ],
            capture_output=True,
            text=True,
            timeout=600
        )

        if process.returncode != 0:
            raise RuntimeError(
                process.stderr[-500:]
            )

        report = json.loads(report_path.read_text())

        if report["transaction_id"] != tx_id:
            raise ValueError("Transaction mismatch")

        decision = report["final_decision"]

        if decision not in {"ESCALATE", "MONITOR"}:
            raise ValueError("Invalid decision")

        verification = report.get("verification", {})

        passed = verification.get(
            "structural_checks_passed", False
        )

        if not passed:
            decision = "ESCALATE"

        tools = report.get("trace", [])
        error = None

    except Exception as exc:

        # Fail safely: retain the alert.
        decision = "ESCALATE"
        passed = False
        tools = []
        error = str(exc)

    elapsed = time.perf_counter() - case_start

    # Labels are used only by the evaluator.
    result = {
        "transaction_id": tx_id,
        "amount": float(row["amount"]),
        "primary_risk_score": float(
            row["primary_risk_score"]
        ),
        "actual_fraud": int(row["fraud_label"]),
        "agent_decision": decision,
        "verification_passed": passed,
        "tools_used": tools,
        "elapsed_seconds": round(elapsed, 2),
        "error": error
    }

    results.append(result)

    print(
        f"Decision: {decision} | "
        f"Tools: {len(tools)} | "
        f"Time: {elapsed:.2f}s",
        flush=True
    )

    # Save progress after every investigation.
    pd.DataFrame(results).to_csv(
        ROOT / "reports/fixed_batch_results.csv",
        index=False
    )

r = pd.DataFrame(results)

fraud = r["actual_fraud"] == 1
legitimate = ~fraud

keep = r["agent_decision"] == "ESCALATE"

tp = int((fraud & keep).sum())
fp = int((legitimate & keep).sum())
fn = int((fraud & ~keep).sum())
tn = int((legitimate & ~keep).sum())

baseline_fraud = int(fraud.sum())
baseline_false = int(legitimate.sum())

baseline_value = float(
    r.loc[fraud, "amount"].sum()
)

retained_value = float(
    r.loc[fraud & keep, "amount"].sum()
)

missed_value = baseline_value - retained_value

review_savings = int((~keep).sum()) * 10
false_alert_savings = tn * 10
recovery_lost = missed_value * 0.70

summary = {
    "status": "EXPLORATORY_PILOT_ONLY",
    "dataset": "chronological_validation",
    "sample_size": len(r),
    "baseline_fraud_alerts": baseline_fraud,
    "baseline_false_alerts": baseline_false,
    "agent_escalations": tp + fp,
    "agent_monitor_recommendations": tn + fn,
    "genuine_fraud_retained": tp,
    "false_alerts_retained": fp,
    "additional_fraud_missed": fn,
    "false_alerts_eliminated": tn,
    "fraud_retention": (
        tp / baseline_fraud
        if baseline_fraud else None
    ),
    "false_alert_reduction": (
        tn / baseline_false
        if baseline_false else None
    ),
    "precision": (
        tp / (tp + fp)
        if tp + fp else None
    ),
    "workload_reduction": (
        (tn + fn) / len(r)
    ),
    "additional_missed_fraud_value": missed_value,
    "estimated_incremental_benefit_before_agent_cost": (
        review_savings
        + false_alert_savings
        - recovery_lost
    ),
    "average_investigation_seconds": float(
        r["elapsed_seconds"].mean()
    ),
    "verification_failures": int(
        (~r["verification_passed"]).sum()
    ),
    "execution_errors": int(
        r["error"].notna().sum()
    ),
    "total_elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

(ROOT / "reports/fixed_batch_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nORES SENTINEL - FIXED WORKFLOW EVALUATION RESULTS")
print("=" * 60)
print(json.dumps(summary, indent=2))
