from pathlib import Path
import json
import time

import pandas as pd

from engine import investigate, save_report, con

ROOT = Path(__file__).resolve().parents[2]

pilot = pd.read_csv(
    ROOT / "reports/agent_batch_results.csv"
)

assert pilot["transaction_id"].is_unique

results = []

start = time.perf_counter()

print("ORES SENTINEL - DETERMINISTIC BENCHMARK")
print("=" * 60)

for i, (_, row) in enumerate(
    pilot.iterrows(), start=1
):

    tx_id = int(row["transaction_id"])
    case_start = time.perf_counter()

    try:

        report = investigate(tx_id)
        save_report(report)

        decision = report["final_decision"]

        rules = [
            r["rule"]
            for r in report["triggered_rules"]
        ]

        error = None

    except Exception as exc:

        decision = "ESCALATE"
        rules = ["EXECUTION_FAILURE"]
        error = str(exc)

    elapsed = time.perf_counter() - case_start

    # Fraud labels are only used for evaluation.
    results.append({
        "transaction_id": tx_id,
        "actual_fraud": int(row["actual_fraud"]),
        "amount": float(row["amount"]),
        "decision": decision,
        "triggered_rules": rules,
        "elapsed_seconds": elapsed,
        "error": error
    })

    print(
        f"[{i}/{len(pilot)}] "
        f"{tx_id} | {decision} | "
        f"{elapsed:.4f}s",
        flush=True
    )

r = pd.DataFrame(results)

fraud = r["actual_fraud"] == 1
keep = r["decision"] == "ESCALATE"

tp = int((fraud & keep).sum())
fp = int((~fraud & keep).sum())
fn = int((fraud & ~keep).sum())
tn = int((~fraud & ~keep).sum())

missed_value = float(
    r.loc[fraud & ~keep, "amount"].sum()
)

benefit = (
    (fn + tn) * 10
    + tn * 10
    - missed_value * 0.70
)

summary = {
    "status": "EXPLORATORY_PILOT_ONLY",
    "architecture": "PURE_DETERMINISTIC",
    "sample_size": len(r),
    "human_reviews": tp + fp,
    "genuine_fraud_retained": tp,
    "additional_fraud_missed": fn,
    "false_alerts_eliminated": tn,
    "fraud_retention": tp / max(int(fraud.sum()), 1),
    "false_alert_reduction": tn / max(int((~fraud).sum()), 1),
    "workload_reduction": (fn + tn) / len(r),
    "additional_missed_fraud_value": missed_value,
    "estimated_incremental_benefit_before_agent_cost": benefit,
    "average_investigation_seconds": float(
        r["elapsed_seconds"].mean()
    ),
    "execution_errors": int(r["error"].notna().sum()),
    "llm_calls": 0,
    "total_elapsed_seconds": round(
        time.perf_counter() - start, 4
    )
}

r.to_csv(
    ROOT / "reports/deterministic_batch_results.csv",
    index=False
)

(ROOT / "reports/deterministic_batch_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nDETERMINISTIC EVALUATION RESULTS")
print("=" * 60)
print(json.dumps(summary, indent=2))

con.close()
