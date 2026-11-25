from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

a = pd.read_csv(
    ROOT / "reports/agent_batch_results.csv"
)

b = pd.read_csv(
    ROOT / "reports/fixed_batch_results.csv"
)

assert a["transaction_id"].is_unique
assert b["transaction_id"].is_unique
assert set(a["transaction_id"]) == set(b["transaction_id"])

paired = a.merge(
    b,
    on="transaction_id",
    suffixes=("_agent", "_fixed")
)

disagreement = (
    paired["agent_decision_agent"]
    != paired["agent_decision_fixed"]
)

verification_failure = (
    ~paired["verification_passed_agent"].eq(True)
    | ~paired["verification_passed_fixed"].eq(True)
)

selected = paired.loc[
    disagreement | verification_failure
]

audit = []

print("ORES SENTINEL - WORKFLOW AUDIT")
print("=" * 65)

print(f"Cases evaluated: {len(paired)}")
print(f"Decision disagreements: {disagreement.sum()}")
print(f"Cases with verification failures: "
      f"{verification_failure.sum()}")

for _, row in selected.iterrows():

    tx_id = int(row["transaction_id"])

    case = {
        "transaction_id": tx_id,
        "actual_fraud": int(row["actual_fraud_agent"]),
        "amount": float(row["amount_agent"]),
        "primary_risk_score": float(
            row["primary_risk_score_agent"]
        ),
        "workflows": {}
    }

    for name, folder in [
        ("autonomous", "agent"),
        ("fixed", "agent_fixed")
    ]:

        path = (
            ROOT / "reports" / folder
            / f"{tx_id}_investigation.json"
        )

        if not path.exists():
            case["workflows"][name] = {
                "error": "Report missing"
            }
            continue

        report = json.loads(path.read_text())

        case["workflows"][name] = {
            "decision": report.get("final_decision"),
            "assessment": report.get("assessment"),
            "verification": report.get("verification"),
            "tool_trace": report.get("trace"),
            "evidence": report.get("evidence")
        }

    auto = case["workflows"]["autonomous"]
    fixed = case["workflows"]["fixed"]

    case["identical_evidence_values"] = (
        auto.get("evidence") is not None
        and auto.get("evidence") == fixed.get("evidence")
    )

    audit.append(case)

    print("\n" + "=" * 65)
    print(json.dumps(case, indent=2, default=str))

output = ROOT / "reports/workflow_audit.json"

output.write_text(
    json.dumps(audit, indent=2, default=str)
)

print(f"\nAudit saved: {output}")
