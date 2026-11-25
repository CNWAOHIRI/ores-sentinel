from pathlib import Path
import json

import duckdb
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

REVIEW_COST = 10
FALSE_ALERT_COST = 10
RECOVERY_RATE = 0.70

secondary = joblib.load(
    ROOT / "models/trained/secondary_catboost.joblib"
)

financial_policy = json.loads(
    (ROOT / "reports/secondary_financial_policy.json").read_text()
)

stat_threshold = secondary["threshold"]

fin_threshold = financial_policy[
    "financially_optimised_policy"
]["threshold"]

pilot = pd.read_csv(
    ROOT / "reports/agent_batch_results.csv"
)

assert pilot["transaction_id"].is_unique

con = duckdb.connect()
con.register("pilot", pilot)

source = str(
    ROOT / "data/features/advanced_features.parquet"
)

df = con.execute("""
    SELECT
        a.* EXCLUDE (fraud_label),
        p.primary_risk_score,
        p.actual_fraud,
        p.agent_decision,
        p.verification_passed,
        p.elapsed_seconds
    FROM read_parquet(?) a
    INNER JOIN pilot p
        ON a.transaction_id = p.transaction_id
    ORDER BY a.transaction_time, a.transaction_id
""", [source]).df()

con.close()

assert len(df) == len(pilot)

X = df[secondary["features"]].copy()

for col in X.columns:

    if col in secondary["categorical_features"]:

        X[col] = X[col].fillna(
            "UNKNOWN"
        ).astype(str)

    else:

        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        ).replace(
            [np.inf, -np.inf], np.nan
        ).astype("float32")

df["secondary_score"] = (
    secondary["model"].predict_proba(X)[:, 1]
)

# Decisions are constructed without fraud labels.

all_alerts = np.ones(len(df), dtype=bool)
no_agent = np.zeros(len(df), dtype=bool)

stat_keep = (
    df["secondary_score"].to_numpy()
    >= stat_threshold
)

fin_keep = (
    df["secondary_score"].to_numpy()
    >= fin_threshold
)

agent_keep = (
    df["agent_decision"].eq("ESCALATE")
    | ~df["verification_passed"].eq(True)
).to_numpy()

hybrid_stat_keep = stat_keep | agent_keep
hybrid_fin_keep = fin_keep | agent_keep

architectures = {
    "A_Primary_ML": (
        all_alerts, no_agent
    ),
    "B1_Statistical_Dual_ML": (
        stat_keep, no_agent
    ),
    "B2_Financial_Dual_ML": (
        fin_keep, no_agent
    ),
    "C_Agentic": (
        agent_keep, all_alerts
    ),
    "D1_Statistical_Hybrid": (
        hybrid_stat_keep, ~stat_keep
    ),
    "D2_Financial_Hybrid": (
        hybrid_fin_keep, ~fin_keep
    )
}

# Labels are accessed only for evaluation.

fraud = df["actual_fraud"].to_numpy() == 1
legitimate = ~fraud

amount = df["amount"].to_numpy()
latency = df["elapsed_seconds"].to_numpy()

baseline_fraud = int(fraud.sum())
baseline_false = int(legitimate.sum())

baseline_value = float(
    amount[fraud].sum()
)

baseline_net = (
    baseline_value * RECOVERY_RATE
    - len(df) * REVIEW_COST
    - baseline_false * FALSE_ALERT_COST
)

results = []

for name, (keep, agent_calls) in architectures.items():

    tp = int((fraud & keep).sum())
    fp = int((legitimate & keep).sum())

    fn = int((fraud & ~keep).sum())
    tn = int((legitimate & ~keep).sum())

    retained_value = float(
        amount[fraud & keep].sum()
    )

    net = (
        retained_value * RECOVERY_RATE
        - (tp + fp) * REVIEW_COST
        - fp * FALSE_ALERT_COST
    )

    results.append({
        "architecture": name,
        "cases": len(df),
        "human_reviews": tp + fp,
        "fraud_retained": tp,
        "false_alerts_retained": fp,
        "fraud_missed": fn,
        "false_alerts_eliminated": tn,
        "fraud_retention_pct": round(
            100 * tp / baseline_fraud, 2
        ),
        "false_alert_reduction_pct": round(
            100 * tn / baseline_false, 2
        ),
        "workload_reduction_pct": round(
            100 * (fn + tn) / len(df), 2
        ),
        "precision_pct": round(
            100 * tp / max(tp + fp, 1), 2
        ),
        "missed_fraud_value": round(
            baseline_value - retained_value, 2
        ),
        "agent_investigations": int(
            agent_calls.sum()
        ),
        "estimated_agent_seconds": round(
            float(latency[agent_calls].sum()), 2
        ),
        "estimated_net_benefit": round(net, 2),
        "incremental_benefit": round(
            net - baseline_net, 2
        )
    })

    df[name] = np.where(
        keep, "ESCALATE", "MONITOR"
    )

comparison = pd.DataFrame(results)

comparison.to_csv(
    ROOT / "reports/architecture_comparison.csv",
    index=False
)

decision_columns = [
    "transaction_id",
    "amount",
    "actual_fraud",
    "primary_risk_score",
    "secondary_score",
    *architectures.keys()
]

df[decision_columns].to_csv(
    ROOT / "reports/architecture_case_comparison.csv",
    index=False
)

report = {
    "status": "EXPLORATORY_PILOT_ONLY",
    "sample_size": len(df),
    "statistical_threshold": stat_threshold,
    "financial_threshold": fin_threshold,
    "baseline_fraud": baseline_fraud,
    "baseline_false_alerts": baseline_false,
    "results": results
}

(ROOT / "reports/architecture_comparison.json").write_text(
    json.dumps(report, indent=2)
)

print("\nORES SENTINEL - ARCHITECTURE COMPARISON")
print("=" * 80)

columns = [
    "architecture",
    "human_reviews",
    "fraud_missed",
    "false_alerts_eliminated",
    "agent_investigations",
    "incremental_benefit"
]

print(
    comparison[columns].to_string(index=False)
)

print("\nFULL PERFORMANCE RESULTS")
print(json.dumps(report, indent=2))

print("\nComparison reports saved successfully.")
