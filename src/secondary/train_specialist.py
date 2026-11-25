from pathlib import Path
import json
import time

import duckdb
import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[2]

start = time.perf_counter()

primary = joblib.load(
    ROOT / "models/trained/advanced_xgboost.joblib"
)

policy = json.loads(
    (ROOT / "reports/recommended_policy.json").read_text()
)

primary_threshold = policy["recommended_policy"]["threshold"]

primary_features = list(primary["features"])

features = primary_features + ["primary_risk_score"]

categorical = [
    c for c in ["product", "card_network", "card_type"]
    if c in features
]

def prepare_secondary(df):
    X = df[features].copy()

    for col in features:
        if col in categorical:
            X[col] = X[col].fillna("UNKNOWN").astype(str)
        else:
            X[col] = pd.to_numeric(
                X[col], errors="coerce"
            ).replace(
                [np.inf, -np.inf], np.nan
            ).astype("float32")

    return X

con = duckdb.connect()
con.execute("SET memory_limit = '3GB'")
con.execute("SET threads = 4")

training = con.execute("""
    SELECT *
    FROM read_parquet(?)
    ORDER BY transaction_time, transaction_id
""", [
    str(ROOT / "data/features/secondary_training.parquet")
]).df()

assert training["transaction_id"].is_unique
assert "fraud_label" not in features
assert "training_fold" not in features
assert "transaction_id" not in features

X_train = prepare_secondary(training)
y_train = training["fraud_label"].astype(int)

print("ORES SENTINEL - SPECIALIST TRAINING")
print("=" * 60)
print(f"Training records: {len(training):,}")
print(f"Predictive features: {len(features)}")
print(f"Genuine fraud: {y_train.sum():,}")
print(f"False alerts: {(y_train == 0).sum():,}")

model = CatBoostClassifier(
    iterations=600,
    depth=6,
    learning_rate=0.05,
    loss_function="Logloss",
    eval_metric="AUC",
    l2_leaf_reg=5,
    random_seed=42,
    thread_count=4,
    verbose=100,
    allow_writing_files=False
)

model.fit(
    X_train,
    y_train,
    cat_features=categorical
)

print("\nPreparing chronological validation data...")

source = str(
    ROOT / "data/features/advanced_features.parquet"
)

total = con.execute(
    "SELECT COUNT(*) FROM read_parquet(?)",
    [source]
).fetchone()[0]

validation = con.execute("""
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

assert not set(training["transaction_id"]).intersection(
    validation["transaction_id"]
)

X_primary = validation[primary_features].copy()

for col, mapping in primary["category_maps"].items():
    X_primary[col] = (
        X_primary[col].map(mapping).fillna(-1)
    )

X_primary = X_primary.astype("float32")

primary_scores = primary["model"].predict_proba(
    X_primary
)[:, 1]

validation["primary_risk_score"] = primary_scores

alerts = validation.loc[
    primary_scores >= primary_threshold
].copy()

X_review = prepare_secondary(alerts)
y_review = alerts["fraud_label"].astype(int).to_numpy()

scores = model.predict_proba(X_review)[:, 1]

baseline_tp = int(y_review.sum())
baseline_fp = len(y_review) - baseline_tp

assert baseline_tp > 0 and baseline_fp > 0

print("\nPRIMARY MODEL VALIDATION")
print(f"Flagged transactions: {len(alerts):,}")
print(f"Genuine fraud: {baseline_tp:,}")
print(f"False alerts: {baseline_fp:,}")

results = []

for threshold in np.linspace(0, 1, 1001):

    retain = scores >= threshold

    tp = int(((y_review == 1) & retain).sum())
    fp = int(((y_review == 0) & retain).sum())

    fn = baseline_tp - tp

    fraud_retention = tp / baseline_tp

    false_alert_reduction = (
        baseline_fp - fp
    ) / baseline_fp

    results.append({
        "threshold": float(threshold),
        "retained_alerts": tp + fp,
        "genuine_fraud_retained": tp,
        "false_alerts_retained": fp,
        "additional_fraud_missed": fn,
        "fraud_retention": fraud_retention,
        "false_alert_reduction": false_alert_reduction,
        "precision": tp / max(tp + fp, 1),
        "workload_reduction": (
            1 - (tp + fp) / len(alerts)
        )
    })

eligible = [
    r for r in results
    if r["fraud_retention"] >= 0.95
]

best = max(
    eligible,
    key=lambda r: (
        r["false_alert_reduction"],
        r["fraud_retention"]
    )
)

retain = scores >= best["threshold"]

amounts = alerts["amount"].to_numpy()

report = {
    "status": "DEVELOPMENT_VALIDATION_ONLY",
    "training_records": len(training),
    "features": len(features),
    "validation_transactions": len(validation),
    "primary_alerts": len(alerts),
    "primary_genuine_fraud": baseline_tp,
    "primary_false_alerts": baseline_fp,
    "primary_precision": baseline_tp / len(alerts),
    "secondary_roc_auc": float(
        roc_auc_score(y_review, scores)
    ),
    "secondary_average_precision": float(
        average_precision_score(y_review, scores)
    ),
    "recommended_secondary_policy": best,
    "overall_fraud_recall": (
        best["genuine_fraud_retained"]
        / int(validation["fraud_label"].sum())
    ),
    "additional_missed_fraud_value": float(
        amounts[(y_review == 1) & ~retain].sum()
    ),
    "gross_review_cost_savings": (
        len(alerts) - best["retained_alerts"]
    ) * 10,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

joblib.dump({
    "model": model,
    "features": features,
    "categorical_features": categorical,
    "threshold": best["threshold"],
    "primary_threshold": primary_threshold,
    "status": "SIMULATION_ONLY"
}, ROOT / "models/trained/secondary_catboost.joblib")

pd.DataFrame(results).to_csv(
    ROOT / "reports/secondary_threshold_comparison.csv",
    index=False
)

importance = pd.DataFrame({
    "feature": features,
    "importance": model.get_feature_importance()
}).sort_values("importance", ascending=False)

importance.to_csv(
    ROOT / "reports/secondary_feature_importance.csv",
    index=False
)

(ROOT / "reports/secondary_evaluation.json").write_text(
    json.dumps(report, indent=2)
)

print("\nSECONDARY MODEL RESULTS")
print("=" * 60)
print(json.dumps(report, indent=2))

print("\nTOP 15 SECONDARY MODEL FEATURES")
print(importance.head(15).to_string(index=False))

print("\nSpecialist model saved successfully.")
