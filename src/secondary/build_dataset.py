from pathlib import Path
import gc
import time
import json

import duckdb
import joblib
import numpy as np
import pandas as pd
import psutil

from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/features/advanced_features.parquet"
MODEL = ROOT / "models/trained/advanced_xgboost.joblib"
OUTPUT = ROOT / "data/features/secondary_training.parquet"
POLICY = ROOT / "reports/recommended_policy.json"

start = time.perf_counter()

bundle = joblib.load(MODEL)
features = list(bundle["features"])

policy = json.loads(POLICY.read_text())
threshold = policy["recommended_policy"]["threshold"]

del bundle
gc.collect()

assert "fraud_label" not in features
assert "transaction_id" not in features

print("Loading historical development data...", flush=True)

con = duckdb.connect()
con.execute("SET memory_limit = '3GB'")
con.execute("SET threads = 4")

total = con.execute(
    "SELECT COUNT(*) FROM read_parquet(?)",
    [str(DATA)]
).fetchone()[0]

df = con.execute("""
    SELECT *
    FROM read_parquet(?)
    ORDER BY transaction_time, transaction_id
    LIMIT ?
""", [str(DATA), int(total * 0.70)]).df()

con.close()

print(f"Development records: {len(df):,}")
print(f"Primary alert threshold: {threshold:.4f}")

results = []
summaries = []

for fold, fraction in enumerate(
    [0.30, 0.40, 0.50, 0.60], start=1
):

    train_end = int(total * fraction)
    score_end = int(total * (fraction + 0.10) + 0.00001)

    train = df.iloc[:train_end]
    score = df.iloc[train_end:score_end]

    X_train = train[features].copy()
    X_score = score[features].copy()

    y_train = train["fraud_label"].astype(int)

    # Fit categorical encodings only on past data.
    for col in features:

        if not pd.api.types.is_numeric_dtype(
            X_train[col]
        ):
            categories = (
                X_train[col].dropna().unique()
            )

            mapping = {
                value: i
                for i, value in enumerate(categories)
            }

            X_train[col] = (
                X_train[col].map(mapping).fillna(-1)
            )

            X_score[col] = (
                X_score[col].map(mapping).fillna(-1)
            )

    X_train = X_train.astype("float32")
    X_score = X_score.astype("float32")

    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())

    print(f"\nTRAINING WINDOW {fold}/4", flush=True)
    print(f"Training: {len(train):,}")
    print(f"Scoring: {len(score):,}")

    model = XGBClassifier(
        n_estimators=435,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negatives / max(positives, 1),
        tree_method="hist",
        max_bin=128,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=4
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_score)[:, 1]

    flagged = probabilities >= threshold

    cases = score.loc[flagged].copy()

    cases["primary_risk_score"] = probabilities[flagged]
    cases["training_fold"] = fold

    fraud = int(cases["fraud_label"].sum())
    false_alerts = len(cases) - fraud

    summary = {
        "fold": fold,
        "training_records": len(train),
        "scored_records": len(score),
        "flagged_records": len(cases),
        "genuine_fraud": fraud,
        "false_alerts": false_alerts
    }

    summaries.append(summary)
    results.append(cases)

    print(json.dumps(summary, indent=2))

    del model, X_train, X_score
    del y_train, probabilities, cases
    gc.collect()

    memory = psutil.virtual_memory()

    print(
        f"Available memory: "
        f"{memory.available / 1024**3:.2f} GB",
        flush=True
    )

secondary = pd.concat(results, ignore_index=True)

assert secondary["transaction_id"].is_unique

con = duckdb.connect()
con.register("secondary", secondary)

con.execute(
    "COPY secondary TO ? (FORMAT PARQUET)",
    [str(OUTPUT)]
)

con.close()

fraud = int(secondary["fraud_label"].sum())

report = {
    "secondary_training_records": len(secondary),
    "genuine_fraud": fraud,
    "false_alerts": len(secondary) - fraud,
    "fraud_rate": fraud / max(len(secondary), 1),
    "primary_threshold": threshold,
    "training_windows": summaries,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

report_path = (
    ROOT / "reports/secondary_dataset_summary.json"
)

report_path.write_text(
    json.dumps(report, indent=2)
)

print("\nORES SENTINEL - SECONDARY TRAINING DATASET")
print("=" * 60)
print(json.dumps(report, indent=2))

print(f"\nDataset saved to: {OUTPUT}")
print(f"Report saved to: {report_path}")
