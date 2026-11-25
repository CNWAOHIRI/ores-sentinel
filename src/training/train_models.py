from pathlib import Path
import time
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/features/baseline_features.parquet"
MODELS = ROOT / "models/trained"
REPORTS = ROOT / "reports"

MODELS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

print("Loading historical transactions...", flush=True)

df = pd.read_parquet(DATA)
df = df.sort_values(
    ["transaction_time", "transaction_id"]
).reset_index(drop=True)

categorical = [
    "product",
    "card_network",
    "card_type"
]

numerical = [
    "amount",
    "log_amount",
    "fractional_amount",
    "relative_hour",
    "relative_day",
    "has_identity",
    "missing_address",
    "missing_email"
]

features = numerical + categorical

X = df[features]
y = df["fraud_label"].astype(int)

n = len(df)
cut1 = df.iloc[int(n * 0.70)]["transaction_time"]
cut2 = df.iloc[int(n * 0.85)]["transaction_time"]

train = df["transaction_time"] < cut1
val = (
    (df["transaction_time"] >= cut1)
    & (df["transaction_time"] < cut2)
)
test = df["transaction_time"] >= cut2

X_train, y_train = X[train], y[train]
X_val, y_val = X[val], y[val]
X_test, y_test = X[test], y[test]

print("\nChronological dataset split:")

for name, labels in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", y_test)
]:
    print(
        f"{name}: {len(labels):,} records | "
        f"Fraud rate: {labels.mean():.2%}"
    )

def preprocessor():
    return ColumnTransformer([
        ("numeric", StandardScaler(), numerical),
        ("category", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        ), categorical)
    ])

ratio = (
    (y_train == 0).sum()
    / (y_train == 1).sum()
)

models = {
    "logistic_regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),
    "xgboost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        tree_method="hist",
        scale_pos_weight=ratio,
        eval_metric="aucpr",
        n_jobs=2,
        random_state=42
    )
}

results = []

for name, estimator in models.items():

    print(f"\nTraining {name}...", flush=True)
    start = time.time()

    pipeline = Pipeline([
        ("preprocessing", preprocessor()),
        ("model", estimator)
    ])

    pipeline.fit(X_train, y_train)

    training_time = time.time() - start

    # Select threshold using validation data only.
    val_scores = pipeline.predict_proba(X_val)[:, 1]

    p, r, thresholds = precision_recall_curve(
        y_val, val_scores
    )

    f1 = (
        2 * p[:-1] * r[:-1]
        / np.maximum(p[:-1] + r[:-1], 1e-12)
    )

    threshold = float(thresholds[np.argmax(f1)])

    # Evaluate using untouched chronological test data.
    scores = pipeline.predict_proba(X_test)[:, 1]
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    fraud_amount = df.loc[test, "amount"].to_numpy()
    actual = y_test.to_numpy()

    detected_value = fraud_amount[
        (actual == 1) & (predictions == 1)
    ].sum()

    missed_value = fraud_amount[
        (actual == 1) & (predictions == 0)
    ].sum()

    result = {
        "model": name,
        "training_seconds": round(training_time, 2),
        "threshold": round(threshold, 6),
        "roc_auc": round(
            roc_auc_score(y_test, scores), 4
        ),
        "average_precision": round(
            average_precision_score(y_test, scores), 4
        ),
        "precision": round(
            precision_score(y_test, predictions,
                            zero_division=0), 4
        ),
        "recall": round(
            recall_score(y_test, predictions), 4
        ),
        "f1": round(
            f1_score(y_test, predictions), 4
        ),
        "fraud_detected": int(tp),
        "fraud_missed": int(fn),
        "false_alerts": int(fp),
        "legitimate_correct": int(tn),
        "false_positive_rate": round(
            fp / max(fp + tn, 1), 4
        ),
        "fraud_value_detected": round(
            float(detected_value), 2
        ),
        "fraud_value_missed": round(
            float(missed_value), 2
        )
    }

    results.append(result)

    joblib.dump(
        {
            "pipeline": pipeline,
            "threshold": threshold,
            "features": features
        },
        MODELS / f"{name}.joblib"
    )

    print(json.dumps(result, indent=2))

comparison = pd.DataFrame(results)

comparison.to_csv(
    REPORTS / "model_comparison.csv",
    index=False
)

(REPORTS / "model_evaluation.json").write_text(
    json.dumps(results, indent=2)
)

print("\n" + "=" * 65)
print("ORES SENTINEL - MODEL COMPARISON")
print("=" * 65)

print(comparison[[
    "model",
    "roc_auc",
    "average_precision",
    "precision",
    "recall",
    "f1",
    "false_alerts"
]].to_string(index=False))

print("\nTraining complete.")
print(f"Models saved to: {MODELS}")
print(f"Reports saved to: {REPORTS}")
