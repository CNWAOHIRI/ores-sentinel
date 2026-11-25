from pathlib import Path
import time
import json
import joblib
import gc

import numpy as np
import pandas as pd
import shap

from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/features/advanced_features.parquet"
MODELS = ROOT / "models/trained"
REPORTS = ROOT / "reports"

if not DATA.exists():
    raise FileNotFoundError(
        "Run src/features/build_advanced.py first."
    )

print("Loading advanced feature dataset...", flush=True)

df = pd.read_parquet(DATA)

df.sort_values(
    ["transaction_time", "transaction_id"],
    inplace=True
)
df.reset_index(drop=True, inplace=True)

excluded = [
    "transaction_id",
    "transaction_time",
    "fraud_label",
    "relative_day"
]

categorical = [
    "product",
    "card_network",
    "card_type"
]

n = len(df)

cut1 = df.iloc[int(n * 0.70)]["transaction_time"]
cut2 = df.iloc[int(n * 0.85)]["transaction_time"]

train_mask = df["transaction_time"] < cut1

val_mask = (
    (df["transaction_time"] >= cut1)
    & (df["transaction_time"] < cut2)
)

test_mask = df["transaction_time"] >= cut2

# Learn category mappings from training data only.
category_maps = {}

for col in categorical:
    values = df.loc[train_mask, col].dropna().unique()
    mapping = {
        value: index
        for index, value in enumerate(sorted(values))
    }
    category_maps[col] = mapping
    df[col] = df[col].map(mapping).fillna(-1)

features = [
    col for col in df.columns
    if col not in excluded
]

X_train = df.loc[train_mask, features].astype("float32")
X_val = df.loc[val_mask, features].astype("float32")
X_test = df.loc[test_mask, features].astype("float32")

y_train = df.loc[train_mask, "fraud_label"].astype(int)
y_val = df.loc[val_mask, "fraud_label"].astype(int)
y_test = df.loc[test_mask, "fraud_label"].astype(int)

test_amounts = df.loc[test_mask, "amount"].to_numpy()

del df
gc.collect()

print(f"\nPredictive features: {len(features)}")
print(f"Training records: {len(X_train):,}")
print(f"Validation records: {len(X_val):,}")
print(f"Testing records: {len(X_test):,}")

ratio = (
    (y_train == 0).sum()
    / (y_train == 1).sum()
)

model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_alpha=0.5,
    reg_lambda=2.0,
    min_child_weight=5,
    max_bin=128,
    tree_method="hist",
    scale_pos_weight=ratio,
    eval_metric="aucpr",
    early_stopping_rounds=30,
    n_jobs=2,
    random_state=42
)

print("\nTraining advanced XGBoost...", flush=True)

start = time.time()

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=25
)

training_time = time.time() - start

del X_train
gc.collect()

# Select threshold using validation data.
val_scores = model.predict_proba(X_val)[:, 1]

p, r, thresholds = precision_recall_curve(
    y_val, val_scores
)

f1 = (
    2 * p[:-1] * r[:-1]
    / np.maximum(p[:-1] + r[:-1], 1e-12)
)

threshold = float(thresholds[np.argmax(f1)])

# Benchmark against the previous chronological test set.
scores = model.predict_proba(X_test)[:, 1]
predictions = (scores >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

actual = y_test.to_numpy()

result = {
    "model": "advanced_xgboost",
    "features": len(features),
    "training_seconds": round(training_time, 2),
    "best_iteration": int(model.best_iteration),
    "threshold": threshold,
    "roc_auc": round(
        roc_auc_score(y_test, scores), 4
    ),
    "average_precision": round(
        average_precision_score(y_test, scores), 4
    ),
    "precision": round(
        precision_score(
            y_test, predictions, zero_division=0
        ), 4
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
    "false_positive_rate": round(
        fp / max(fp + tn, 1), 4
    ),
    "fraud_value_detected": round(float(
        test_amounts[
            (actual == 1) & (predictions == 1)
        ].sum()
    ), 2),
    "fraud_value_missed": round(float(
        test_amounts[
            (actual == 1) & (predictions == 0)
        ].sum()
    ), 2)
}

joblib.dump(
    {
        "model": model,
        "features": features,
        "threshold": threshold,
        "category_maps": category_maps
    },
    MODELS / "advanced_xgboost.joblib"
)

(REPORTS / "advanced_evaluation.json").write_text(
    json.dumps(result, indent=2)
)

print("\nADVANCED MODEL PERFORMANCE")
print(json.dumps(result, indent=2))

print("\nGenerating SHAP explanations...", flush=True)

# Use only 500 records to limit computation.
sample = X_val.sample(
    n=min(500, len(X_val)),
    random_state=42
)

# Match the trees used by early-stopped predictions.
best_booster = model.get_booster()[
    :model.best_iteration + 1
]

explainer = shap.TreeExplainer(best_booster)
shap_values = explainer.shap_values(sample)

importance = pd.DataFrame({
    "feature": features,
    "mean_absolute_shap": np.abs(
        shap_values
    ).mean(axis=0)
}).sort_values(
    "mean_absolute_shap",
    ascending=False
)

importance.to_csv(
    REPORTS / "shap_feature_importance.csv",
    index=False
)

print("\nTOP 15 PREDICTIVE FEATURES")
print(importance.head(15).to_string(index=False))

print("\nAdvanced training complete.")
print(f"Models: {MODELS}")
print(f"Reports: {REPORTS}")
