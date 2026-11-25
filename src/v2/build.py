from pathlib import Path
import json
import time
import gc
import html

import duckdb
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/features"
REPORTS = ROOT / "reports/v2"
MODELS = ROOT / "models/v2"

START = time.perf_counter()
SEED = 42

REVIEW_COST = 10
FALSE_ALERT_COST = 10
RECOVERY_RATE = 0.70
MAX_ALERT_RATE = 0.05

REPORTS.mkdir(exist_ok=True, parents=True)
MODELS.mkdir(exist_ok=True, parents=True)


def stage(name):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70, flush=True)


def save_json(name, obj):
    (REPORTS / name).write_text(
        json.dumps(obj, indent=2, default=str)
    )


con = duckdb.connect(
    str(ROOT / "data/processed/sentinel.duckdb"),
    read_only=True
)

con.execute("SET threads = 4")
con.execute("SET memory_limit = '4GB'")

# ==========================================================
# PHASE 20D: IDENTITY INTELLIGENCE
# ==========================================================

stage("20D - IDENTITY AND DEVICE INTELLIGENCE")

con.execute("""
CREATE TEMP TABLE identity_base AS
SELECT
    t.TransactionID AS transaction_id,
    t.TransactionDT AS transaction_time,
    t.TransactionAmt AS amount,
    t.ProductCD AS product,

    CASE
        WHEN t.card1 IS NOT NULL
         AND t.card2 IS NOT NULL
        THEN CONCAT(t.card1, '|', t.card2)
        ELSE NULL
    END AS entity_key,

    CAST(t.addr1 AS VARCHAR) AS address,
    CAST(t.addr2 AS VARCHAR) AS address_region,

    LOWER(TRIM(t.P_emaildomain)) AS payer_email,
    LOWER(TRIM(t.R_emaildomain)) AS recipient_email,

    LOWER(TRIM(i.DeviceType)) AS device_type,
    LOWER(TRIM(i.DeviceInfo)) AS device_info,
    LOWER(TRIM(i.id_30)) AS operating_system,
    LOWER(TRIM(i.id_31)) AS browser,
    LOWER(TRIM(i.id_33)) AS screen,

    i.TransactionID IS NOT NULL AS has_identity

FROM train_transactions t

LEFT JOIN train_identity i
USING (TransactionID)
""")

n = con.execute("""
SELECT COUNT(*) FROM identity_base
""").fetchone()[0]

assert n == 590540

attributes = [
    "address",
    "address_region",
    "payer_email",
    "recipient_email",
    "device_type",
    "device_info",
    "operating_system",
    "browser",
    "screen"
]

history_sql = []

for a in attributes:

    history_sql.extend([
        f"""
        COUNT({a}) OVER (
            PARTITION BY entity_key
            ORDER BY transaction_time
            RANGE BETWEEN UNBOUNDED PRECEDING
            AND 1 PRECEDING
        ) AS {a}_history
        """,

        f"""
        COUNT(*) OVER (
            PARTITION BY entity_key, {a}
            ORDER BY transaction_time
            RANGE BETWEEN UNBOUNDED PRECEDING
            AND 1 PRECEDING
        ) AS {a}_seen
        """
    ])

con.execute(f"""
CREATE TEMP TABLE identity_history AS

SELECT
    *,
    {','.join(history_sql)}

FROM identity_base
WHERE entity_key IS NOT NULL
""")

identity = con.execute("""
SELECT
    b.*,
    h.* EXCLUDE (
        transaction_id,
        transaction_time,
        amount,
        product,
        entity_key,
        address,
        address_region,
        payer_email,
        recipient_email,
        device_type,
        device_info,
        operating_system,
        browser,
        screen,
        has_identity
    )

FROM identity_base b

LEFT JOIN identity_history h
USING (transaction_id)

ORDER BY transaction_time, transaction_id
""").df()

assert identity["transaction_id"].is_unique

train_end = int(n * .70)
val_end = int(n * .85)

train_slice = slice(0, train_end)
val_slice = slice(train_end, val_end)
test_slice = slice(val_end, n)

def unfamiliar(a):
    return (
        identity[a].notna()
        & (identity[f"{a}_history"] >= 5)
        & (identity[f"{a}_seen"] == 0)
    )

def rare(a):
    counts = (
        identity.iloc[train_slice][a]
        .value_counts()
    )

    frequency = identity[a].map(counts)

    return (
        identity[a].notna()
        & frequency.fillna(0).lt(20)
    )

signals = identity[["transaction_id"]].copy()

signals["I01"] = unfamiliar("device_info")
signals["I02"] = unfamiliar("device_type")
signals["I03"] = unfamiliar("operating_system")
signals["I04"] = unfamiliar("browser")
signals["I05"] = unfamiliar("screen")

signals["I06"] = rare("device_info")
signals["I07"] = rare("browser")
signals["I08"] = rare("operating_system")

signals["I09"] = unfamiliar("payer_email")
signals["I10"] = unfamiliar("recipient_email")

signals["I11"] = (
    identity["payer_email"].notna()
    & identity["recipient_email"].notna()
    & identity["payer_email"].ne(
        identity["recipient_email"]
    )
)

signals["I12"] = rare("payer_email")
signals["I13"] = unfamiliar("address")
signals["I14"] = unfamiliar("address_region")

signals["I15"] = (
    identity["address"].isna()
    & identity["address_region"].isna()
)

device_change = signals[
    ["I01", "I02", "I03", "I04", "I05"]
].sum(axis=1)

email_change = signals[
    ["I09", "I10"]
].any(axis=1)

address_change = signals[
    ["I13", "I14"]
].any(axis=1)

signals["I16"] = device_change >= 2

signals["I17"] = (
    (device_change >= 1) & email_change
)

signals["I18"] = (
    (device_change >= 1) & address_change
)

signals["I19"] = email_change & address_change

high_amount = identity.iloc[train_slice][
    "amount"
].quantile(.99)

signals["I20"] = (
    (identity["amount"] >= high_amount)
    & (
        (device_change >= 2)
        | (email_change & address_change)
    )
)

signals["identity_categories"] = (
    (device_change >= 1).astype(int)
    + email_change.astype(int)
    + address_change.astype(int)
    + signals["I15"].astype(int)
)

signals = signals.fillna(False)

con.register("identity_signals_df", signals)

con.execute("""
COPY identity_signals_df TO ?
(FORMAT PARQUET, COMPRESSION ZSTD)
""", [str(DATA / "identity_signals.parquet")])

print("Identity conditions: 20")

for c in [f"I{i:02d}" for i in range(1, 21)]:
    print(f"{c}: {int(signals[c].sum()):,}")

# ==========================================================
# PHASE 20E: NETWORK INTELLIGENCE
# ==========================================================

stage("20E - HISTORICAL NETWORK INTELLIGENCE")

# Count distinct proxy entities associated with an attribute
# strictly before the current transaction timestamp.

network = identity[["transaction_id"]].copy()

network_attributes = [
    "device_info",
    "browser",
    "payer_email",
    "address"
]

for a in network_attributes:

    print(f"Building historical relationships: {a}")

    result = con.execute(f"""
        WITH first_seen AS (

            SELECT
                {a} AS attribute_value,
                entity_key,
                MIN(transaction_time) AS first_time

            FROM identity_base

            WHERE {a} IS NOT NULL
              AND entity_key IS NOT NULL

            GROUP BY 1, 2
        ),

        new_entities AS (

            SELECT
                attribute_value,
                first_time,
                COUNT(*) AS new_count

            FROM first_seen

            GROUP BY 1, 2
        ),

        cumulative AS (

            SELECT
                attribute_value,
                first_time,

                SUM(new_count) OVER (
                    PARTITION BY attribute_value
                    ORDER BY first_time
                    ROWS BETWEEN UNBOUNDED PRECEDING
                    AND CURRENT ROW
                ) AS historical_entities

            FROM new_entities
        )

        SELECT
            b.transaction_id,

            COALESCE(
                c.historical_entities, 0
            ) AS historical_entities

        FROM identity_base b

        ASOF LEFT JOIN cumulative c

        ON b.{a} = c.attribute_value
        AND b.transaction_time > c.first_time

        ORDER BY
            b.transaction_time,
            b.transaction_id
    """).df()

    assert np.array_equal(
        result["transaction_id"].to_numpy(),
        network["transaction_id"].to_numpy()
    )

    network[f"{a}_entities"] = (
        result["historical_entities"]
        .astype("float32")
    )

network_rules = []

for i, a in enumerate(network_attributes, start=1):

    col = f"{a}_entities"

    eligible = (
        identity.iloc[train_slice][a].notna()
    )

    threshold = float(
        network.iloc[train_slice]
        .loc[eligible, col]
        .quantile(.99)
    )

    rule = f"N{i:02d}"

    network[rule] = (
        identity[a].notna()
        & (network[col] > threshold)
    )

    network_rules.append(rule)

    print(
        f"{rule}: {a}, "
        f"threshold={threshold:.0f}"
    )

network["N05"] = network["N01"] & signals["I01"]
network["N06"] = network["N02"] & signals["I04"]
network["N07"] = network["N03"] & signals["I09"]
network["N08"] = network["N04"] & signals["I13"]

network["N09"] = (
    network[network_rules].sum(axis=1) >= 2
)

network["N10"] = (
    network["N09"]
    & (identity["amount"] >= high_amount)
)

network["network_categories"] = (
    network[network_rules].sum(axis=1)
)

con.register("network_df", network)

con.execute("""
COPY network_df TO ?
(FORMAT PARQUET, COMPRESSION ZSTD)
""", [str(DATA / "network_features.parquet")])

print("Network conditions: 10")

del identity
del result
gc.collect()

# ==========================================================
# PHASE 20F: COMBINED FEATURE STORE
# ==========================================================

stage("20F - COMBINED INTELLIGENCE FEATURE STORE")

files = {
    "advanced": DATA / "advanced_features.parquet",
    "behavioural": DATA / "behavioural_signals.parquet",
    "velocity": DATA / "velocity_signals.parquet",
    "financial": DATA / "financial_signals.parquet",
    "identity": DATA / "identity_signals.parquet",
    "network": DATA / "network_features.parquet"
}

for name, path in files.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Required {name} file missing: {path}"
        )

base = con.execute("""
SELECT *
FROM read_parquet(?)
ORDER BY transaction_time, transaction_id
""", [str(files["advanced"])]).df()

assert len(base) == n
assert base["transaction_id"].is_unique

feature_frame = base.copy()

# Exclude labels, identifiers and absolute timestamps
# from the new intelligence modules.

for name in [
    "behavioural",
    "velocity",
    "financial",
    "identity",
    "network"
]:

    module = con.execute("""
        SELECT *
        FROM read_parquet(?)
    """, [str(files[name])]).df()

    assert module["transaction_id"].is_unique
    assert len(module) == n

    module = module.set_index("transaction_id")

    module = module.reindex(
        base["transaction_id"].to_numpy()
    )

    assert not module.isna().all(axis=1).any()

    allowed = [
        c for c in module.columns
        if (
            (
                len(c) == 3
                and c[0] in "BVFIN"
                and c[1:].isdigit()
            )
            or "categories" in c
            or c.endswith("_entities")
        )
    ]

    for c in allowed:

        feature_frame[f"{name}_{c}"] = (
            pd.to_numeric(
                module[c],
                errors="coerce"
            ).to_numpy()
        )

    print(f"{name}: {len(allowed)} features")

    del module

gc.collect()

# ==========================================================
# PHASE 21: PRIMARY ML REFERENCE
# ==========================================================

stage("21 - PRIMARY ML REFERENCE SCORING")

primary = joblib.load(
    ROOT / "models/trained/advanced_xgboost.joblib"
)

primary_X = base[primary["features"]].copy()

for col, mapping in primary["category_maps"].items():

    if col in primary_X.columns:

        primary_X[col] = (
            primary_X[col]
            .map(mapping)
            .fillna(-1)
        )

primary_X = primary_X.apply(
    pd.to_numeric, errors="coerce"
).astype("float32")

primary_scores = primary["model"].predict_proba(
    primary_X
)[:, 1]

del primary_X

y = base["fraud_label"].to_numpy(dtype=int)
amounts = base["amount"].to_numpy(dtype=float)
ids = base["transaction_id"].to_numpy()

# ==========================================================
# PHASE 22: UNSUPERVISED ANOMALY INTELLIGENCE
# ==========================================================

stage("22 - UNSUPERVISED ANOMALY INTELLIGENCE")

anomaly_cols = [
    c for c in feature_frame.columns
    if (
        c.startswith("behavioural_")
        or c.startswith("velocity_")
        or c.startswith("identity_")
        or c.startswith("network_")
        or c in ["amount", "log_amount"]
    )
]

A = feature_frame[anomaly_cols].apply(
    pd.to_numeric, errors="coerce"
)

A = A.replace([np.inf, -np.inf], np.nan)

medians = A.iloc[train_slice].median().fillna(0)

A = A.fillna(medians).astype("float32")

forest = IsolationForest(
    n_estimators=100,
    max_samples=4096,
    contamination="auto",
    random_state=SEED,
    n_jobs=4
)

forest.fit(A.iloc[train_slice])

anomaly_score = -forest.score_samples(A)

anomaly_threshold = float(
    np.quantile(
        anomaly_score[train_slice],
        .99
    )
)

feature_frame["anomaly_score"] = anomaly_score

feature_frame["anomaly_flag"] = (
    anomaly_score >= anomaly_threshold
).astype(int)

joblib.dump({
    "model": forest,
    "features": anomaly_cols,
    "medians": medians,
    "threshold": anomaly_threshold
}, MODELS / "isolation_forest.joblib")

print("Anomaly model trained.")
print(
    "Anomaly threshold:",
    round(anomaly_threshold, 6)
)

del A
gc.collect()

# ==========================================================
# PHASE 23: ENHANCED ML MODEL
# ==========================================================

stage("23 - ENHANCED XGBOOST MODEL")

# Financial and other existing rule features may have
# been fitted using the full training population.
# Exclude these from supervised model training until
# their temporal construction has been independently audited.

excluded = {
    "transaction_id",
    "transaction_time",
    "fraud_label",
    "relative_day",
    "anomaly_score",
    "anomaly_flag"
}

features = [
    c for c in feature_frame.columns
    if c not in excluded
    and not c.startswith((
        "financial_",
        "behavioural_",
        "velocity_"
    ))
    and c not in [
        "identity_I06",
        "identity_I07",
        "identity_I08",
        "identity_I12",
        "identity_I20",
        "network_N01",
        "network_N02",
        "network_N03",
        "network_N04",
        "network_N05",
        "network_N06",
        "network_N07",
        "network_N08",
        "network_N09",
        "network_N10",
        "network_network_categories"
    ]
]

X = feature_frame[features].copy()

category_maps = {}

for col in X.columns:

    if not pd.api.types.is_numeric_dtype(X[col]):

        values = sorted(
            X.iloc[train_slice][col]
            .dropna()
            .astype(str)
            .unique()
        )

        mapping = {
            v: i for i, v in enumerate(values)
        }

        category_maps[col] = mapping

        X[col] = (
            X[col].astype(str)
            .map(mapping)
            .fillna(-1)
        )

X = X.apply(
    pd.to_numeric, errors="coerce"
).replace(
    [np.inf, -np.inf], np.nan
).astype("float32")

positives = y[train_slice].sum()
negatives = train_end - positives

model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=.05,
    subsample=.85,
    colsample_bytree=.85,
    tree_method="hist",
    max_bin=128,
    scale_pos_weight=negatives / positives,
    eval_metric="aucpr",
    early_stopping_rounds=30,
    n_jobs=4,
    random_state=SEED
)

print(f"Training features: {len(features)}")
print(f"Training transactions: {train_end:,}")

model.fit(
    X.iloc[train_slice],
    y[train_slice],
    eval_set=[
        (
            X.iloc[val_slice],
            y[val_slice]
        )
    ],
    verbose=25
)

enhanced_scores = model.predict_proba(X)[:, 1]

joblib.dump({
    "model": model,
    "features": features,
    "category_maps": category_maps
}, MODELS / "enhanced_xgboost.joblib")

print("Enhanced model saved.")

del X
del base
gc.collect()

# ==========================================================
# PHASE 24: DETERMINISTIC DECISION POLICIES
# ==========================================================

stage("24 - FINANCIAL DECISION OPTIMISATION")

def get_feature(name):

    if name not in feature_frame:
        raise KeyError(f"Missing feature: {name}")

    return (
        feature_frame[name]
        .fillna(0)
        .to_numpy()
    )


f16 = get_feature("financial_F16").astype(bool)
f09 = get_feature("financial_F09").astype(bool)
f07 = get_feature("financial_F07").astype(bool)

identity_count = get_feature(
    "identity_identity_categories"
)

network_count = get_feature(
    "network_network_categories"
)

anomaly_flag = get_feature(
    "anomaly_flag"
).astype(bool)

# These weights are experimental policy parameters,
# not calibrated fraud probabilities.

evidence = (
    .30 * f16.astype(float)
    + .15 * f09.astype(float)
    + .10 * f07.astype(float)
    + .15 * np.minimum(identity_count / 4, 1)
    + .15 * np.minimum(network_count / 4, 1)
    + .15 * anomaly_flag.astype(float)
)

def evaluate(mask, labels, values):

    mask = np.asarray(mask, dtype=bool)

    tp = int((mask & (labels == 1)).sum())
    fp = int((mask & (labels == 0)).sum())
    fn = int((~mask & (labels == 1)).sum())

    alerts = tp + fp

    detected_value = float(
        values[mask & (labels == 1)].sum()
    )

    missed_value = float(
        values[~mask & (labels == 1)].sum()
    )

    recovery = detected_value * RECOVERY_RATE

    cost = (
        alerts * REVIEW_COST
        + fp * FALSE_ALERT_COST
    )

    return {
        "transactions": len(labels),
        "alerts": alerts,
        "fraud_detected": tp,
        "false_alerts": fp,
        "fraud_missed": fn,
        "precision": tp / max(alerts, 1),
        "recall": tp / max(tp + fn, 1),
        "alert_rate": alerts / len(labels),
        "fraud_value_detected": detected_value,
        "fraud_value_missed": missed_value,
        "estimated_recovery": recovery,
        "estimated_cost": cost,
        "estimated_net_benefit": recovery - cost
    }


yv = y[val_slice]
av = amounts[val_slice]

baseline = evaluate(
    primary_scores[val_slice] >= .70,
    yv,
    av
)

candidates = []
policies = {}


def register(name, score, threshold, extra=None):

    mask = score[val_slice] >= threshold

    if extra is not None:
        mask = mask | extra[val_slice]

    result = evaluate(mask, yv, av)

    result["architecture"] = name
    result["threshold"] = float(threshold)

    result["incremental_benefit"] = (
        result["estimated_net_benefit"]
        - baseline["estimated_net_benefit"]
    )

    result["within_capacity"] = (
        result["alert_rate"] <= MAX_ALERT_RATE
    )

    candidates.append(result)

    policies[(name, float(threshold))] = (
        score,
        extra
    )


for threshold in np.linspace(.05, .99, 95):

    register(
        "Primary_ML",
        primary_scores,
        threshold
    )

    register(
        "Enhanced_ML",
        enhanced_scores,
        threshold
    )

    register(
        "Primary_ML_F16",
        primary_scores,
        threshold,
        f16
    )

    register(
        "Enhanced_ML_F16",
        enhanced_scores,
        threshold,
        f16
    )

    register(
        "Deterministic_Evidence",
        evidence,
        threshold
    )

# Test multiple deterministic blending policies.

for weight in [.10, .20, .30, .40, .50]:

    combined = (
        (1 - weight) * enhanced_scores
        + weight * evidence
    )

    for threshold in np.linspace(.05, .99, 95):

        register(
            f"Hybrid_Evidence_{weight:.2f}",
            combined,
            threshold
        )

register(
    "Original_Primary_Policy",
    primary_scores,
    .70
)

comparison = pd.DataFrame(candidates)

comparison.to_csv(
    REPORTS / "all_policy_candidates.csv",
    index=False
)

eligible = comparison[
    comparison["within_capacity"]
].copy()

assert len(eligible) > 0

best_per_architecture = (
    eligible
    .sort_values(
        "estimated_net_benefit",
        ascending=False
    )
    .drop_duplicates("architecture")
)

best_per_architecture.to_csv(
    REPORTS / "architecture_comparison.csv",
    index=False
)

print("\nBEST POLICIES BY ARCHITECTURE")

print(
    best_per_architecture[[
        "architecture",
        "threshold",
        "alerts",
        "fraud_detected",
        "false_alerts",
        "recall",
        "estimated_net_benefit"
    ]].to_string(index=False)
)

winner = best_per_architecture.iloc[0].to_dict()

selected_score, selected_extra = policies[(
    winner["architecture"],
    float(winner["threshold"])
)]

save_json("selected_policy.json", {
    "status": "DEVELOPMENT_ONLY",
    "selection_population": "chronological_validation",
    "policy": winner,
    "assumptions": {
        "review_cost": REVIEW_COST,
        "false_alert_cost": FALSE_ALERT_COST,
        "recovery_rate": RECOVERY_RATE,
        "maximum_alert_rate": MAX_ALERT_RATE
    }
})

# ==========================================================
# PHASE 25: CHRONOLOGICAL EVALUATION
# ==========================================================

stage("25 - CHRONOLOGICAL EVALUATION")

# Policy is selected using validation results only.
# Do not adjust it after inspecting these results.
# This historical test partition has been used in
# earlier project experiments and is not independent.

yt = y[test_slice]
at = amounts[test_slice]

primary_test = evaluate(
    primary_scores[test_slice] >= .70,
    yt,
    at
)

selected_mask = (
    selected_score[test_slice]
    >= winner["threshold"]
)

if selected_extra is not None:

    selected_mask = (
        selected_mask
        | selected_extra[test_slice]
    )

selected_test = evaluate(
    selected_mask,
    yt,
    at
)

test_report = {
    "status": "REUSED_HISTORICAL_TEST",
    "selected_architecture": winner["architecture"],
    "selected_threshold": winner["threshold"],
    "primary_model": primary_test,
    "sentinel_v2": selected_test,
    "incremental_net_benefit": (
        selected_test["estimated_net_benefit"]
        - primary_test["estimated_net_benefit"]
    ),
    "primary_roc_auc": float(
        roc_auc_score(
            yt,
            primary_scores[test_slice]
        )
    ),
    "enhanced_roc_auc": float(
        roc_auc_score(
            yt,
            enhanced_scores[test_slice]
        )
    ),
    "primary_average_precision": float(
        average_precision_score(
            yt,
            primary_scores[test_slice]
        )
    ),
    "enhanced_average_precision": float(
        average_precision_score(
            yt,
            enhanced_scores[test_slice]
        )
    ),
    "capacity_breach": (
        selected_test["alert_rate"]
        > MAX_ALERT_RATE
    )
}

save_json(
    "chronological_evaluation.json",
    test_report
)

print(json.dumps(test_report, indent=2))

# ==========================================================
# PHASE 26: DETERMINISTIC TRANSACTION DECISIONS
# ==========================================================

stage("26 - TRANSACTION DECISIONS AND AUDIT RECORDS")

# MONITOR is a simulated prioritisation tier.
# It is not an instruction to approve or decline payment.

monitor_threshold = max(
    0,
    float(winner["threshold"]) - .15
)

decisions = np.where(
    selected_mask,
    "REVIEW",
    np.where(
        selected_score[test_slice]
        >= monitor_threshold,
        "MONITOR",
        "PASS"
    )
)

audit = pd.DataFrame({
    "transaction_id": ids[test_slice],
    "amount": at,
    "primary_score": primary_scores[test_slice],
    "enhanced_score": enhanced_scores[test_slice],
    "anomaly_score": anomaly_score[test_slice],
    "deterministic_evidence": evidence[test_slice],
    "policy_score": selected_score[test_slice],
    "decision": decisions,
    "policy_version": "sentinel_v2_development"
})

# Outcome labels are deliberately excluded from
# operational decision records.

audit.to_csv(
    REPORTS / "transaction_decisions.csv",
    index=False
)

review_queue = audit[
    audit["decision"] == "REVIEW"
].copy()

review_queue = review_queue.sort_values(
    ["policy_score", "amount"],
    ascending=False
)

review_queue.to_csv(
    REPORTS / "human_review_queue.csv",
    index=False
)

print(audit["decision"].value_counts())

# ==========================================================
# PHASE 27: OPERATOR DASHBOARD
# ==========================================================

stage("27 - OPERATOR DASHBOARD")

elapsed = round(
    time.perf_counter() - START, 2
)

summary = {
    "project": "ORES Sentinel V2",
    "status": "DEVELOPMENT_COMPLETE",
    "transactions": n,
    "training_transactions": train_end,
    "validation_transactions": val_end - train_end,
    "historical_test_transactions": n - val_end,
    "deterministic_conditions": 85,
    "identity_conditions": 20,
    "network_conditions": 10,
    "enhanced_model_features": len(features),
    "llm_calls": 0,
    "synthetic_transactions": 0,
    "selected_architecture": winner["architecture"],
    "elapsed_seconds": elapsed
}

save_json("project_summary.json", summary)

table = best_per_architecture[[
    "architecture",
    "threshold",
    "alerts",
    "fraud_detected",
    "false_alerts",
    "estimated_net_benefit"
]].round(3).to_html(
    index=False,
    escape=True
)

test_table = pd.DataFrame({
    "Primary ML": primary_test,
    "Sentinel V2": selected_test
}).round(4).to_html(escape=True)

queue_table = review_queue.head(50).round(
    4
).to_html(
    index=False,
    escape=True
)

page = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
content="width=device-width, initial-scale=1">
<title>ORES Sentinel V2</title>

<style>
body {{
    background: #10151e;
    color: #e5eaf2;
    font-family: -apple-system, Arial, sans-serif;
    margin: 0;
    padding: 35px;
}}
main {{
    max-width: 1400px;
    margin: auto;
}}
h1 {{font-size: 36px;}}
h2 {{margin-top: 40px;}}
small {{color: #9caabd;}}
.grid {{
    display: grid;
    grid-template-columns:
        repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px;
}}
.card {{
    background: #1a2330;
    padding: 22px;
    border: 1px solid #344155;
    border-radius: 10px;
}}
.number {{
    font-size: 30px;
    font-weight: bold;
    margin-top: 12px;
}}
.tablewrap {{
    overflow-x: auto;
}}
table {{
    width: 100%;
    border-collapse: collapse;
    background: #1a2330;
    font-size: 13px;
}}
td, th {{
    padding: 12px;
    border: 1px solid #344155;
    text-align: left;
}}
th {{background: #253247;}}
.notice {{
    background: #29251c;
    padding: 18px;
    border-radius: 8px;
    color: #e7c786;
}}
</style>
</head>

<body>
<main>

<small>ORES TECH / FINANCIAL INTELLIGENCE</small>
<h1>Sentinel V2</h1>

<p>ML-assisted deterministic fraud operations</p>

<div class="notice">
Development simulation only. Financial results
are estimates, not realised savings.
The historical test population is not independent.
</div>

<h2>System overview</h2>

<div class="grid">

<div class="card">
Transactions analysed
<div class="number">{n:,}</div>
</div>

<div class="card">
Detection conditions
<div class="number">85</div>
</div>

<div class="card">
LLM calls
<div class="number">0</div>
</div>

<div class="card">
Historical test fraud recall
<div class="number">
{selected_test['recall']:.2%}
</div>
</div>

<div class="card">
Estimated net benefit
<div class="number">
{selected_test['estimated_net_benefit']:,.2f}
</div>
</div>

<div class="card">
Human review queue
<div class="number">
{len(review_queue):,}
</div>
</div>

</div>

<h2>Selected architecture</h2>

<p>{html.escape(str(winner['architecture']))}</p>

<p>Threshold: {winner['threshold']:.4f}</p>

<h2>Validation architecture comparison</h2>
<div class="tablewrap">{table}</div>

<h2>Historical chronological evaluation</h2>
<div class="tablewrap">{test_table}</div>

<h2>Human review queue</h2>
<p>First 50 prioritised transactions.</p>
<div class="tablewrap">{queue_table}</div>

<h2>System limitations</h2>

<p>
Card attributes are proxy entities, not verified
customer identities. Shared device descriptions
do not identify unique physical devices.
Scores are not calibrated probabilities.
Review capacity can drift over time.
</p>

<p>
Total development pipeline runtime:
{elapsed} seconds.
</p>

</main>
</body>
</html>
"""

(REPORTS / "operator_dashboard.html").write_text(page)

print("\nFINAL PROJECT SUMMARY")
print(json.dumps(summary, indent=2))

print("\nDashboard:")
print(REPORTS / "operator_dashboard.html")

print("\nSENTINEL V2 PIPELINE COMPLETE")

con.close()
