# Architecture

## 1. Design principles

1. **Local-first.** DuckDB, Parquet and local models. No external APIs.
2. **Structured evidence over retrieval-augmented generation.** Transaction
   history is numerical and relational, so SQL window functions retrieve it.
   Vector databases and LLM retrieval were deliberately not used.
3. **Point-in-time correctness.** Every historical feature only uses
   transactions strictly earlier than the one being evaluated.
4. **Economics decide.** Thresholds and policies are chosen on estimated net
   benefit under a review-capacity constraint.
5. **AI must earn its place.** Each ML or LLM component is kept only if it
   measurably improves on a cheaper deterministic alternative.

## 2. Component map

| Layer | Module(s) | Output |
|---|---|---|
| Ingestion | `src/ingestion/ingest.py` | `data/processed/sentinel.duckdb` (4 tables) |
| Profiling | `src/analysis/profile.py`, `src/identity/profile.py` | `reports/data_profile.txt`, `reports/identity/` |
| Model features | `src/features/build_features.py`, `build_advanced.py` | `baseline_features.parquet`, `advanced_features.parquet` |
| Supervised models | `src/training/train_models.py`, `train_advanced.py` | `models/trained/*.joblib` |
| Batch scoring | `src/scoring/score_transactions.py` | Inference benchmark |
| Financial policy | `src/decision/optimise_policy.py` | `reports/recommended_policy.json` |
| Investigation evidence | `src/investigation/investigate.py` | Per-transaction evidence JSON (local) |
| LLM reporting | `src/investigation/generate_report.py` | LLM narrative report (local) |
| Agentic harness | `src/agent/investigate.py`, `investigate_fixed.py`, `evaluate*.py` | 30-case pilot results |
| Workflow audit | `src/verification/audit_workflows.py` | Disagreement and verification-failure audit |
| Secondary specialist | `src/secondary/*` | CatBoost alert-triage model (experimental) |
| Architecture benchmark | `src/benchmark/compare_architectures.py` | A/B1/B2/C/D1/D2 comparison |
| Deterministic engine | `src/deterministic/engine.py`, `evaluate.py` | Rule-based investigation, no LLM |
| Behavioural intelligence | `src/behavioural/*` | Proxy-entity profiles + 15 conditions |
| Velocity intelligence | `src/velocity/*` | 36 rolling features + 20 conditions |
| Financial intelligence | `src/financial/*` | Historical and peer deviation features + 20 conditions |
| Sentinel V2 | `src/v2/build.py` | Identity (20) and network (10) conditions, Isolation Forest, enhanced XGBoost, 951-policy search, decisions, dashboard |

## 3. Data flow

```mermaid
flowchart TD
    raw[data/raw/*.csv] --> ingest[ingest.py] --> db[(sentinel.duckdb)]
    db --> base[baseline_features] --> m0[Baseline LR / XGB]
    db --> adv[advanced_features<br/>390 cols] --> m1[Primary XGBoost<br/>386 features]
    m1 --> pol[optimise_policy.py<br/>threshold 0.70]
    adv --> bp[behavioural_profiles] --> bs[behavioural_signals B01-B15]
    bp --> vf[velocity_features] --> vs[velocity_signals V01-V20]
    bp --> ff[financial_features] --> fs[financial_signals F01-F20]
    bs --> fs
    vs --> fs
    db --> v2[v2/build.py]
    adv --> v2
    bs & vs & fs --> v2
    v2 --> is[identity_signals I01-I20]
    v2 --> nf[network_features N01-N10]
    v2 --> iforest[Isolation Forest]
    v2 --> enh[Enhanced XGBoost]
    v2 --> search[951-policy search<br/>validation]
    search --> sel[Selected: Primary ML ≥ 0.70 OR F16]
    sel --> dec[REVIEW / MONITOR / PASS<br/>historical test]
    dec --> dash[operator_dashboard.html]
```

## 4. Storage

- **DuckDB** (`sentinel.duckdb`, about 320 MB) holds the four raw tables with their
  original Kaggle column names (for example `TransactionID`, `TransactionDT`,
  `card1`, `id_30`, `DeviceInfo`). Identity columns use the `id_NN` underscore
  form in the training identity table.
- **Parquet** feature stores (ZSTD) hold one row per labelled transaction,
  keyed by `transaction_id`, with `transaction_time` (seconds offset). They
  are always sorted by `(transaction_time, transaction_id)` before
  chronological slicing.
- **Joblib** model bundles store the model, its feature list, category maps
  and the selected threshold.

## 5. Chronological partitioning

All modules use the same boundaries: the first 70% of rows sorted by time
(413,378) for training, the next 15% (88,581) for validation, and the final
15% (88,581) for historical test. Thresholds for every deterministic
condition (99th percentiles and so on) and the product peer profiles are
fitted on the training slice only.

## 6. Historical evidence and the proxy entity

The dataset has no customer identifier. History is grouped by
`entity_key = card1 || '|' || card2`, which gives 13,490 proxy entities
covering 581,607 transactions. This is a **proxy**. Many real cardholders may
share a key, and one cardholder may have several keys.

Window frames:

```sql
PARTITION BY entity_key ORDER BY transaction_time
RANGE BETWEEN <window_seconds> PRECEDING AND 1 PRECEDING
```

`1 PRECEDING` on an integer-second timestamp excludes the current row and any
same-second transactions, which might not be available at decision time.

## 7. Decision layer

**Primary policy (Phase 8).** Alert if the primary XGBoost score is at least
0.70. This was chosen from 21 thresholds on validation net benefit, subject
to an alert rate of at most 5%.

**Sentinel V2 policy search.** There are 11 families × 95 thresholds (plus one
reference row), giving 951 candidates on validation:

| Family | Rule |
|---|---|
| `Primary_ML`, `Enhanced_ML` | score ≥ t |
| `Primary_ML_F16`, `Enhanced_ML_F16` | score ≥ t **OR** F16 |
| `Deterministic_Evidence` | weighted evidence ≥ t |
| `Hybrid_Evidence_w` (w = 0.1–0.5) | (1−w)·enhanced + w·evidence ≥ t |
| `Original_Primary_Policy` | primary ≥ 0.70 (reference row; see KNOWN_ISSUES) |

Evidence weights: 0.30·F16 + 0.15·F09 + 0.10·F07 + 0.15·min(identity/4, 1)
+ 0.15·min(network/4, 1) + 0.15·anomaly flag.

**Winner: `Primary_ML_F16` at t = 0.70.** F16 flags transactions at or above
the training 99th-percentile amount (1,104) that are also unusual against
both the proxy entity's own history and its product peer group.

**Decision tiers** (historical test, simulated): `REVIEW` if the policy fires,
`MONITOR` if the score is at least t − 0.15, and `PASS` otherwise. These are
prioritisation recommendations, not payment authorisation decisions.
Outcome labels are excluded from the decision records.

## 8. Investigation architecture

Three interchangeable investigators run on a primary alert:

| | Autonomous agent | Fixed workflow | Deterministic engine |
|---|---|---|---|
| Orchestration | LangGraph; LLM chooses tools | LangGraph; fixed tool order | Plain Python |
| Evidence | `get_model_evidence`, `get_card_history`, `get_amount_context` | Same | SQL history query + SHAP-free rules |
| Decision | LLM: ESCALATE / MONITOR | LLM: ESCALATE / MONITOR | ESCALATE if any of 6 rules fire |
| Verification | Structural only | Structural only | n/a (rule trace) |
| LLM | qwen3.5:4b via Ollama `localhost:11434` | Same | None |

The LLM receives structured evidence only, never labels. It is instructed not
to invent facts, interpret anonymised variables, call fraud confirmed or
override policy.

## 9. Human review workflow (simulated)

1. Scoring and policy produce a REVIEW queue, sorted by policy score and then amount.
2. An analyst opens a case. A deterministic or LLM investigation report gives
   evidence, triggered rules and limitations.
3. The analyst decides. The system never auto-declines.
4. Decisions and policy version are written to audit records.

## 10. Why autonomous AI was evaluated, and why deterministic won

The agentic harness tested a common assumption: that letting an LLM gather
evidence and judge alerts reduces analyst workload. The pilot showed:

- a fixed workflow produced the same aggregate outcome 1.39x faster
- the autonomous agent used the same tool sequence in all 30 cases, so its
  autonomy added no observable value
- the LLM workflows took 12–17 s per case, against about 0.07 s for deterministic rules
- verification failures occurred in both LLM workflows, and claim-level
  verification was never built

The deterministic engine was about 250x faster, but its first rule set was too
aggressive and dropped 4 of 11 frauds. That motivated the expanded behavioural,
velocity, financial, identity and network intelligence. In V2, the
best-performing policy is entirely deterministic at decision time: one ML
score plus one financial rule, with no LLM. LLM investigation therefore
remains an optional analyst aid, outside the scoring path.
