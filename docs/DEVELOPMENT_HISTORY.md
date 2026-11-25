# Development history

ORES Sentinel was developed locally on macOS (VS Code, Python 3.12 virtual
environment). File timestamps place the work on 24–25 November 2026. The
project had no Git history before publication, so the repository's first
commits capture the final state. This document records how that state was
reached.

## Phase 1: Ingestion

The Kaggle CSVs were loaded into DuckDB with `read_csv_auto(sample_size=-1)`,
giving 1,383,371 records across four tables in about 40 s. DuckDB was chosen
for its fast local SQL, window functions and native Parquet I/O.

## Phase 2: Exploratory analysis

Key outputs (`reports/data_profile.txt`): 590,540 labelled transactions,
20,663 fraud (3.50%), total value 79.74 M, fraud value 3.08 M, identity
coverage 24.42%. Product C had the highest fraud **rate** (11.69%), while
product W had the largest fraud **value** (2.05 M). *Lesson:* frequency and
financial exposure are different problems.

## Phase 3–4: Baseline features and models

A small engineered feature set (amount transforms, relative time, product, card network and type, missing-data indicators), split chronologically 70/15/15. Logistic
regression (ROC-AUC 0.771) beat XGBoost (0.731). *Lesson:* algorithm
sophistication cannot compensate for weak features.

## Phase 5: Advanced features

386 features, including the anonymised C, D and V families. XGBoost reached
ROC-AUC 0.889, average precision 0.502 and precision 55% at the F1 threshold
(0.8028). Training took 159 s; the best iteration was 434.

**Pitfall: XGBoost on macOS** failed with an OpenMP runtime dependency error until OpenMP
was installed (`brew install libomp`).

## Phase 6: Explainability

SHAP TreeExplainer was added for global importance
(`reports/shap_feature_importance.csv`) and per-transaction contributions.
Most top features are anonymised, so a decision was made not to invent
meanings for them.

## Phase 7: Batch scoring

10,000 transactions were scored in 0.034 s of model inference, with 316 flagged
at the F1 threshold. This is inference time only, not end-to-end latency.

## Phase 8: Financial decision optimisation

This was the pivot from ML metrics to economics. With review cost 10, false-alert
cost 10, 70% recovery and a 5% capacity cap, the best threshold on
validation moved from 0.8028 to 0.70. That gave 266 more fraud cases caught and
an estimated net benefit 12,543 higher. *Lesson:* the statistically optimal
threshold is not the financially optimal one.

## Phase 9–10: Investigation evidence and LLM reports

A per-transaction evidence pack was built: score, SHAP, and proxy-entity history
(count, mean, median, maximum, recent velocity). Qwen3.5:4b on Ollama then
turned this into a narrative report. Prompts forbid inventing facts,
interpreting anonymised variables or declaring fraud confirmed.

## Phase 11–12: Autonomous agent

A LangGraph agent chose among three tools, produced a structured
ESCALATE/MONITOR assessment and passed structural verification. On 30
validation alerts, it removed 5 of 19 false alerts with no fraud lost,
averaging 17 s per case. One verification failure occurred.

## Phase 13: Dual-model and hybrid architectures

A CatBoost "specialist" was trained on out-of-fold primary alerts (10,990
records, 4 expanding windows) to triage alerts. On validation it cut 30% of
false alerts but lost 81 frauds. Its financially tuned version kept almost
everything and added only 917 net benefit. In the 30-case pilot, no
dual-model or hybrid variant beat the agent. *Lesson:* extra models do not
automatically add value.

## Phase 14: Autonomous vs fixed workflow

A fixed tool order gave identical aggregate results, 1.39x faster, with 93.3%
case-level agreement. A later audit showed the autonomous agent had used the
same tool sequence in every case.

## Phase 15: Pure deterministic engine

The LLM was replaced by six explicit rules over SQL evidence. The engine was
about 250x faster, but it removed 16 false alerts while losing 4 frauds, giving
negative incremental benefit.

**Pitfall: DuckDB parameter types.**
`Unable to transform python value of type numpy.float32 to DuckDB LogicalType`
was fixed by casting NumPy scalars to native Python `float` or `int` before
binding them as query parameters (see `float(row["card1"])` in `engine.py`).

*Decision:* the rules were not wrong in principle; the evidence was too thin.
The next phases therefore broadened the evidence base rather than returning to LLMs.

## Phase 16: Behavioural intelligence

Proxy-entity profiles were built: 13,490 entities, with prior count, mean,
standard deviation, gap since last transaction, and product and hour familiarity.
Fifteen conditions (B01–B15) were defined. Combinations raised observed fraud
rates, but the high-risk combinations were rare.

## Phase 17: Velocity intelligence

Six windows (1 min to 30 days) × six statistics produced 36 features in 1.85 s.
Twenty conditions (V01–V20) use training-percentile thresholds.

## Phase 18: Incremental rule evaluation

Each rule was measured only on fraud the primary model **missed**. V09
(10-minute spend) added 4 frauds and 1,886 benefit. B08 added 171 frauds but
9,030 false alerts (−168,938). *Lesson:* evaluate the incremental
contribution of each rule, not its standalone coverage.

## Phase 19–20: Financial intelligence

Financial features covered expanding historical percentiles per entity, robust
deviation and product peer medians from training. Twenty conditions (F01–F20)
were defined. F16 (high value + historical + peer deviation) added 15 frauds
worth 31,390 for an estimated 9,403 benefit, within the 5% cap.

## Phase 21: Identity profiling

On training, identity-present transactions were fraud 7.31% of the time
against 2.14% when identity was absent. This was recorded as an association,
not a cause.

## Sentinel V2: Consolidated build (`src/v2/build.py`)

One script added the following and ran end to end in 106 s:

- 20 identity conditions and 10 network conditions (total conditions: **85**)
- an Isolation Forest fitted on training only
- an enhanced XGBoost with 406 features; behavioural, velocity and financial
  features were conservatively excluded pending a leakage audit
- a 951-candidate policy search, chronological test evaluation, decision tiers,
  a review queue and an HTML dashboard

**Outcome:** the simplest extension won, primary ML plus F16. The enhanced
model, the anomaly model and all evidence-blend policies scored lower on
validation. On the reused test partition, V2 improved estimated benefit but
breached the 5% cap.

## Publication review (this release)

The publication review covered several areas:

- It reconciled every handover metric with the saved reports and found all of
  them consistent.
- It confirmed the condition count (85) from the parquet schemas.
- It added report-consistency, smoke and leakage tests.
- It identified open issues, listed in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).
- It made no changes to historical code or results.
