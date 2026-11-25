# Benchmarks

Every figure in this document was reconciled against the saved report named
beside it. Items marked † were reported during development but **are not
present in any saved report**; they are recorded as development observations
only.

Populations:

- **VAL**: chronological validation, 88,581 transactions, 3,042 fraud.
- **TEST**: chronological historical test, 88,581 transactions, 3,083 fraud. Reused during development.
- **PILOT**: 30 primary alerts sampled from VAL (11 fraud, 19 false).

## 1. Dataset profile (all 590,540 labelled): `reports/data_profile.txt`

| Metric | Value |
|---|---:|
| Fraud / legitimate | 20,663 / 569,877 (3.50%) |
| Total value / fraud value | 79,738,948.74 / 3,083,844.86 |
| Identity coverage | 24.42% |
| Product C fraud rate | 11.69% |
| Product W fraud value | 2,054,325.46 |
| Credit / debit fraud rate | 6.68% / 2.43% |
| Ingestion time † | about 39.8 s |

## 2. Baseline models (TEST): `reports/model_evaluation.json`

| Metric | Logistic regression | XGBoost |
|---|---:|---:|
| ROC-AUC | 0.7706 | 0.7312 |
| Average precision | 0.1148 | 0.1124 |
| Precision | 11.83% | 14.29% |
| Recall | 48.13% | 27.67% |
| F1 | 0.1899 | 0.1884 |
| Fraud detected / missed | 1,484 / 1,599 | 853 / 2,230 |
| False positives | 11,063 | 5,117 |
| Threshold | 0.7719 | 0.7269 |

## 3. Advanced model (TEST): `reports/advanced_evaluation.json`

| Metric | Value |
|---|---:|
| Features | 386 |
| ROC-AUC / Average precision | 0.8891 / 0.5020 |
| Precision / Recall / F1 | 55.21% / 43.82% / 0.4886 |
| Fraud detected / missed | 1,351 / 1,732 |
| False positives (FPR) | 1,096 (1.28%) |
| Fraud value detected / missed | 167,070.28 / 302,538.24 |
| Threshold (F1, VAL) | 0.8028 |
| Best iteration / training time | 434 / 158.6 s |

## 4. Scoring throughput: `reports/examples/scoring_summary_10000.json`

| Batch | Inference time | Flagged | Flagged value |
|---|---:|---:|---:|
| 10,000 | 0.0342 s | 316 | 53,457.72 |
| 1,000 † | 0.0092 s | 40 | n/a |

Model inference only, at the original 0.8028 threshold. This is not end-to-end latency.

## 5. Financial policy (VAL): `reports/recommended_policy.json`, `reports/policy_comparison.csv`

| Metric | F1 policy | Optimised |
|---|---:|---:|
| Threshold | 0.8028 | 0.70 |
| Alerts (rate) | 2,298 (2.59%) | 3,636 (4.10%) |
| Fraud detected | 1,387 | 1,653 |
| False alerts | 911 | 1,983 |
| Precision / Recall | 60.36% / 45.60% | 45.46% / 54.34% |
| Fraud value detected | 221,570.45 | 273,917.53 |
| Estimated net benefit | 123,009.31 | 135,552.27 |

## 6. Secondary specialist (VAL alerts): `reports/secondary_evaluation.json`, `reports/secondary_financial_policy.json`

| Metric | Statistical (0.131) | Financial (0.061) |
|---|---:|---:|
| Retained alerts | 2,959 | 3,558 |
| Fraud lost | 81 | 4 |
| False-alert reduction | 30.06% | 3.73% |
| Incremental net benefit | n/a | +917.00 |

Specialist ROC-AUC on alerts: 0.849. Training records: 10,990.

## 7. Investigation pilot (PILOT): `reports/*_batch_summary.json`, `reports/intelligence_comparison.csv`

| Metric | Autonomous | Fixed AI | Deterministic v1 |
|---|---:|---:|---:|
| Human reviews | 25 | 25 | 10 |
| Fraud retained | 11 | 11 | 7 |
| Additional fraud missed | 0 | 0 | 4 |
| False alerts eliminated | 5 | 5 | 16 |
| Fraud retention | 100% | 100% | 63.64% |
| False-alert reduction | 26.32% | 26.32% | 84.21% |
| Workload reduction | 16.67% | 16.67% | 66.67% |
| Missed fraud value | 0 | 0 | 583.63 |
| Incremental benefit (pre-compute) | +100 | +100 | −48.54 |
| Avg seconds per case | 16.958 | 12.177 | 0.0672 |
| Total elapsed | 511.07 s | 367.16 s | 2.02 s |
| Verification failures | 1 | 2 | n/a |
| Execution errors | 0 | 0 | 0 |

Autonomous–fixed decision agreement: 28 / 30 (93.33%). Speedup 1.39x.
Deterministic vs autonomous: about 252x faster.

## 8. Architecture comparison (PILOT): `reports/architecture_comparison.json`

| Architecture | Reviews | Fraud missed | FP removed | Agent calls | Incremental |
|---|---:|---:|---:|---:|---:|
| A Primary ML | 30 | 0 | 0 | 0 | 0 |
| B1 Statistical dual ML | 25 | 1 | 4 | 0 | −13.29 |
| B2 Financial dual ML | 30 | 0 | 0 | 0 | 0 |
| C Agentic | 25 | 0 | 5 | 30 | +100 |
| D1 Statistical hybrid | 28 | 0 | 2 | 5 | +40 |
| D2 Financial hybrid | 30 | 0 | 0 | 0 | 0 |

## 9. Feature engineering runs: `reports/{behavioural,velocity,financial}/*summary.json`

| Module | Rows | Output | Time | Invalid |
|---|---:|---|---:|---:|
| Behavioural profiles | 590,540 | 13,490 proxy entities | 1.13 s | 0 |
| Velocity | 590,540 | 36 features, 6 windows | 1.85 s | 0 |
| Financial | 590,540 | 81.11% with ≥ 20 prior transactions | 1.27 s | 0 |

The behavioural category distributions, velocity percentile tables and peer
median amounts quoted in the project handover † were console output and are
not in saved reports.

## 10. Incremental rule evaluation (VAL, against the 0.70 policy)

`reports/velocity/incremental_evaluation.csv`, `reports/financial/incremental_evaluation.csv`

| Rule | New fraud | New false alerts | New fraud value | Incremental benefit | Combined recall | Combined alert rate |
|---|---:|---:|---:|---:|---:|---:|
| F16 | 15 | 621 | 31,390.16 | +9,403.11 | 54.83% | 4.82% |
| F09 | 15 | 639 | 31,390.16 | +9,043.11 | 54.83% | 4.84% |
| F07 | 17 | 732 | 31,388.42 | +7,161.89 | 54.90% | 4.95% |
| F20 | 17 | 839 | 33,825.16 | +6,727.61 | 54.90% | 5.07% |
| F04 | 15 | 701 | 29,183.16 | +6,258.21 | 54.83% | 4.91% |
| F11 | 4 | 103 | 6,733.90 | +2,613.73 | 54.47% | 4.23% |
| V09 | 4 | 131 | 6,494.90 | +1,886.43 | 54.47% | 4.26% |
| B13 | 1 | 11 | 500.00 | +120.00 | 54.37% | 4.12% |
| B08 | 171 | 9,030 | 19,103.03 | −168,937.88 | 59.96% | 14.49% |

Rule benefits overlap. Do not add them together.

## 11. Identity profile (training): `reports/identity/full_profile.txt`

| Identity | Transactions | Fraud | Rate |
|---|---:|---:|---:|
| Unavailable | 303,467 | 6,501 | 2.14% |
| Available | 109,911 | 8,037 | 7.31% |

This is an association only. It may reflect product mix or collection processes.

## 12. Sentinel V2: `reports/v2/`

**Build:** 85 conditions (B15 + V20 + F20 + I20 + N10), enhanced model with
406 features, Isolation Forest with 75 inputs, 951 policy candidates, 0 LLM
calls, 105.8 s total.

**Best policy per family (VAL, within capacity):** `architecture_comparison.csv`

| Architecture | Threshold | Alerts | Fraud | Recall | Est. net benefit |
|---|---:|---:|---:|---:|---:|
| **Primary_ML_F16** | 0.70 | 4,272 | 1,668 | 54.83% | **144,955.38** |
| Enhanced_ML_F16 | 0.70 | 4,173 | 1,640 | 53.91% | 141,575.70 |
| Primary_ML | 0.70 | 3,636 | 1,653 | 54.34% | 135,552.27 |
| Hybrid_Evidence_0.40 | 0.42 | 4,267 | 1,700 | 55.88% | 135,123.24 |
| Hybrid_Evidence_0.30 | 0.49 | 3,964 | 1,671 | 54.93% | 133,137.21 |
| Enhanced_ML | 0.69 | 3,675 | 1,651 | 54.27% | 132,947.82 |
| Hybrid_Evidence_0.10 | 0.64 | 3,478 | 1,613 | 53.02% | 132,538.70 |
| Hybrid_Evidence_0.20 | 0.56 | 3,783 | 1,656 | 54.44% | 130,962.76 |
| Hybrid_Evidence_0.50 | 0.37 | 4,158 | 1,642 | 53.98% | 130,955.86 |
| Deterministic_Evidence | 0.32 | 747 | 41 | 1.35% | 26,813.80 |

**Chronological evaluation (TEST, reused):** `chronological_evaluation.json`

| Metric | Primary ML @ 0.70 | Sentinel V2 |
|---|---:|---:|
| Alerts | 4,094 | 4,817 |
| Alert rate | 4.62% | **5.44% (cap breached)** |
| Fraud detected / missed | 1,604 / 1,479 | 1,624 / 1,459 |
| Precision / Recall | 39.18% / 52.03% | 33.71% / 52.68% |
| Fraud value detected | 235,137.63 | 269,512.82 |
| Estimated cost | 65,840 | 80,100 |
| Estimated net benefit | 98,756.34 | 108,558.98 |
| ROC-AUC (primary / enhanced) | 0.8891 / 0.8894 | |
| Average precision (primary / enhanced) | 0.5020 / 0.4988 | |

Simulated decision tiers on TEST (from the local `transaction_decisions.csv`):
4,817 REVIEW (5.44%), 3,566 MONITOR (4.03%), 80,198 PASS (90.53%).
