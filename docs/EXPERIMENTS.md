# Experiments

Common conditions for all experiments:

- Data: IEEE-CIS labelled transactions (590,540), sorted by `(transaction_time, transaction_id)`.
- Split: 70% training (413,378), 15% validation (88,581), 15% historical test (88,581).
- Financial model: `net = 0.70 × detected fraud value − 10 × alerts − 10 × false alerts`.
- Capacity: alert rate ≤ 5% of transactions, checked on the selection population.
- Hardware: a single macOS laptop, with DuckDB limited to 2–4 threads and 2–4 GB.

---

## E1: Baseline vs advanced models

| | |
|---|---|
| **Hypothesis** | Gradient boosting outperforms logistic regression on fraud detection. |
| **Method** | Both models were trained on a small baseline feature set, then XGBoost was retrained on 386 features. Thresholds were F1-selected on validation and reported on historical test. |
| **Result** | Baseline: LR ROC-AUC 0.771 > XGB 0.731. Advanced XGB: 0.889, with average precision rising from 0.11 to 0.50. |
| **Finding** | The hypothesis held only after feature enrichment. Features mattered more than the algorithm. |
| **Limits** | F1 threshold choice; single split; test partition reused later. |

## E2: Financial threshold optimisation

| | |
|---|---|
| **Hypothesis** | The F1 threshold is not the financially optimal threshold. |
| **Method** | 21 thresholds were swept on validation, scored on net benefit with a 5% capacity cap. |
| **Result** | Best: 0.70 (3,636 alerts, 4.10% rate, recall 54.3%, net 135,552), against 0.8028 (net 123,009). |
| **Finding** | Confirmed. Lowering the threshold to the capacity limit captured more fraud value than the extra review cost. |
| **Limits** | Assumed costs and recovery rate; selection and reporting on the same validation set. |

## E3: Autonomous agent pilot

| | |
|---|---|
| **Hypothesis** | An LLM agent can remove false alerts from the primary queue without losing fraud. |
| **Method** | 30 primary alerts were sampled from 3,636 validation alerts (11 fraud, 19 false). Labels were withheld. The agent chose among three evidence tools and returned ESCALATE or MONITOR. |
| **Result** | 25 escalated, 5 monitored; all 11 frauds kept and 5 false alerts removed; 17 s per case; 1 verification failure. |
| **Finding** | Some triage value appeared (an estimated +100 before compute cost), at high latency. |
| **Limits** | n = 30; structural verification only; the agent used the same tool sequence in all cases. |

## E4: Dual-model and hybrid architectures

| | |
|---|---|
| **Hypothesis** | A secondary specialist model can triage alerts as well as the agent, more cheaply. |
| **Method** | A CatBoost specialist was trained on 10,990 out-of-fold primary alerts. Thresholds were chosen statistically (0.131, at least 95% fraud retention) and financially (0.061). The six architectures A–D2 were applied to the same 30 cases. |
| **Result** | B1 (statistical dual) lost 1 fraud (−13.29). B2 and D2 (financial) changed nothing. D1 (statistical hybrid: agent only on the 5 cases the specialist would drop) gave +40 with 5 agent calls instead of 30. |
| **Finding** | More models did not add value. Selective agent invocation cut compute by 83% for 40% of the agent's benefit. |
| **Limits** | n = 30. Full-validation specialist results: 30% false-alert reduction, but 81 frauds (19,269 value) lost. |

## E5: Autonomous vs fixed AI workflow

| | |
|---|---|
| **Hypothesis** | Autonomous tool selection is necessary for the agent's results. |
| **Method** | The same 30 cases were run through a fixed LangGraph workflow with the same tools, model and prompt constraints. |
| **Result** | Identical aggregates; 93.3% case agreement (2 of 30 differ); 1.39x faster; 2 verification failures against 1. |
| **Finding** | Rejected for this pilot. Autonomy was not needed, and the tool trace shows it was never exercised. |
| **Limits** | n = 30; LLM output is non-deterministic. |

## E6: Pure deterministic investigation

| | |
|---|---|
| **Hypothesis** | Explicit rules over SQL evidence can replace the LLM. |
| **Method** | Six rules (`config/deterministic_policy.json`) were applied to the same 30 cases, escalating if any rule fired. |
| **Result** | 0.067 s per case (about 250x faster); 16 of 19 false alerts removed, but 4 of 11 frauds lost (−48.54). |
| **Finding** | Not yet equivalent. The speed advantage justified investing in richer deterministic evidence. |
| **Limits** | n = 30; rules hand-set, not tuned. |

## E7: Behavioural and velocity condition evaluation

| | |
|---|---|
| **Hypothesis** | Behavioural and velocity rules recover fraud missed by the primary model. |
| **Method** | 15 B-rules and 20 V-rules (plus combinations) were each OR-ed with the primary policy on validation, measuring only new alerts. |
| **Result** | V09 +4 fraud / +131 FP (+1,886); B13 +1 / +11 (+120); B08 +171 / +9,030 (−168,938). |
| **Finding** | Most rules are net-negative. Value is incremental and capacity-bound. |
| **Limits** | Benefits overlap and must not be summed across rules. |

## E8: Financial condition evaluation

| | |
|---|---|
| **Hypothesis** | Amount deviation relative to own history and peers finds high-value missed fraud. |
| **Method** | As in E7, for 20 F-rules and cross-module combinations. |
| **Result** | F16 +15 fraud / +621 FP, +31,390 value, +9,403 net; combined recall 54.83% at a 4.82% alert rate. |
| **Finding** | Confirmed. Low-precision rules can still be valuable when they target high-value fraud. |
| **Limits** | F16 equals "Financial_3plus" in the combination table. Overlapping definitions. |

## E9: Sentinel V2 policy search

| | |
|---|---|
| **Hypothesis** | Combining all intelligence modules, anomaly detection and an enhanced model beats primary ML + best rule. |
| **Method** | 951 candidates across 11 families were evaluated on validation, and the best within capacity was selected. That policy was then applied once to the historical test partition. |
| **Result** | Winner: Primary_ML_F16 @ 0.70 (validation net 144,955). Enhanced_ML_F16 141,576; best hybrid 135,123; Deterministic_Evidence alone 26,814. Test: +9,803 against primary, but a 5.44% alert rate. |
| **Finding** | Rejected. The richer models did not add value over one well-chosen rule, and capacity did not generalise. |
| **Limits** | Reused test partition; evidence weights double-count overlapping rules (F16 ⊂ F09); enhanced test ROC-AUC 0.8894 against primary 0.8891, which is effectively equal. |
