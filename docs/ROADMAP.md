# Roadmap: from research prototype to enterprise deployment

ORES Sentinel today is an offline, batch, single-machine research prototype.
This document outlines what would be needed to operate a system like it in a
regulated payments environment. None of it is implemented.

## Near term: research quality

1. **Untouched temporal hold-out.** Reserve a later period, or the Kaggle test
   period with labels obtained under appropriate terms, and evaluate exactly once.
2. **Rolling-origin validation** with confidence intervals on recall, alert
   rate and net benefit.
3. **Enforced capacity.** Rank alerts and cap the queue at capacity at run time
   (top-k per period) rather than relying on a fixed threshold.
4. **Probability calibration** (isotonic or Platt) on a held-out slice, so that
   scores can feed expected-loss calculations.
5. **Sensitivity analysis** of cost, recovery and capacity assumptions.
6. **De-duplicated evidence scoring** that accounts for rule overlap.
7. **Claim-level verification** of any LLM output against its evidence pack.

## Platform

| Capability | Requirement |
|---|---|
| Real-time ingestion | Event intake from the authorisation or switch layer, with idempotency and ordering guarantees |
| Streaming infrastructure | Kafka/Kinesis-class bus; a stream processor (Flink or similar) for windowed aggregates |
| Online feature store | Low-latency point-in-time features (velocity, history, peer) consistent with offline training values |
| Scoring service | Containerised, horizontally scaled model serving with latency SLOs (p99 in milliseconds) and a fallback policy |
| Model registry | Versioned models, features, thresholds and policies, with lineage to training data |
| Controlled retraining | Scheduled and triggered retraining, champion/challenger comparison, approval gates |
| Drift monitoring | Feature and score distribution drift, alert-rate and precision tracking, label-delay-aware performance monitoring |
| Case management | Analyst queue, evidence view, disposition capture and feedback of outcomes into labels |
| Audit logging | Immutable decision records: inputs, model and policy versions, explanations, reviewer actions |
| Access controls | RBAC/ABAC, least privilege, segregation of duties between model developers and approvers |
| Data retention | Retention schedules, deletion workflows, data minimisation |
| Disaster recovery | Multi-zone deployment, RPO/RTO targets, tested failover, degraded-mode rules |
| Security testing | Threat modelling, SAST/DAST, dependency scanning, penetration testing, secrets management |
| Containerised deployment | Docker images, IaC (Terraform), CI/CD with automated tests and signed artefacts |
| Integration | Interfaces to authorisation, core banking, chargeback, CRM and customer-notification systems |

## Governance and compliance

- Independent model-risk validation (for example in line with SR 11-7 or PRA SS1/23 expectations).
- PCI DSS scoping for any cardholder data environment.
- Data-protection impact assessment and handling of automated decision-making (for example GDPR Art. 22).
- Fairness and customer-impact review, including adverse-action explanations.
- Documented human-in-the-loop policy and escalation authority.
- Regulatory engagement appropriate to each jurisdiction.

## Optional AI capabilities

LLM investigation summaries could be reintroduced as an analyst aid **outside
the decision path**, under the following conditions:

- they use claim-level verification against structured evidence
- they are invoked selectively, only on cases where the deterministic
  evidence is ambiguous (as in the D1 hybrid experiment)
- latency, cost and accuracy are measured against the deterministic baseline
  before each expansion
