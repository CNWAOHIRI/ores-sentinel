# Example: deterministic investigation output (abridged)

Published as an illustration of the output format of
`src/deterministic/engine.py`. Values are derived from one transaction in the
IEEE-CIS dataset's chronological historical-test partition. Raw anonymised
feature values have been omitted. Full per-transaction reports are generated
locally under `reports/deterministic/` and are excluded from the repository.

```text
ORES SENTINEL - Investigation
Transaction:   3577004
Decision:      ESCALATE
Policy:        deterministic_policy.json v1.0.0
Status:        SIMULATION ONLY

Evidence
  Primary risk score             99.9455 / 100   (model score, not a probability)
  Transaction amount             300.00
  Prior matching transactions    7               (same card1+card2 proxy entity)
  Historical average             76.54
  Historical median              82.95
  Historical maximum             107.95
  Amount / average               3.92
  Amount / maximum               2.78
  Prior-hour transactions        0

Rules triggered
  HIGH_PRIMARY_RISK      score >= 95
  UNUSUAL_SPENDING       amount >= 3.0 x historical average
  HISTORICAL_DEVIATION   amount >= 2.0 x historical maximum

Rules not triggered
  HIGH_VELOCITY, INSUFFICIENT_HISTORY, MISSING_EVIDENCE

Limitations
  - Matching card attributes do not establish identity.
  - Primary score is not a calibrated probability.
  - Rules are experimental, not validated banking policy.
  - Monitoring does not establish legitimacy.

Processing time: 0.073 s    LLM calls: 0
```

An escalation is a recommendation for human review, not a fraud determination.
