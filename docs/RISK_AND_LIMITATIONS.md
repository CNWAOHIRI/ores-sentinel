# Risks and limitations

## 1. Temporal leakage

| Area | Status |
|---|---|
| Chronological split | Rows sorted by `(transaction_time, transaction_id)` and split 70/15/15 consistently across modules. |
| Rolling windows (behavioural, velocity, financial, identity) | `RANGE ... AND 1 PRECEDING` excludes the current and same-second transactions. Velocity counts were verified by brute-force recomputation (`tests/test_pipeline_smoke.py`). |
| Rule thresholds and peer profiles | Fitted on training rows only. |
| Network features | Count distinct proxy entities first seen **strictly before** the transaction (`ASOF ... transaction_time > first_time`). |
| `rare()` identity conditions (I06–I08, I12) | Frequencies are counted on the whole training slice, so training rows see their own and later training rows. This is in-sample for training rows and safe for validation and test. These conditions are excluded from the enhanced model. |
| Category maps | Training-only. |
| Enhanced model | Behavioural, velocity, financial, rare-value and network rule features were conservatively excluded pending audit. |
| Residual risk | Primary-model training rows use features with no history leakage. However, the anonymised D and V columns were engineered by the data provider, and their temporal construction is unknown. |

## 2. Evaluation design

- **Reused test partition.** The historical test set was examined repeatedly
  during development. It is not an untouched hold-out, so test figures are optimistic.
- **Double use of validation.** It is used for early stopping, threshold
  selection, rule selection and the 951-policy search. With 951 candidates,
  the winning validation figure carries selection bias.
- **Capacity did not generalise.** The V2 policy met the 5% cap on validation
  (4.82%) but reached 5.44% on test. Capacity is checked at selection time and
  not enforced at run time.
- **Small pilots.** The agentic and deterministic pilots used 30 cases with 11
  frauds. Small samples cannot support claims about production performance,
  and the 100% retention figure applies only to that sample.
- **No confidence intervals** or repeated-split estimates are reported.

## 3. Data limitations

- Features are anonymised, and their meanings are not inferred.
- `card1|card2` is a **proxy entity**, not a verified customer or card.
- Shared device, browser, email or address attributes indicate **attribute
  sharing**, not criminal networks or unique physical devices.
- Identity availability correlates with fraud, but this may reflect product or
  collection differences rather than a causal link.
- The data covers a limited period from one provider, so generalisation to
  other merchants, regions or periods is unknown.

## 4. False-positive trade-offs

At the operating threshold, 55–66% of alerts are false (precision 34–45%).
Broad rules such as B08 can lift recall by five points while quadrupling
alerts. Every false alert costs analyst time and may cause customer friction,
such as a hold or a call. The cost assumptions below do not capture
reputational or customer-lifetime effects.

## 5. Financial simulation assumptions

| Parameter | Value | Note |
|---|---:|---|
| Review cost per alert | 10 | Assumed, unitless currency |
| Extra cost per false alert | 10 | Assumed |
| Recovery rate on detected fraud | 70% | Assumed |
| Review capacity | 5% of transactions | Assumed |

All "net benefit" figures are model outputs under these assumptions. They are
**not** realised savings or revenue. Results are sensitive to these
parameters, and no sensitivity analysis has been published.

## 6. LLM reliability

- Structured JSON output and evidence citations do **not** guarantee factual accuracy.
- Verification was **structural only**. Claim-level checking of LLM
  statements against the evidence was never implemented
  (`claim_level_verification: NOT_IMPLEMENTED`).
- Verification failures occurred in both workflows (1 autonomous, 2 fixed).
- LLM outputs are non-deterministic, and the 30 cases were run only once.
- A 4B-parameter local model may misread numbers or overstate risk.

## 7. Human oversight

Every escalation is a recommendation. The system must not decline, block or
report customers automatically. A human reviewer owns every outcome, and
MONITOR and PASS do not establish legitimacy.

## 8. Security considerations

- No credentials, tokens or API keys are used or stored. `.env` is git-ignored and was empty.
- `joblib` model files execute arbitrary code when loaded. Load only bundles you built yourself.
- The Ollama endpoint (`localhost:11434`) is unauthenticated, so do not expose it on a network.
- DuckDB queries use bound parameters for values. Table and column names in
  f-strings come from fixed internal lists, not user input.
- Generated dashboards and reports contain transaction-level data and should
  be treated as confidential.

## 9. Data protection

The dataset is anonymised. Even so:

- Do not redistribute raw or row-level derived data (see [DATASET.md](DATASET.md)).
- In any real deployment, transaction and device data are personal data under
  regimes such as GDPR or UK GDPR. Such a deployment would need a lawful basis,
  a DPIA, retention limits, access control, data-subject rights processes and
  safeguards for automated decision-making.

## 10. Not claimed

This project does not claim production readiness, PCI DSS compliance,
regulatory approval, proven savings, real-world fraud prevention, verified
identities, independent model validation, or affiliation with any card
network or bank.
