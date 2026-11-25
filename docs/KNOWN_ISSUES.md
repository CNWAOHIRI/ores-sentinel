# Known issues (publication review, November 2026)

These issues were found while reconciling the repository with the project
handover. None of the historical code or saved results was changed. Fixes
that would change results should be made as new, separately saved
experiments.

## Results and evaluation

| # | Issue | Impact | Location |
|---|---|---|---|
| 1 | **The V2 selected policy breaches review capacity on test**: 5.44% against a 5% cap. Capacity is checked during selection, not enforced at decision time. | The operational workload would exceed the stated capacity. | `src/v2/build.py` Phase 24–26; `reports/v2/chronological_evaluation.json` |
| 2 | **The historical test partition is reused** across phases, and validation is reused for early stopping plus a 951-candidate search. | Reported figures are optimistic. | All training and policy scripts |
| 3 | **`Original_Primary_Policy` is mislabelled.** It uses threshold 0.70, the *optimised* policy, not the original 0.8028. It duplicates `Primary_ML` @ 0.70. | Misleading label in `all_policy_candidates.csv` and the dashboard. | `src/v2/build.py:953-957` |
| 4 | **The evidence score double-counts overlapping rules.** F16 is a strict subset of F09 (`F16 = F10 & historical & peer`; `F09 = historical & peer`), so an F16 hit scores at least 0.45. The identity and network counts also overlap their own sub-conditions. | Deterministic_Evidence and Hybrid policies are mis-weighted, though not selected. | `src/v2/build.py:809-816` |
| 5 | **The anomaly model, enhanced model and secondary specialist are not used in the selected architecture.** They remain experimental. | No impact. Documented to prevent over-claiming. | — |
| 6 | **The condition count (85) is hard-coded** in the V2 summary and dashboard. It was verified correct from the parquet schemas (15+20+20+20+10). | It would silently go wrong if rules change. | `src/v2/build.py:1182,1308` |
| 7 | **The batch scoring engine uses the original threshold** (0.8028), not the optimised 0.70. | The scoring benchmark flags fewer transactions than the operating policy would. | `src/scoring/score_transactions.py` |

## LLM and agent workflows

| # | Issue | Location |
|---|---|---|
| 8 | **Claim-level verification was never implemented.** Both workflows report `claim_level_verification: NOT_IMPLEMENTED`, and only structural checks run. | `src/agent/investigate.py:411`, `investigate_fixed.py:388` |
| 9 | **The autonomous agent's tool choice was never exercised.** All 30 cases used the same three tools in the same order. | `reports/agent_batch_results.csv` (local) |
| 10 | `evaluate_fixed.py` writes per-case output to `reports/agent_fixed/`, but that folder is absent locally, so the per-case fixed-workflow artefacts were not retained. The summary and CSV exist. | `src/agent/evaluate_fixed.py` |

## Reproducibility

| # | Issue | Location |
|---|---|---|
| 11 | **Deterministic engine explanation strings are not bit-for-bit reproducible.** DuckDB's parallel `AVG` can differ in the last floating-point digit between runs. Decisions and rule outcomes are stable (tested). | `src/deterministic/engine.py` |
| 12 | `reports/workflow_comparison.csv`, `reports/intelligence_comparison.csv` and `reports/identity/full_profile.txt` have **no generating script** in the repository. They were produced ad hoc from saved summaries, and their values match those summaries. | — |
| 13 | Some handover figures were console-only and are not in saved reports: the 1,000-transaction scoring run, ingestion time, the 18.56 s single-agent run, behavioural category distributions, velocity percentiles and peer medians. They are marked † in BENCHMARKS.md. | — |
| 14 | Scripts execute at import time and have no shared configuration module. Paths are relative to the repository root via `Path(__file__).parents[2]`, so no absolute paths are hard-coded. | `src/**` |
| 15 | The original `requirements.txt` was a full environment freeze, including Jupyter. It is preserved as `requirements-lock.txt`, and `requirements.txt` now lists direct dependencies only. | — |

## Memory

`src/v2/build.py` loads the 390-column advanced store plus all signal modules
into pandas. Peak memory was not measured, so 8 GB or more of RAM is
recommended. DuckDB is capped at 4 GB and 4 threads.
