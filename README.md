# ORES Sentinel: Financial Fraud Intelligence and Deterministic Decision Research

## Start here · Can a fraud team handle the extra alerts?

I built and tested Sentinel internally at Ores Tech for payments teams deciding which transactions to investigate. My role was to define the review limits, compare approaches and assess what an analyst would gain from each extra alert.

**Read the result without installing anything.** On 88,581 historical transactions, adding one financial rule caught 20 more frauds and sent 703 more legitimate transactions for review.

| Approach | Alerts | Fraud detected | False alerts | Share sent to staff |
|---|---:|---:|---:|---:|
| Original model | 4,094 | 1,604 | 2,490 | 4.62% |
| Model plus rule | 4,817 | 1,624 | 3,193 | 5.44% |

With capacity for 5%, I would adjust the threshold and test again on fresh records before rollout. This sample was reused during development. All financial estimates are simulations.

**Where local AI helped.** In a separate 30-alert pilot, I compared two ways of using Qwen locally through Ollama. Giving the model a fixed sequence of checks matched the autonomous agent's aggregate results and ran 1.39 times as fast. The selected scoring policy needs no language model. Neither path calls Claude.

**Explore the evidence:** [Example investigation](reports/examples/deterministic_investigation_example.md) · [Historical results](reports/v2/chronological_evaluation.json) · [Local model comparison](reports/workflow_comparison.csv).

**Try it in two ways.** From the repository root, run `python3 scripts/review_results.py` to inspect the saved comparison with standard Python. To rebuild the models and dashboard, follow [Installation](#installation-and-reproduction) in a fresh clone. Training replaces generated reports. Allow time for training and additional time for local inference.


A local-first financial fraud intelligence research platform that combines
machine learning, historical transaction intelligence, deterministic decision
policies and experimental AI investigation workflows. It measures fraud
detection performance, operational efficiency and simulated financial outcomes.

An applied research and engineering project by **[Ores Tech](https://orestech.net)**.

> **Research prototype.** All financial figures are simulations under stated
> assumptions, not realised savings. This is not a production system and has
> not been independently validated. It has no affiliation with any card
> network or financial institution.

---

## Contents

- [Business problem](#business-problem)
- [Research objectives](#research-objectives)
- [Headline findings](#headline-findings)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Technical stack](#technical-stack)
- [Methodology](#methodology)
- [Verified benchmark results](#verified-benchmark-results)
- [Installation and reproduction](#installation-and-reproduction)
- [Example investigation output](#example-investigation-output)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [Documentation](#documentation)

---

## Business problem

Payment providers must catch fraud while keeping the following low:

- financial loss
- false alerts and customer friction
- human investigation workload
- compute cost and decision latency
- operational and regulatory risk

Classification accuracy alone does not capture this. Fraud is about 3.5% of
transactions, and a category with few fraud cases can still carry the largest
losses. ORES Sentinel asks a narrower and more practical question: **which
architecture gives the best balance of fraud caught, money recovered,
reviewer workload, explainability and compute?**

## Research objectives

1. Build a reproducible, local-only pipeline on real (anonymised) transaction data.
2. Compare simple and advanced ML models under a chronological split.
3. Choose alert thresholds on **financial outcome under review capacity**, not on F1.
4. Test whether local LLM agents add measurable value to alert triage.
5. Test whether deterministic computation can deliver that value more cheaply.
6. Add behavioural, velocity, financial, identity and network intelligence and
   measure the **incremental** value of each condition.

## Headline findings

| # | Finding | Evidence |
|---|---|---|
| 1 | Better features beat a more complex algorithm. Baseline XGBoost underperformed logistic regression; with 386 features, XGBoost reached ROC-AUC 0.889. | `reports/model_evaluation.json`, `reports/advanced_evaluation.json` |
| 2 | The best statistical threshold is not the best financial threshold. Moving from the F1 threshold (0.803) to 0.70 raised estimated net benefit by 12,543 within a 5% review cap. | `reports/policy_comparison.csv` |
| 3 | In a 30-alert pilot, a fixed LLM workflow matched the autonomous agent's aggregate results 1.39x faster. The autonomous agent called the same three tools in the same order in all 30 cases. | `reports/workflow_comparison.csv` |
| 4 | A first deterministic engine was about 250x faster than the agent but missed 4 of 11 frauds. | `reports/intelligence_comparison.csv` |
| 5 | More rules do not mean a better system. One broad rule found 171 extra frauds but added 9,030 false alerts (net −168,938). | `reports/velocity/incremental_evaluation.csv` |
| 6 | The selected V2 policy is the primary ML model plus one financial condition (F16), with zero LLM calls. The anomaly model, enhanced model and evidence-blending policies did not beat it on validation. | `reports/v2/architecture_comparison.csv` |
| 7 | On the reused historical-test partition, V2 added 9,803 estimated net benefit over primary ML, but its alert rate (5.44%) **breached** the 5% capacity it met on validation. | `reports/v2/chronological_evaluation.json` |

**Architectural conclusion:** use ML and AI where they add measurable
incremental value, and use deterministic computation wherever it is reliable
enough and cheaper. LLM investigation remains optional and experimental. It
is not part of the scoring path.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Kaggle CSVs] --> B[(DuckDB<br/>sentinel.duckdb)]
    end
    subgraph Feature_stores[Parquet feature stores]
        B --> C[Baseline and advanced<br/>386 model features]
        B --> D[Behavioural<br/>15 conditions]
        D --> E[Velocity<br/>6 windows, 20 conditions]
        D --> F[Financial<br/>20 conditions]
        B --> G[Identity 20 and<br/>Network 10 conditions]
    end
    subgraph Models
        C --> H[Primary XGBoost]
        C --> I[Enhanced XGBoost<br/>experimental]
        D & E & G --> J[Isolation Forest<br/>experimental]
    end
    subgraph Decision
        H --> K{Deterministic policy<br/>score ≥ 0.70 OR F16}
        F --> K
        K -->|REVIEW| L[Human review queue]
        K -->|MONITOR / PASS| M[Audit records]
    end
    subgraph Optional[Optional, offline]
        L -.-> N[Deterministic investigation<br/>SQL evidence + rules]
        L -.-> O[LLM investigation<br/>Ollama qwen3.5:4b]
    end
```

The policy search evaluated 951 candidate policies across 11 architecture
families on the validation partition. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Dataset

[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)
(Kaggle): real, anonymised e-commerce transactions. **The data is not included
in this repository**, and nothing derived from it at row level is published.

| Table | Records |
|---|---:|
| Training transactions (labelled) | 590,540 |
| Training identity | 144,233 |
| Test transactions (unlabelled) | 506,691 |
| Test identity | 141,907 |

The labelled 590,540 rows are split **chronologically** 70 / 15 / 15:

| Partition | Rows | Used for |
|---|---:|---|
| Training | 413,378 | Model fitting, thresholds for all rules, peer profiles |
| Validation | 88,581 | Early stopping, threshold and policy selection |
| Historical test | 88,581 | Final reporting (**reused during development; not untouched**) |

No synthetic transactions were used. See [docs/DATASET.md](docs/DATASET.md).

## Technical stack

Python 3.12 · DuckDB · Pandas · NumPy · PyArrow/Parquet · scikit-learn ·
XGBoost · CatBoost (experimental specialist) · SHAP · Joblib · LangGraph ·
Ollama with Qwen3.5:4b (experimental) · SQL · HTML/CSS.

Everything runs locally. No external LLM APIs are called.

## Methodology

**Feature engineering.** Baseline features cover amount transforms, relative
time, product, card network and type, and missing-identity, address and email
indicators. The advanced store adds the dataset's anonymised C1–C14, D1–D15
and V1–V339 variables and card and address attributes. The model uses 386 of
these. Labels and IDs are never model inputs.

**Historical intelligence.** All history is keyed on a **proxy entity**
(`card1|card2`). This is a combination of card attributes, not a verified
customer. Every rolling window uses `RANGE ... AND 1 PRECEDING` on the
seconds timestamp, so the current transaction and same-second activity are
excluded. A brute-force recomputation test confirms this for velocity counts.
Rule thresholds and peer profiles are fitted on the training partition only.

**Machine learning.** XGBoost uses class-imbalance weighting
(`scale_pos_weight`), training-derived category maps, float32 inputs and early
stopping on validation.

**Explainability.** SHAP TreeExplainer provides global importance and
per-transaction contributions. The top global features are C13, C14, amount,
C1, card type, C5 and V70. Most features are anonymised, so no business
meaning is assigned to them. SHAP explains model behaviour; it does not
establish causation.

**Financial optimisation.** Each policy is scored as
`0.70 × fraud value detected − 10 × alerts − 10 × false alerts`, subject to an
alert rate of at most 5%. The 5% cap is applied when the policy is selected on
validation. It is **not enforced** at decision time.

**Agentic vs deterministic.** A LangGraph agent with three evidence tools, a
fixed LangGraph workflow and a pure-SQL rule engine investigated the same 30
primary alerts with labels withheld.

## Verified benchmark results

Every figure below was reconciled against the saved reports and checked by
`tests/test_reports.py`. The full tables are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**Models, historical-test partition (88,581 transactions, 3,083 fraud)**

| Model | ROC-AUC | Avg precision | Precision | Recall | False positives |
|---|---:|---:|---:|---:|---:|
| Logistic regression (baseline) | 0.7706 | 0.1148 | 11.83% | 48.13% | 11,063 |
| XGBoost (baseline) | 0.7312 | 0.1124 | 14.29% | 27.67% | 5,117 |
| **XGBoost (advanced, 386 features)** | **0.8891** | **0.5020** | **55.21%** | **43.82%** | **1,096** |

**Decision policy, validation partition (88,581 transactions)**

| Policy | Threshold | Alerts | Fraud caught | Recall | Est. net benefit |
|---|---:|---:|---:|---:|---:|
| F1-optimal | 0.8028 | 2,298 | 1,387 | 45.6% | 123,009 |
| Financially optimised | 0.70 | 3,636 | 1,653 | 54.3% | 135,552 |
| **V2: primary ML + F16** | 0.70 | 4,272 | 1,668 | 54.8% | **144,955** |

**V2 on the reused historical-test partition**

| | Alerts | Alert rate | Fraud caught | Recall | Est. net benefit |
|---|---:|---:|---:|---:|---:|
| Primary ML @ 0.70 | 4,094 | 4.62% | 1,604 | 52.0% | 98,756 |
| Sentinel V2 | 4,817 | **5.44%** ⚠ | 1,624 | 52.7% | 108,559 |

**30-alert investigation pilot (validation partition; 11 fraud, 19 false alerts)**

| | Autonomous agent | Fixed LLM workflow | Deterministic v1 |
|---|---:|---:|---:|
| Fraud retained | 11 / 11 | 11 / 11 | 7 / 11 |
| False alerts removed | 5 / 19 | 5 / 19 | 16 / 19 |
| Avg time per case | 16.96 s | 12.18 s | 0.067 s |
| Verification failures | 1 | 2 | n/a |

The pilot's 100% retention applies only to the 11 frauds in this sample of
primary alerts. It is **not** a system recall figure.

## Installation and reproduction

```bash
# 1. Clone and create an environment (Python 3.12)
git clone https://github.com/CNWAOHIRI/ores-sentinel.git
cd ores-sentinel
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
brew install libomp            # macOS only: needed by XGBoost

mkdir -p data/raw
# Install the Kaggle CLI and sign in following https://github.com/Kaggle/kaggle-cli
# 2. Get the data (accept the competition rules on Kaggle first)
kaggle competitions download -c ieee-fraud-detection -p data/raw
unzip data/raw/ieee-fraud-detection.zip -d data/raw

# 3. Run the full deterministic pipeline (8 GB RAM recommended)
scripts/run_pipeline.sh

# 4. Optional alternative to step 3: full rebuild including agent pilots. Start Ollama first.
ollama pull qwen3.5:4b
scripts/run_pipeline.sh --with-llm

# 5. Checks
.venv/bin/python -m unittest discover -s tests -v
```

Single-transaction tools:

```bash
.venv/bin/python src/deterministic/engine.py --id 3577004      # deterministic, no LLM
.venv/bin/python src/investigation/investigate.py --id 3577004 # evidence + SHAP
.venv/bin/python src/agent/investigate.py --id 3577004         # LLM agent (needs Ollama)
```

The V2 operator dashboard is written locally to `reports/v2/operator_dashboard.html`.
It is not committed because it embeds transaction-level queue rows.

## Example investigation output

An abridged deterministic investigation of one historical-test transaction
(full file: [reports/examples/deterministic_investigation_example.md](reports/examples/deterministic_investigation_example.md)):

```text
Transaction 3577004       Decision: ESCALATE (simulation only)
Primary risk score        99.95 / 100      (not a calibrated probability)
Amount                    300.00
Proxy-entity history      7 prior; avg 76.54, median 82.95, max 107.95
Amount / average          3.92  -> UNUSUAL_SPENDING      (>= 3.0)
Amount / maximum          2.78  -> HISTORICAL_DEVIATION  (>= 2.0)
Risk score                      -> HIGH_PRIMARY_RISK     (>= 95)
Processing time           0.073 s, 0 LLM calls
```

## Repository structure

```text
ores-sentinel/
├── README.md, LICENSE, requirements.txt, requirements-lock.txt
├── config/deterministic_policy.json    # thresholds for the deterministic engine
├── docs/                               # architecture, history, experiments, benchmarks, model card, risks, roadmap
├── scripts/run_pipeline.sh             # end-to-end reproduction in dependency order
├── src/
│   ├── ingestion/  analysis/  features/  training/       # Phases 1-5
│   ├── scoring/  decision/  investigation/               # Phases 7-10
│   ├── agent/  verification/  secondary/  benchmark/     # Phases 11-14 (experimental)
│   ├── deterministic/                                    # Phase 15
│   ├── behavioural/  velocity/  financial/  identity/    # Phases 16-21
│   └── v2/build.py                                       # Sentinel V2 consolidated build
├── tests/                              # report-consistency, smoke and leakage checks
├── reports/                            # aggregate results only (see docs/BENCHMARKS.md)
│   └── examples/                       # publication-safe example outputs
├── data/README.md                      # data is generated locally, never committed
└── models/README.md                    # models are generated locally, never committed
```

## Limitations

- **The historical-test partition was reused** during development. It is not an independent hold-out.
- **The V2 policy breached its 5% review cap** on the test partition, because capacity is checked at selection time but not enforced.
- **Validation is used twice**: for early stopping and for threshold and policy selection.
- **The agent pilots use only 30 cases.** They are exploratory and too small for general claims.
- **Claim-level verification of LLM outputs was never implemented.** Only structural checks exist.
- Model scores are **not calibrated probabilities**.
- Proxy entities are **not verified identities**. Shared device or email attributes are **not criminal networks**.
- All financial outcomes rest on **assumed** costs (10 per review, 10 per false alert) and a 70% recovery rate.

Full list: [docs/RISK_AND_LIMITATIONS.md](docs/RISK_AND_LIMITATIONS.md) and [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data flow, storage, decision and investigation design |
| [DEVELOPMENT_HISTORY.md](docs/DEVELOPMENT_HISTORY.md) | Phase-by-phase evolution and why the architecture changed |
| [EXPERIMENTS.md](docs/EXPERIMENTS.md) | Hypotheses, method and findings of each comparison |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | All verified result tables, by evaluation population |
| [DATASET.md](docs/DATASET.md) | Obtaining the data, licensing, schema notes |
| [MODEL_CARD.md](docs/MODEL_CARD.md) | Primary and experimental model documentation |
| [RISK_AND_LIMITATIONS.md](docs/RISK_AND_LIMITATIONS.md) | Leakage, evaluation, data, security and oversight risks |
| [KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) | Quality-assurance findings from the publication review |
| [ROADMAP.md](docs/ROADMAP.md) | What enterprise deployment would require |

---

© 2026 Ores Tech. All rights reserved. · [orestech.net](https://orestech.net)
