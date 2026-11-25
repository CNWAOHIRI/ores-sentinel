#!/usr/bin/env bash
# ORES Sentinel - reproduce the deterministic pipeline end to end.
#
# Prerequisites:
#   - Kaggle IEEE-CIS CSVs in data/raw/ (see docs/DATASET.md)
#   - python -m venv .venv && .venv/bin/pip install -r requirements.txt
#
# Usage:
#   scripts/run_pipeline.sh            # core pipeline (no LLM)
#   scripts/run_pipeline.sh --with-llm # also run the 30-case agent pilots (needs Ollama)
#
# Notes:
#   - Order matters: later stages read parquet files written by earlier ones.
#   - Stages overwrite files in data/, models/ and reports/.
#   - Agent pilots take ~15 minutes on a laptop and need `ollama pull qwen3.5:4b`.

set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"

run() { echo; echo ">>> $*"; "$PY" "$@"; }

# Phase 1-2: ingestion and profiling
run src/ingestion/ingest.py
run src/analysis/profile.py

# Phase 3-5: features and models
run src/features/build_features.py
run src/training/train_models.py
run src/features/build_advanced.py
run src/training/train_advanced.py

# Phase 7-8: scoring benchmark and financial policy
run src/scoring/score_transactions.py --count 10000
run src/decision/optimise_policy.py

# Phase 9: single-transaction investigation evidence (example)
run src/investigation/investigate.py --id 3577004

# Phase 13: secondary specialist model (experimental)
run src/secondary/build_dataset.py
run src/secondary/train_specialist.py
run src/secondary/optimise_financial.py

if [[ "${1:-}" == "--with-llm" ]]; then
  # Phase 10-14: LLM / agentic pilots (exploratory)
  run src/investigation/generate_report.py --id 3577004
  run src/agent/evaluate.py
  run src/agent/evaluate_fixed.py
  run src/verification/audit_workflows.py
  run src/benchmark/compare_architectures.py
fi

# Phase 15: deterministic engine pilot (needs reports/agent_batch_results.csv
# from the agent pilot to select the same 30 cases)
if [[ -f reports/agent_batch_results.csv ]]; then
  run src/deterministic/evaluate.py
fi

# Phase 16-20: behavioural, velocity and financial intelligence
run src/behavioural/build_profiles.py
run src/behavioural/detect.py
run src/behavioural/evaluate.py
run src/velocity/build_features.py
run src/velocity/detect.py
run src/velocity/evaluate.py
run src/financial/build_features.py
run src/financial/detect.py
run src/financial/evaluate.py

# Phase 21: identity profiling
run src/identity/profile.py

# Sentinel V2: identity + network conditions, anomaly model,
# enhanced model, policy search, decisions and dashboard
run src/v2/build.py

# Checks
run -m unittest discover -s tests -v
