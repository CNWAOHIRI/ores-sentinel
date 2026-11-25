# data/

Nothing in this folder is committed apart from this file. Everything here is
either the Kaggle dataset or derived from it at transaction level.

| Path | Created by | Size (approx.) |
|---|---|---:|
| `raw/*.csv` | You: download from Kaggle (see [docs/DATASET.md](../docs/DATASET.md)) | 1.35 GB |
| `processed/sentinel.duckdb` | `src/ingestion/ingest.py` | 320 MB |
| `features/baseline_features.parquet` | `src/features/build_features.py` | 9 MB |
| `features/advanced_features.parquet` | `src/features/build_advanced.py` | 54 MB |
| `features/behavioural_profiles.parquet` | `src/behavioural/build_profiles.py` | 43 MB |
| `features/behavioural_signals.parquet` | `src/behavioural/detect.py` | 3 MB |
| `features/velocity_features.parquet` | `src/velocity/build_features.py` | 30 MB |
| `features/velocity_signals.parquet` | `src/velocity/detect.py` | 2 MB |
| `features/financial_features.parquet` | `src/financial/build_features.py` | 30 MB |
| `features/financial_signals.parquet` | `src/financial/detect.py` | 1.5 MB |
| `features/identity_signals.parquet` | `src/v2/build.py` | 1 MB |
| `features/network_features.parquet` | `src/v2/build.py` | 3 MB |
| `features/secondary_training.parquet` | `src/secondary/build_dataset.py` | 2 MB |

All feature stores hold 590,540 rows (one per labelled training transaction),
except `secondary_training.parquet` (10,990 out-of-fold primary alerts).

Run `scripts/run_pipeline.sh` to regenerate them in the correct order.
