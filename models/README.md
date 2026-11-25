# models/

Model binaries are not committed: they are derived from the Kaggle data and
are reproducible locally with `scripts/run_pipeline.sh`.

| Path | Created by | Contents |
|---|---|---|
| `trained/logistic_regression.joblib` | `src/training/train_models.py` | Baseline logistic regression |
| `trained/xgboost.joblib` | `src/training/train_models.py` | Baseline XGBoost (baseline feature set) |
| `trained/advanced_xgboost.joblib` | `src/training/train_advanced.py` | **Primary model.** Dict: `model`, `features` (386), `category_maps`, `threshold` (0.8028) |
| `trained/secondary_catboost.joblib` | `src/secondary/train_specialist.py` | Experimental alert-triage specialist (CatBoost). Not used in the selected policy |
| `v2/isolation_forest.joblib` | `src/v2/build.py` | Unsupervised anomaly model (75 inputs, training-only fit). Not used in the selected policy |
| `v2/enhanced_xgboost.joblib` | `src/v2/build.py` | Enhanced XGBoost (406 features). Not used in the selected policy |

`joblib` files execute code when loaded. Only load bundles you produced yourself.

See [docs/MODEL_CARD.md](../docs/MODEL_CARD.md).
