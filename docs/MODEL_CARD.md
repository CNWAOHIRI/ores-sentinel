# Model card: ORES Sentinel primary fraud model

## Model details

| | |
|---|---|
| Name | `advanced_xgboost` (primary model) |
| File | `models/trained/advanced_xgboost.joblib` (generated locally, not distributed) |
| Type | Gradient-boosted trees, `xgboost.XGBClassifier` (hist) |
| Owner | Ores Tech, research prototype |
| Bundle | `model`, `features` (386 names), `category_maps`, `threshold` (0.8028) |
| Training script | `src/training/train_advanced.py` |

## Intended use

- Research into fraud-alert prioritisation architectures and their economics.
- Ranking transactions for **simulated** human review.
- Educational demonstration of chronological evaluation, financial threshold
  selection and explainability.

## Out-of-scope and prohibited uses

- Automatic decline, blocking or authorisation of real payments.
- Any decision about a real person or account, including credit, onboarding,
  account closure or law-enforcement referral.
- Use on any population other than IEEE-CIS without full retraining and validation.
- Presenting scores as fraud probabilities, or as proof of fraud.
- Use in regulated production environments without independent model-risk
  validation, fairness review and compliance approval.

## Training data

- 413,378 labelled transactions: the chronologically first 70% of IEEE-CIS `train_transaction`.
- Fraud prevalence in the training slice is about 3.5%. Class imbalance is handled with
  `scale_pos_weight = negatives / positives`.
- Validation: the next 88,581 transactions, used for early stopping and threshold selection.

## Features (386)

10 engineered fields (amount, log amount, fractional amount, relative hour,
product, card network, card type, identity availability, missing address and
missing email), plus `card1`, `card2`, `card3`, `card5`, `addr1`, `addr2`,
`dist1`, `dist2`, `C1`–`C14` (14), `D1`–`D15` (15) and `V1`–`V339` (339),
for a total of 386. `card4` and `card6` enter as card network and card type. Categorical values are mapped to integers using **training-only**
mappings (unseen becomes −1), and inputs are cast to float32.

`fraud_label`, `transaction_id` and the absolute timestamp are excluded. The
test suite verifies this for the label and ID.

Top global SHAP features: C13, C14, amount, C1, card type, C5, V70, card1,
card2, C11, V294. Most are anonymised, and their real-world meaning is unknown.

## Evaluation (historical test, 88,581 transactions, 3,083 fraud)

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8891 |
| Average precision | 0.5020 |
| At threshold 0.8028: precision / recall | 55.21% / 43.82% |
| False-positive rate | 1.28% |
| At threshold 0.70 (operating policy): alerts / recall | 4,094 / 52.03% |

## Limitations

- **Scores are not calibrated.** Class weighting inflates scores. A score of
  0.70 does not mean a 70% chance of fraud.
- **The test partition was reused** across development phases, so reported
  test metrics are optimistic relative to a truly unseen hold-out.
- **Validation was used for both early stopping and threshold selection.**
- **Distribution shift.** Fraud patterns drift. The partition is about a month of
  activity, with no evaluation across seasons or merchants.
- **Anonymised features** limit explainability to model mechanics.
- **Labels** reflect the dataset's labelling process (including chargeback-related
  conventions). They are not ground-truth fraud determinations.
- **Fairness.** No protected attributes are available, so no fairness analysis
  was possible. Proxy attributes such as email domain, device and address may
  correlate with protected characteristics.

## Experimental models (not in the selected policy)

| Model | Purpose | Result |
|---|---|---|
| Baseline LR and XGBoost | Benchmarks | ROC-AUC 0.771 / 0.731 |
| CatBoost secondary specialist | Re-rank primary alerts | Alert-level ROC-AUC 0.849. Either loses fraud or adds little benefit |
| Isolation Forest (V2) | Label-free anomaly flag (top 1% of training) | Used only inside evidence and hybrid policies, which lost |
| Enhanced XGBoost (V2, 406 features) | Primary + identity/network history | Test ROC-AUC 0.8894 against 0.8891. No meaningful gain |

## Ethical and operational considerations

Every model output must go to a human reviewer, and nothing in this
repository takes automatic adverse action. Any real deployment would need
customer-impact analysis, explanation-to-customer processes, dispute handling
and regulatory review.
