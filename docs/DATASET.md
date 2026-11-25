# Dataset

## Source

**IEEE-CIS Fraud Detection**, a Kaggle competition dataset provided by Vesta
Corporation in partnership with the IEEE Computational Intelligence Society.

https://www.kaggle.com/competitions/ieee-fraud-detection

## Licensing and redistribution

The data is subject to the Kaggle competition rules, which you must accept on
Kaggle before downloading. Those rules restrict use and redistribution.
Therefore:

- **No raw data is included in this repository.**
- **No row-level derived data is included either.** That covers DuckDB
  databases, Parquet feature stores, per-transaction reports, decision logs,
  review queues, and model binaries trained on the data.
- Only aggregate statistics (counts, rates, sums, model metrics) and one
  abridged illustrative example are published.

Review the current competition rules yourself before publishing anything
derived from the data.

## Obtaining the data

```bash
pip install kaggle                       # requires a Kaggle API token (~/.kaggle/kaggle.json)
kaggle competitions download -c ieee-fraud-detection -p data/raw
unzip data/raw/ieee-fraud-detection.zip -d data/raw
```

You can also download the files manually from the competition's *Data* tab
into `data/raw/`. Expected files:

| File | Rows | Size |
|---|---:|---:|
| `train_transaction.csv` | 590,540 | 683 MB |
| `train_identity.csv` | 144,233 | 27 MB |
| `test_transaction.csv` | 506,691 | 613 MB |
| `test_identity.csv` | 141,907 | 26 MB |
| `sample_submission.csv` | 506,691 | 6 MB |

Then run `.venv/bin/python src/ingestion/ingest.py`.

## What the project uses

Only the **labelled training files** are used for modelling and evaluation.
The Kaggle test files are ingested but unlabelled, and no experiment uses
them. No synthetic transactions were added.

## Schema notes

- `TransactionDT` is a seconds offset from an undisclosed reference time,
  not a calendar date. `relative_hour` and `relative_day` are derived from it.
- `card1`–`card6`, `addr1`/`addr2`, `P_emaildomain`/`R_emaildomain`,
  `C1`–`C14`, `D1`–`D15`, `M1`–`M9`, `V1`–`V339` and `id_01`–`id_38` are
  anonymised or masked. **This project assigns no real-world meaning to them.**
- In the training identity table the identity columns are named `id_NN`
  (underscore). The V2 build reads `id_30` (OS), `id_31` (browser) and
  `id_33` (screen), plus `DeviceType` and `DeviceInfo`.
- `entity_key = card1|card2` is a proxy for a card or account. It is not an
  identifier of a person.
- Identity rows exist for 24.42% of transactions. Missing identity is itself
  correlated with product type and fraud rate.

## Data quality checks (from `reports/data_profile.txt`)

No duplicate or missing transaction IDs, no missing or non-positive amounts,
no invalid labels, and no duplicate identity IDs.
