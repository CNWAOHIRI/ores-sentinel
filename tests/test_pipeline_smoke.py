"""Smoke and leakage checks against locally generated data.

These tests are skipped automatically when the feature stores or models have
not been generated (for example, on a fresh clone without the Kaggle data).

Run:  python -m unittest discover -s tests -v
"""

from pathlib import Path
import csv
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data/features"
MODELS = ROOT / "models"

N_TRANSACTIONS = 590540

REQUIRED = [
    FEATURES / "advanced_features.parquet",
    FEATURES / "behavioural_profiles.parquet",
    FEATURES / "velocity_features.parquet",
    MODELS / "trained/advanced_xgboost.joblib",
]

HAVE_DATA = all(p.exists() for p in REQUIRED)

if HAVE_DATA:
    import duckdb


def q(sql, params=None):
    return duckdb.sql(sql, params=params).fetchall() if params is None else \
        duckdb.execute(sql, params).fetchall()


@unittest.skipUnless(HAVE_DATA, "generated data/models not present")
class FeatureStores(unittest.TestCase):

    def test_row_counts_and_unique_ids(self):
        for f in sorted(FEATURES.glob("*_*.parquet")):
            if f.name == "secondary_training.parquet":
                continue
            n, u = q(f"SELECT COUNT(*), COUNT(DISTINCT transaction_id) "
                     f"FROM read_parquet('{f}')")[0]
            self.assertEqual(n, N_TRANSACTIONS, f.name)
            self.assertEqual(u, N_TRANSACTIONS, f.name)

    def test_condition_counts(self):
        expected = {
            "behavioural_signals.parquet": ("B", 15),
            "velocity_signals.parquet": ("V", 20),
            "financial_signals.parquet": ("F", 20),
            "identity_signals.parquet": ("I", 20),
            "network_features.parquet": ("N", 10),
        }
        total = 0
        for name, (prefix, count) in expected.items():
            path = FEATURES / name
            if not path.exists():
                self.skipTest(f"{name} missing")
            cols = [r[0] for r in q(f"DESCRIBE SELECT * FROM read_parquet('{path}')")]
            rules = [c for c in cols
                     if len(c) == 3 and c[0] == prefix and c[1:].isdigit()]
            self.assertEqual(len(rules), count, name)
            total += len(rules)
        self.assertEqual(total, 85)

    def test_velocity_windows_exclude_current_and_future(self):
        """Recompute 1h and 24h counts by brute force for a sample of
        transactions and confirm they only count strictly earlier activity
        by the same proxy entity."""
        prof = str(FEATURES / "behavioural_profiles.parquet")
        vel = str(FEATURES / "velocity_features.parquet")
        mismatches = q(f"""
            WITH sample AS (
                SELECT transaction_id, transaction_time, entity_key
                FROM read_parquet('{prof}')
                WHERE entity_key IS NOT NULL
                USING SAMPLE 300 ROWS (reservoir, 7)
            ),
            brute AS (
                SELECT s.transaction_id,
                       COUNT(*) FILTER (WHERE p.transaction_time
                           BETWEEN s.transaction_time - 3600
                           AND s.transaction_time - 1) AS c1h,
                       COUNT(*) FILTER (WHERE p.transaction_time
                           BETWEEN s.transaction_time - 86400
                           AND s.transaction_time - 1) AS c24h
                FROM sample s
                JOIN read_parquet('{prof}') p
                  ON p.entity_key = s.entity_key
                GROUP BY 1
            )
            SELECT COUNT(*)
            FROM brute b
            JOIN read_parquet('{vel}') v USING (transaction_id)
            WHERE b.c1h <> v.count_1h OR b.c24h <> v.count_24h
        """)[0][0]
        self.assertEqual(mismatches, 0)


@unittest.skipUnless(HAVE_DATA, "generated data/models not present")
class Models(unittest.TestCase):

    def test_primary_bundle(self):
        import joblib
        bundle = joblib.load(MODELS / "trained/advanced_xgboost.joblib")
        for key in ["model", "features", "category_maps"]:
            self.assertIn(key, bundle)
        self.assertEqual(len(bundle["features"]), 386)
        self.assertNotIn("fraud_label", bundle["features"])
        self.assertNotIn("transaction_id", bundle["features"])

    def test_enhanced_bundle_excludes_labels(self):
        path = MODELS / "v2/enhanced_xgboost.joblib"
        if not path.exists():
            self.skipTest("V2 model not generated")
        import joblib
        feats = joblib.load(path)["features"]
        self.assertEqual(len(feats), 406)
        for banned in ["fraud_label", "transaction_id", "transaction_time",
                       "anomaly_score", "anomaly_flag"]:
            self.assertNotIn(banned, feats)
        self.assertFalse(any(f.startswith(("financial_", "behavioural_",
                                           "velocity_")) for f in feats))


@unittest.skipUnless(HAVE_DATA, "generated data/models not present")
class DeterministicEngine(unittest.TestCase):

    def test_reproduces_saved_pilot_decisions(self):
        saved = ROOT / "reports/deterministic_batch_results.csv"
        if not saved.exists():
            self.skipTest("local pilot results not present")
        sys.path.insert(0, str(ROOT / "src/deterministic"))
        import engine
        with open(saved, newline="") as f:
            cases = list(csv.DictReader(f))[:10]
        for case in cases:
            report = engine.investigate(int(case["transaction_id"]))
            self.assertEqual(report["final_decision"], case["decision"],
                             case["transaction_id"])
            self.assertEqual(report["llm_calls"], 0)
            # Repeat call must give the same decision and rule outcomes.
            # (Explanation strings are not compared: DuckDB's parallel AVG
            # can differ in the last floating-point digit between runs.)
            again = engine.investigate(int(case["transaction_id"]))
            self.assertEqual(again["final_decision"], report["final_decision"])
            self.assertEqual(
                [(r["rule"], r["triggered"]) for r in again["rules_evaluated"]],
                [(r["rule"], r["triggered"]) for r in report["rules_evaluated"]])


if __name__ == "__main__":
    unittest.main()
