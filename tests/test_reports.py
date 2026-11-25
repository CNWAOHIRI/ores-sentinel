"""Consistency checks over the published aggregate reports.

These tests need no dataset. They confirm that the benchmark figures quoted
in the documentation agree with the saved reports, and that the saved reports
are internally consistent (selection logic, arithmetic, capacity flags).

Run:  python -m unittest discover -s tests -v
"""

from pathlib import Path
import csv
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load(name):
    return json.loads((REPORTS / name).read_text())


def rows(name):
    with open(REPORTS / name, newline="") as f:
        return list(csv.DictReader(f))


class BaselineAndAdvancedModels(unittest.TestCase):

    def test_baseline_models(self):
        lr, xgb = load("model_evaluation.json")
        self.assertEqual(lr["model"], "logistic_regression")
        self.assertAlmostEqual(lr["roc_auc"], 0.7706)
        self.assertEqual(lr["fraud_detected"], 1484)
        self.assertEqual(xgb["model"], "xgboost")
        self.assertAlmostEqual(xgb["roc_auc"], 0.7312)
        self.assertEqual(xgb["fraud_detected"], 853)

    def test_advanced_model(self):
        a = load("advanced_evaluation.json")
        self.assertEqual(a["features"], 386)
        self.assertEqual(a["best_iteration"], 434)
        self.assertAlmostEqual(a["roc_auc"], 0.8891)
        self.assertAlmostEqual(a["average_precision"], 0.502)
        self.assertEqual(a["fraud_detected"] + a["fraud_missed"], 3083)
        self.assertAlmostEqual(a["threshold"], 0.8028, places=4)


class FinancialPolicy(unittest.TestCase):

    def test_recommended_policy_is_best_within_capacity(self):
        table = rows("policy_comparison.csv")
        eligible = [r for r in table if r["within_capacity"] == "True"]
        best = max(eligible, key=lambda r: float(r["estimated_net_benefit"]))
        rec = load("recommended_policy.json")["recommended_policy"]
        self.assertAlmostEqual(float(best["threshold"]), rec["threshold"])
        self.assertEqual(int(best["alerts"]), rec["alerts"])

    def test_net_benefit_arithmetic(self):
        p = load("recommended_policy.json")
        a, r = p["assumptions"], p["recommended_policy"]
        recovery = r["detected_value"] * a["recovery_rate"]
        cost = (r["alerts"] * a["review_cost"]
                + r["false_alerts"] * a["false_alert_cost"])
        self.assertAlmostEqual(recovery - cost, r["estimated_net_benefit"], places=1)
        self.assertLessEqual(r["alert_rate"], a["max_alert_rate"])


class AgenticPilots(unittest.TestCase):

    def test_pilot_sample_composition(self):
        for name in ["agent_batch_summary.json", "fixed_batch_summary.json"]:
            s = load(name)
            self.assertEqual(s["sample_size"], 30)
            self.assertEqual(s["baseline_fraud_alerts"], 11)
            self.assertEqual(s["baseline_false_alerts"], 19)

    def test_deterministic_pilot(self):
        d = load("deterministic_batch_summary.json")
        self.assertEqual(d["llm_calls"], 0)
        self.assertEqual(d["genuine_fraud_retained"], 7)
        self.assertEqual(d["additional_fraud_missed"], 4)

    def test_architecture_comparison(self):
        res = {r["architecture"]: r for r in load("architecture_comparison.json")["results"]}
        self.assertEqual(res["C_Agentic"]["incremental_benefit"], 100.0)
        self.assertEqual(res["B1_Statistical_Dual_ML"]["fraud_missed"], 1)
        self.assertEqual(res["D1_Statistical_Hybrid"]["agent_investigations"], 5)


class SentinelV2(unittest.TestCase):

    def test_selected_policy_is_best_validation_candidate(self):
        cands = rows("v2/all_policy_candidates.csv")
        self.assertEqual(len(cands), 951)
        eligible = [c for c in cands if c["within_capacity"] == "True"]
        best = max(eligible, key=lambda c: float(c["estimated_net_benefit"]))
        sel = load("v2/selected_policy.json")["policy"]
        self.assertEqual(best["architecture"], sel["architecture"])
        self.assertEqual(sel["architecture"], "Primary_ML_F16")
        self.assertLessEqual(sel["alert_rate"], 0.05)

    def test_condition_count(self):
        s = load("v2/project_summary.json")
        # 15 behavioural + 20 velocity + 20 financial + 20 identity + 10 network
        self.assertEqual(s["deterministic_conditions"], 15 + 20 + 20 + 20 + 10)
        self.assertEqual(s["llm_calls"], 0)

    def test_historical_test_capacity_breach_is_recorded(self):
        t = load("v2/chronological_evaluation.json")
        self.assertEqual(t["status"], "REUSED_HISTORICAL_TEST")
        self.assertGreater(t["sentinel_v2"]["alert_rate"], 0.05)
        self.assertTrue(t["capacity_breach"])


if __name__ == "__main__":
    unittest.main()
