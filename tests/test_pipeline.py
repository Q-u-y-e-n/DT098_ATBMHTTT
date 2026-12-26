import os, json, unittest
import pandas as pd

class TestPipelineIntegrity(unittest.TestCase):
    def test_manifest_and_zero_leakage(self):
        self.assertTrue(os.path.exists("data/manifest.json"))
        with open("data/manifest.json", "r", encoding="utf-8") as f:
            man = json.load(f)
        self.assertEqual(man["host_overlap_across_splits"], 0)
        self.assertEqual(man["files"]["seclog_alerts_clean.csv"]["missing_values"], 0)

    def test_results_artifacts_exist(self):
        for fn in [
            "results/logic_replication_report.json",
            "results/raw_experiment_results.csv",
            "results/summary_by_mechanism_eps.csv",
            "results/paired_significance_tests.csv",
            "results/ablation_results.csv",
            "results/composition_budget_table.csv",
            "results/leakage_audit.json",
            "results/runtime_metadata.json",
        ]:
            self.assertTrue(os.path.exists(fn), f"Missing artifact: {fn}")

if __name__ == "__main__":
    unittest.main()
