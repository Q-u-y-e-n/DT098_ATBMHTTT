import os, json, unittest

class TestAdvancedEvaluation(unittest.TestCase):
    def test_advanced_report_and_excel_exist(self):
        self.assertTrue(os.path.exists("results/advanced_evaluation_report.json"))
        self.assertTrue(os.path.exists("results/DP_Literature_and_Experiment_Benchmark_2025.xlsx"))
        with open("results/advanced_evaluation_report.json", "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertLess(
            rep["calibration_eps1"]["Adaptive_Clamped_DP"]["ECE"],
            rep["calibration_eps1"]["Gaussian_Classical"]["ECE"],
        )
        self.assertLess(
            rep["calibration_eps1"]["Adaptive_Clamped_DP"]["Brier"],
            rep["calibration_eps1"]["Gaussian_Classical"]["Brier"],
        )
        self.assertLess(rep["mcnemar_tests_eps1"]["Adaptive_Clamped_vs_Classical_Gaussian"]["p_value"], 0.01)

    def test_all_14_figures_generated(self):
        figs = [f for f in os.listdir("figures") if f.endswith(".png")]
        self.assertEqual(len(figs), 14)

if __name__ == "__main__":
    unittest.main()
