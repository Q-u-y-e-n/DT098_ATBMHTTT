import unittest
from src.logic_de_re_de_dicto import run_full_logic_replication

class TestLogicReplication(unittest.TestCase):
    def test_full_paper_replication(self):
        rep = run_full_logic_replication()
        self.assertTrue(rep["all_verified"])
        self.assertTrue(rep["scenarios"]["Figure_1_Survey_a_w1"]["D_X_pregnant"])
        self.assertFalse(rep["scenarios"]["Figure_1_Survey_a_w1"]["R_X_pregnant"])
        self.assertFalse(rep["scenarios"]["Figure_2_Survey_a_w1"]["D_X_pregnant"])
        self.assertTrue(rep["scenarios"]["Figure_2_Survey_a_w1"]["R_X_pregnant"])
        self.assertTrue(rep["scenarios"]["Figure_2_Survey_a_w1"]["R_exists_husband_b"])
        self.assertFalse(rep["scenarios"]["Figure_3_Survey_a_w1"]["D_X_pregnant"])
        self.assertFalse(rep["scenarios"]["Figure_3_Survey_a_w1"]["R_X_pregnant"])
        self.assertTrue(rep["scenarios"]["Figure_3_Survey_a_w1"]["O_X_pregnant"])

    def test_undefinability_theorems(self):
        rep = run_full_logic_replication()
        for k, v in rep["undefinability_theorems"].items():
            self.assertTrue(v["passed"], f"Failed {k}")

    def test_axioms_soundness(self):
        rep = run_full_logic_replication()
        for ax, ok in rep["axioms_soundness"].items():
            self.assertTrue(ok, f"Axiom failed: {ax}")

if __name__ == "__main__":
    unittest.main()
