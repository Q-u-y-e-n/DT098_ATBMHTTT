import unittest
import numpy as np
from src.dp_mechanisms import (
    laplace_mechanism,
    gaussian_mechanism,
    analytic_gaussian_mechanism,
    adaptive_clamped_dp_mechanism,
    calibrate_classical_gaussian_sigma,
    calibrate_analytic_gaussian_sigma,
)
from src.privacy_accountant import PrivacyAccountant, BudgetExhaustedError

class TestDPMechanismsAndNegativeCases(unittest.TestCase):
    def test_negative_invalid_epsilon_raises(self):
        vals = np.array([1.0, 2.0, 3.0])
        for bad_eps in [0.0, -1.0, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                laplace_mechanism(vals, bad_eps)
            with self.assertRaises(ValueError):
                analytic_gaussian_mechanism(vals, bad_eps, delta=1e-5)

    def test_negative_invalid_delta_raises(self):
        vals = np.array([1.0, 2.0])
        for bad_delta in [0.0, -1e-5, 1.0, 1.5]:
            with self.assertRaises(ValueError):
                gaussian_mechanism(vals, 1.0, delta=bad_delta)

    def test_negative_budget_exhaustion(self):
        acc = PrivacyAccountant(max_epsilon=1.0, max_delta=1e-5)
        acc.spend("Q1", 0.6, 5e-6)
        with self.assertRaises(BudgetExhaustedError):
            acc.spend("Q2", 0.5, 5e-6)

    def test_analytic_gaussian_tighter_than_classical(self):
        for eps in [0.5, 1.0, 2.0, 5.0]:
            sig_ag = calibrate_analytic_gaussian_sigma(eps, 1e-5, 1.0)
            sig_cg = calibrate_classical_gaussian_sigma(eps, 1e-5, 1.0)
            self.assertLess(sig_ag, sig_cg)

    def test_clamped_post_processing_bounds(self):
        rng = np.random.default_rng(42)
        vals = np.array([0.0, 1.0, 5.0, 10.0])
        out = adaptive_clamped_dp_mechanism(vals, epsilon=0.5, delta=1e-5, lower_bound=0.0, upper_bound=12.0, rng=rng)
        self.assertTrue(np.all(out >= 0.0) and np.all(out <= 12.0))

    def test_reproducibility_fixed_seed(self):
        vals = np.array([2.0, 4.0, 6.0])
        r1 = laplace_mechanism(vals, 1.0, rng=np.random.default_rng(123))
        r2 = laplace_mechanism(vals, 1.0, rng=np.random.default_rng(123))
        np.testing.assert_allclose(r1, r2)

if __name__ == "__main__":
    unittest.main()
