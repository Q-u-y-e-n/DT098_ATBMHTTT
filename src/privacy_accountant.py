"""
Privacy Budget Composition Accountant:
- Basic Sequential Composition (Dwork et al., 2006)
- Advanced Composition (Dwork, Rothblum & Vadhan, 2010)
- Zero-Concentrated Differential Privacy (zCDP, Bun & Steinke, 2016) / RDP conversion
Also tracks cumulative spend and raises BudgetExhaustedError on negative-test violations.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Tuple


class BudgetExhaustedError(RuntimeError):
    """Raised when a query exceeds the configured total privacy budget."""


def basic_composition(eps_per_query: float, k: int, delta_per_query: float = 0.0) -> Tuple[float, float]:
    return eps_per_query * k, min(1.0, delta_per_query * k)


def advanced_composition(
    eps_per_query: float,
    k: int,
    delta_per_query: float = 1e-5,
    delta_prime: float = 1e-5,
) -> Tuple[float, float]:
    term1 = math.sqrt(2.0 * k * math.log(1.0 / delta_prime)) * eps_per_query
    term2 = k * eps_per_query * (math.exp(eps_per_query) - 1.0)
    eps_total = min(eps_per_query * k, term1 + term2)
    delta_total = min(1.0, k * delta_per_query + delta_prime)
    return eps_total, delta_total


def zcdp_gaussian_composition(
    sigma: float,
    sensitivity: float,
    k: int,
    target_delta: float = 1e-5,
) -> Tuple[float, float]:
    """
    Each Gaussian query with std sigma and L2 sensitivity Delta satisfies rho-zCDP with
    rho = Delta^2 / (2 * sigma^2).
    Under k-fold composition: rho_total = k * rho.
    Conversion to (eps, delta)-DP (Bun & Steinke, 2016, Prop. 1.3):
    eps = rho_total + 2 * sqrt(rho_total * ln(1 / delta)).
    """
    rho_single = (sensitivity ** 2) / (2.0 * (sigma ** 2))
    rho_total = k * rho_single
    eps_total = rho_total + 2.0 * math.sqrt(rho_total * math.log(1.0 / target_delta))
    return eps_total, target_delta


@dataclass
class PrivacyAccountant:
    max_epsilon: float
    max_delta: float = 1e-5
    spent_epsilon: float = 0.0
    spent_delta: float = 0.0
    ledger: List[Tuple[str, float, float]] = field(default_factory=list)

    def spend(self, query_name: str, eps: float, delta: float = 0.0) -> None:
        if eps <= 0:
            raise ValueError("Epsilon per query must be > 0.")
        if self.spent_epsilon + eps > self.max_epsilon + 1e-12:
            raise BudgetExhaustedError(
                f"Budget exhausted on {query_name}: requested {eps}, remaining {self.max_epsilon - self.spent_epsilon:.4f}"
            )
        if self.spent_delta + delta > self.max_delta + 1e-12:
            raise BudgetExhaustedError(
                f"Delta budget exhausted on {query_name}: requested {delta}, remaining {self.max_delta - self.spent_delta:.2e}"
            )
        self.spent_epsilon += eps
        self.spent_delta += delta
        self.ledger.append((query_name, eps, delta))
