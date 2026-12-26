"""
Faithful computational replication of:
Junli Jiang & Pavel Naumov (2025), "De re/de dicto distinction: a logicians' perspective on data anonymity",
Journal of Cybersecurity, 11(1), tyae025. https://doi.org/10.1093/cybsec/tyae025

Implements:
- Definition 1 & 2: Two-dimensional egocentric data-informed epistemic model (W, A, {~_x}, pi)
- Modalities: Traceability (!X), Overt (O_X), De Dicto (D_X), De Re (R_X)
- Replication of Family Planning Survey scenarios (Figures 1, 2, 3)
- Replication of Truth Set Algebra Undefinability proofs (Figures 4, 5, 6; Theorems 1, 2, 3)
- Automated verification of Axioms 1-9 and Soundness (Theorem 4)
- Replication of k-anonymity extensions (!^k X, R^exists_X, R^k_X) from Future Work section
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Set, Tuple, FrozenSet, Callable, List, Any
from itertools import combinations


@dataclass
class EgocentricModel:
    worlds: List[str]
    agents: List[str]
    # data_vars[var_name][(w, a)] = value (defines equivalence relation ~_x)
    data_vars: Dict[str, Dict[Tuple[str, str], Any]]
    # valuation[prop_name] = set of (w, a) pairs
    valuation: Dict[str, Set[Tuple[str, str]]]

    def pairs(self) -> List[Tuple[str, str]]:
        return [(w, a) for w in self.worlds for a in self.agents]

    def equiv(self, p1: Tuple[str, str], p2: Tuple[str, str], X: FrozenSet[str]) -> bool:
        """(u1, a1) ~_X (u2, a2) iff same value for every x in X. Always True for empty X."""
        return all(self.data_vars[x][p1] == self.data_vars[x][p2] for x in X)

    def equiv_class(self, w: str, a: str, X: FrozenSet[str]) -> List[Tuple[str, str]]:
        return [(u, b) for u in self.worlds for b in self.agents if self.equiv((w, a), (u, b), X)]

    # --- Definition 2: Satisfaction relations ---
    def sat_prop(self, w: str, a: str, p: str) -> bool:
        return (w, a) in self.valuation.get(p, set())

    def sat_traceable(self, w: str, a: str, X: FrozenSet[str]) -> bool:
        """w, a ||- !X iff a == b for all (u, b) with (w, a) ~_X (u, b)."""
        return all(a == b for (u, b) in self.equiv_class(w, a, X))

    def sat_O(self, w: str, a: str, X: FrozenSet[str], phi_set: Set[Tuple[str, str]]) -> bool:
        """w, a ||- O_X phi iff (u, a) in [[phi]] for all u with (w, a) ~_X (u, a)."""
        return all((u, a) in phi_set for u in self.worlds if self.equiv((w, a), (u, a), X))

    def sat_D(self, w: str, a: str, X: FrozenSet[str], phi_set: Set[Tuple[str, str]]) -> bool:
        """w, a ||- D_X phi iff (u, b) in [[phi]] for all (u, b) with (w, a) ~_X (u, b)."""
        return all((u, b) in phi_set for (u, b) in self.equiv_class(w, a, X))

    def sat_R(self, w: str, a: str, X: FrozenSet[str], phi_set: Set[Tuple[str, str]]) -> bool:
        """w, a ||- R_X phi iff (u, a) in [[phi]] for all (u, b) with (w, a) ~_X (u, b)."""
        return all((u, a) in phi_set for (u, b) in self.equiv_class(w, a, X))

    # --- Truth sets (Definition 3) ---
    def truth_set_prop(self, p: str) -> FrozenSet[Tuple[str, str]]:
        return frozenset(self.valuation.get(p, set()))

    def truth_set_traceable(self, X: FrozenSet[str]) -> FrozenSet[Tuple[str, str]]:
        return frozenset((w, a) for (w, a) in self.pairs() if self.sat_traceable(w, a, X))

    def truth_set_O(self, X: FrozenSet[str], phi_set: FrozenSet[Tuple[str, str]]) -> FrozenSet[Tuple[str, str]]:
        return frozenset((w, a) for (w, a) in self.pairs() if self.sat_O(w, a, X, set(phi_set)))

    def truth_set_D(self, X: FrozenSet[str], phi_set: FrozenSet[Tuple[str, str]]) -> FrozenSet[Tuple[str, str]]:
        return frozenset((w, a) for (w, a) in self.pairs() if self.sat_D(w, a, X, set(phi_set)))

    def truth_set_R(self, X: FrozenSet[str], phi_set: FrozenSet[Tuple[str, str]]) -> FrozenSet[Tuple[str, str]]:
        return frozenset((w, a) for (w, a) in self.pairs() if self.sat_R(w, a, X, set(phi_set)))

    # --- Future Work: k-anonymity extensions (Section 7 of paper) ---
    def sat_k_traceable(self, w: str, a: str, X: FrozenSet[str], k: int) -> bool:
        """w, a ||- !^k X iff all b with (w, a) ~_X (u, b) belong to a set of at most k agents."""
        agents_seen = {b for (u, b) in self.equiv_class(w, a, X)}
        return len(agents_seen) <= k

    def sat_R_exists(self, w: str, a: str, X: FrozenSet[str], phi_set: Set[Tuple[str, str]]) -> bool:
        """w, a ||- R^exists_X phi iff exists a' in A s.t. for all (u,b) ~_X (w,a), (u, a') in [[phi]]."""
        eq = self.equiv_class(w, a, X)
        return any(all((u, ap) in phi_set for (u, _b) in eq) for ap in self.agents)

    def sat_R_k(self, w: str, a: str, X: FrozenSet[str], phi_set: Set[Tuple[str, str]], k: int) -> bool:
        """w, a ||- R^k_X phi iff exists group of <=k agents s.t. in every equiv world u, at least one satisfies phi."""
        eq = self.equiv_class(w, a, X)
        k_eff = min(k, len(self.agents))
        for group in combinations(self.agents, k_eff):
            if all(any((u, g) in phi_set for g in group) for (u, _b) in eq):
                return True
        return False


def build_figure1_model() -> EgocentricModel:
    """Figure 1: Family Planning survey (age, sex, reply = individual expecting child)."""
    worlds = ["w1", "w2", "w3", "w4"]
    agents = ["a", "b", "c", "d"]
    age = {(w, ag): (25 if ag == "d" else 23) for w in worlds for ag in agents}
    sex = {(w, ag): ("F" if ag in ("a", "c") else "M") for w in worlds for ag in agents}
    pregnant_pairs = {("w1", "a"), ("w2", "c"), ("w3", "a"), ("w3", "c")}
    reply = {(w, ag): ("+" if (w, ag) in pregnant_pairs else "-") for w in worlds for ag in agents}
    return EgocentricModel(
        worlds=worlds,
        agents=agents,
        data_vars={"age": age, "sex": sex, "reply": reply},
        valuation={"is_pregnant": pregnant_pairs},
    )


def build_figure2_model() -> EgocentricModel:
    """Figure 2: Family Planning survey (age, city, reply = family expecting child). a,b in Bath; c,d in York."""
    worlds = ["w1", "w2", "w3", "w4"]
    agents = ["a", "b", "c", "d"]
    age = {(w, ag): (25 if ag == "d" else 23) for w in worlds for ag in agents}
    city = {(w, ag): ("Bath" if ag in ("a", "b") else "York") for w in worlds for ag in agents}
    pregnant_pairs = {("w1", "a"), ("w2", "c"), ("w3", "a"), ("w3", "c")}
    family_plus = {
        ("w1", "a"), ("w1", "b"),
        ("w2", "c"), ("w2", "d"),
        ("w3", "a"), ("w3", "b"), ("w3", "c"), ("w3", "d"),
    }
    reply = {(w, ag): ("+" if (w, ag) in family_plus else "-") for w in worlds for ag in agents}
    return EgocentricModel(
        worlds=worlds,
        agents=agents,
        data_vars={"age": age, "city": city, "reply": reply},
        valuation={"is_pregnant": pregnant_pairs},
    )


def build_figure3_model() -> EgocentricModel:
    """Figure 3: Same as Fig 2 except agent c relocated to Bath while married to d in York."""
    m = build_figure2_model()
    for w in m.worlds:
        m.data_vars["city"][(w, "c")] = "Bath"
    return m


def verify_undefinability_theorems() -> Dict[str, Any]:
    """Replicates Theorems 1, 2, 3 via Truth Set Algebra on Figures 4, 5, 6."""
    results = {}

    # --- Theorem 1 (Fig 4): R_x p undefinable from !, O, D ---
    m4 = EgocentricModel(
        worlds=["w", "u", "v"],
        agents=["a", "b"],
        data_vars={"x": {
            ("w", "a"): "+", ("w", "b"): "+",
            ("u", "a"): "-", ("u", "b"): "+",
            ("v", "a"): "-", ("v", "b"): "-",
        }},
        valuation={"p": {("w", "a"), ("w", "b"), ("u", "b")}},
    )
    all4 = frozenset(m4.pairs())
    p4 = m4.truth_set_prop("p")
    family4 = {p4, frozenset(), all4 - p4, all4}
    closure_O_D_4 = all(
        m4.truth_set_O(X, s) in family4 and m4.truth_set_D(X, s) in family4
        for s in family4 for X in [frozenset(), frozenset(["x"])]
    ) and all(m4.truth_set_traceable(X) in family4 for X in [frozenset(), frozenset(["x"])])
    Rxp4 = m4.truth_set_R(frozenset(["x"]), p4)
    results["theorem_1_R_undefinable"] = {
        "algebra_closed_under_bang_O_D": closure_O_D_4,
        "Rxp_outside_algebra": Rxp4 not in family4,
        "Rxp_truth_set": sorted(list(Rxp4)),
        "passed": bool(closure_O_D_4 and (Rxp4 not in family4)),
    }

    # --- Theorem 2 (Fig 5): O_x p undefinable from !, R, D ---
    m5 = EgocentricModel(
        worlds=["w", "u", "v", "t"],
        agents=["a", "b"],
        data_vars={"x": {
            ("w", "a"): "-", ("w", "b"): "-",
            ("u", "a"): "+", ("u", "b"): "-",
            ("v", "a"): "-", ("v", "b"): "+",
            ("t", "a"): "+", ("t", "b"): "+",
        }},
        valuation={"p": {("w", "b"), ("u", "a"), ("v", "b"), ("t", "a")}},
    )
    all5 = frozenset(m5.pairs())
    p5 = m5.truth_set_prop("p")
    family5 = {p5, frozenset(), all5 - p5, all5}
    closure_R_D_5 = all(
        m5.truth_set_R(X, s) in family5 and m5.truth_set_D(X, s) in family5
        for s in family5 for X in [frozenset(), frozenset(["x"])]
    ) and all(m5.truth_set_traceable(X) in family5 for X in [frozenset(), frozenset(["x"])])
    Oxp5 = m5.truth_set_O(frozenset(["x"]), p5)
    results["theorem_2_O_undefinable"] = {
        "algebra_closed_under_bang_R_D": closure_R_D_5,
        "Oxp_outside_algebra": Oxp5 not in family5,
        "Oxp_truth_set": sorted(list(Oxp5)),
        "passed": bool(closure_R_D_5 and (Oxp5 not in family5)),
    }

    # --- Theorem 3 (Fig 6): D_x p undefinable from !, O, R ---
    m6 = EgocentricModel(
        worlds=["w", "u"],
        agents=["a", "b", "c", "d", "e"],
        data_vars={"x": {
            ("w", "a"): "1", ("w", "b"): "-", ("w", "c"): "-", ("w", "d"): "-", ("w", "e"): "2",
            ("u", "a"): "-", ("u", "b"): "1", ("u", "c"): "2", ("u", "d"): "2", ("u", "e"): "-",
        }},
        valuation={"p": {("w", "a"), ("w", "c"), ("w", "e"), ("u", "b"), ("u", "d")}},
    )
    all6 = frozenset(m6.pairs())
    p6 = m6.truth_set_prop("p")
    family6 = {p6, frozenset(), all6 - p6, all6}
    closure_O_R_6 = all(
        m6.truth_set_O(X, s) in family6 and m6.truth_set_R(X, s) in family6
        for s in family6 for X in [frozenset(), frozenset(["x"])]
    ) and all(m6.truth_set_traceable(X) in family6 for X in [frozenset(), frozenset(["x"])])
    Dxp6 = m6.truth_set_D(frozenset(["x"]), p6)
    results["theorem_3_D_undefinable"] = {
        "algebra_closed_under_bang_O_R": closure_O_R_6,
        "Dxp_outside_algebra": Dxp6 not in family6,
        "Dxp_truth_set": sorted(list(Dxp6)),
        "passed": bool(closure_O_R_6 and (Dxp6 not in family6)),
    }
    return results


def verify_all_axioms_soundness(models: List[EgocentricModel]) -> Dict[str, bool]:
    """Numerically verifies Axioms 1-9 (Theorem 4: Soundness) across all given models and variable subsets."""
    checks = {
        "A1_Truth_O": True,
        "A2_Introspection_DeRe": True,
        "A3_Negative_Introspection_O_D": True,
        "A4_Distributivity_O_D_R": True,
        "A5_Monotonicity_Modal_and_Trace": True,
        "A6_Overt_Knowledge_D_R": True,
        "A7_Introspection_Traceability": True,
        "A8_DataFree_Knowledge": True,
        "A9_Traceable_Data": True,
    }
    for m in models:
        vars_list = list(m.data_vars.keys())
        subsets = [frozenset()] + [frozenset(c) for r in range(1, len(vars_list) + 1) for c in combinations(vars_list, r)]
        all_p = frozenset(m.pairs())
        # Candidate formulas: all atomic props + their negations
        phi_candidates = []
        for pname in m.valuation:
            ts = m.truth_set_prop(pname)
            phi_candidates.extend([ts, all_p - ts])

        for X in subsets:
            bangX = m.truth_set_traceable(X)
            # A7: !X -> D_X !X
            if not bangX.issubset(m.truth_set_D(X, bangX)):
                checks["A7_Introspection_Traceability"] = False

            for phi in phi_candidates:
                Ox = m.truth_set_O(X, phi)
                Dx = m.truth_set_D(X, phi)
                Rx = m.truth_set_R(X, phi)

                # A1: O_X phi -> phi
                if not Ox.issubset(phi):
                    checks["A1_Truth_O"] = False
                # A2: R_X phi -> O_X R_X phi
                if not Rx.issubset(m.truth_set_O(X, Rx)):
                    checks["A2_Introspection_DeRe"] = False
                # A3: ~Box_X phi -> Box_X ~Box_X phi for O, D
                if not (all_p - Ox).issubset(m.truth_set_O(X, all_p - Ox)):
                    checks["A3_Negative_Introspection_O_D"] = False
                if not (all_p - Dx).issubset(m.truth_set_D(X, all_p - Dx)):
                    checks["A3_Negative_Introspection_O_D"] = False
                # A6: D_X phi -> O_X phi and R_X phi -> O_X phi
                if not (Dx.issubset(Ox) and Rx.issubset(Ox)):
                    checks["A6_Overt_Knowledge_D_R"] = False
                # A9: !X -> (O_X phi -> Box_X phi) for D, R
                if not ((bangX & Ox).issubset(Dx) and (bangX & Ox).issubset(Rx)):
                    checks["A9_Traceable_Data"] = False

                # A4: Distributivity for O, D, R with psi = phi_candidates[-1]
                psi = phi_candidates[-1]
                imp = (all_p - phi) | psi
                for fn in (m.truth_set_O, m.truth_set_D, m.truth_set_R):
                    if not (fn(X, imp) & fn(X, phi)).issubset(fn(X, psi)):
                        checks["A4_Distributivity_O_D_R"] = False

            # A5: Monotonicity X subset Y
            for Y in subsets:
                if X.issubset(Y):
                    if not bangX.issubset(m.truth_set_traceable(Y)):
                        checks["A5_Monotonicity_Modal_and_Trace"] = False
                    for phi in phi_candidates:
                        for fn in (m.truth_set_O, m.truth_set_D, m.truth_set_R):
                            if not fn(X, phi).issubset(fn(Y, phi)):
                                checks["A5_Monotonicity_Modal_and_Trace"] = False

        # A8: Data-Free Knowledge: O_empty phi -> R_empty phi, D_empty phi -> R_empty phi
        empty = frozenset()
        for phi in phi_candidates:
            Re = m.truth_set_R(empty, phi)
            if not (m.truth_set_O(empty, phi).issubset(Re) and m.truth_set_D(empty, phi).issubset(Re)):
                checks["A8_DataFree_Knowledge"] = False

    return checks


def run_full_logic_replication() -> Dict[str, Any]:
    m1 = build_figure1_model()
    m2 = build_figure2_model()
    m3 = build_figure3_model()

    X1 = frozenset(["age", "sex", "reply"])
    X2 = frozenset(["age", "city", "reply"])
    p1 = m1.valuation["is_pregnant"]
    p2 = m2.valuation["is_pregnant"]
    p3 = m3.valuation["is_pregnant"]

    scenarios = {
        "Figure_1_Survey_a_w1": {
            "D_X_pregnant": m1.sat_D("w1", "a", X1, p1),       # Expected True
            "R_X_pregnant": m1.sat_R("w1", "a", X1, p1),       # Expected False
            "O_X_pregnant": m1.sat_O("w1", "a", X1, p1),       # Expected True
            "traceable_a": m1.sat_traceable("w1", "a", X1),    # Expected False
            "traceable_b": m1.sat_traceable("w1", "b", X1),    # Expected True
            "k2_traceable_a": m1.sat_k_traceable("w1", "a", X1, 2), # Expected True (a or c)
        },
        "Figure_2_Survey_a_w1": {
            "D_X_pregnant": m2.sat_D("w1", "a", X2, p2),       # Expected False
            "R_X_pregnant": m2.sat_R("w1", "a", X2, p2),       # Expected True
            "O_X_pregnant": m2.sat_O("w1", "a", X2, p2),       # Expected True
            "R_X_husband_b_own": m2.sat_R("w1", "b", X2, p2),  # Expected False
            "R_exists_husband_b": m2.sat_R_exists("w1", "b", X2, p2), # Expected True (violates wife's privacy!)
            "R_k2_husband_b": m2.sat_R_k("w1", "b", X2, p2, 2), # Expected True
        },
        "Figure_3_Survey_a_w1": {
            "D_X_pregnant": m3.sat_D("w1", "a", X2, p3),       # Expected False
            "R_X_pregnant": m3.sat_R("w1", "a", X2, p3),       # Expected False
            "O_X_pregnant": m3.sat_O("w1", "a", X2, p3),       # Expected True
        },
    }

    undef = verify_undefinability_theorems()
    axioms = verify_all_axioms_soundness([m1, m2, m3])
    return {
        "paper_doi": "10.1093/cybsec/tyae025",
        "scenarios": scenarios,
        "undefinability_theorems": undef,
        "axioms_soundness": axioms,
        "all_verified": (
            scenarios["Figure_1_Survey_a_w1"]["D_X_pregnant"] is True
            and scenarios["Figure_1_Survey_a_w1"]["R_X_pregnant"] is False
            and scenarios["Figure_2_Survey_a_w1"]["D_X_pregnant"] is False
            and scenarios["Figure_2_Survey_a_w1"]["R_X_pregnant"] is True
            and scenarios["Figure_2_Survey_a_w1"]["R_exists_husband_b"] is True
            and scenarios["Figure_3_Survey_a_w1"]["D_X_pregnant"] is False
            and scenarios["Figure_3_Survey_a_w1"]["R_X_pregnant"] is False
            and scenarios["Figure_3_Survey_a_w1"]["O_X_pregnant"] is True
            and all(v["passed"] for v in undef.values())
            and all(axioms.values())
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_full_logic_replication(), indent=2))
