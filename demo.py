"""
Interactive / CLI Live Demo for DT098 Defense:
Demonstrates:
1. De Re / De Dicto / Overt Logic Verification (Jiang & Naumov, 2025 - DOI 10.1093/cybsec/tyae025)
2. Differential Privacy Release on SOC Aggregate Alerts (Laplace vs Classical G. vs Adaptive Clamped DP)
3. Privacy Budget Accounting (zCDP vs Basic Composition over 60 days + BudgetExhaustedError guard)
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.logic_de_re_de_dicto import run_full_logic_replication
from src.dp_mechanisms import (
    laplace_mechanism,
    gaussian_mechanism,
    adaptive_clamped_dp_mechanism,
    calibrate_analytic_gaussian_sigma,
)
from src.privacy_accountant import (
    PrivacyAccountant,
    BudgetExhaustedError,
    basic_composition,
    zcdp_gaussian_composition,
)
from src.queries_and_utility import evaluate_dp_release, de_re_posterior_bound


def main(epsilon: float = 1.0, delta: float = 1e-5) -> None:
    os.chdir(ROOT)
    print("=" * 72)
    print("  DEMO DT098: LOGIC DE RE / DE DICTO & DIFFERENTIAL PRIVACY CHO LOG SOC")
    print("=" * 72)

    # Part 1: Logic Replication
    print("\n[1/3] KIỂM CHỨNG HỆ LOGIC DE RE / DE DICTO (DOI 10.1093/cybsec/tyae025)")
    rep = run_full_logic_replication()
    f1 = rep["scenarios"]["Figure_1_Survey_a_w1"]
    f2 = rep["scenarios"]["Figure_2_Survey_a_w1"]
    f3 = rep["scenarios"]["Figure_3_Survey_a_w1"]
    print(f"  - Hình 1 (w1, a): D_X={f1['D_X_pregnant']} (ẩn danh), R_X={f1['R_X_pregnant']}, !X(a)={f1['traceable_a']}")
    print(f"  - Hình 2 (w1, a): D_X={f2['D_X_pregnant']}, R_X={f2['R_X_pregnant']} (lộ de re!), R^exists(chồng b)={f2['R_exists_husband_b']}")
    print(f"  - Hình 3 (w1, a): D_X={f3['D_X_pregnant']}, R_X={f3['R_X_pregnant']}, O_X={f3['O_X_pregnant']}")
    print(f"  - Định lý 1–3 (Bất khả định nghĩa) & 9 Tiên đề (ĐL 4): ALL VERIFIED = {rep['all_verified']}")

    # Part 2: Live DP Release on Test Split
    print(f"\n[2/3] PHÁT HÀNH THỐNG KÊ CẢNH BÁO SOC VỚI DP (ε = {epsilon}, δ = {delta})")
    df = pd.read_csv("data/seclog_alerts_clean.csv")
    df_test = df[df["split"] == "test"].reset_index(drop=True)
    with open("results/runtime_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    tau_star = meta["tau_star_locked_on_val"]
    u_clip = meta["upper_clip_from_train_p995"]

    scores = df_test["high_crit_alerts"].to_numpy(dtype=float)
    y_true = df_test["is_incident"].to_numpy(dtype=int)
    rng = np.random.default_rng(2026)

    for name, noisy in [
        ("Exact Baseline (No DP)", scores),
        ("Laplace (ε-DP)        ", laplace_mechanism(scores, epsilon, 1.0, rng=rng)),
        ("Classical Gaussian    ", gaussian_mechanism(scores, epsilon, delta, 1.0, rng=rng)),
        ("Adaptive Clamped DP   ", adaptive_clamped_dp_mechanism(scores, epsilon, delta, 1.0, 0.0, u_clip, rng=rng)),
    ]:
        m = evaluate_dp_release(scores, noisy, y_true, tau_star)
        print(
            f"  - {name} | MAE={m['MAE']:.3f} | FlipRate={m['FlipRate']*100:5.2f}% "
            f"| F1@τ*={m['F1_at_tau']:.4f} | AUROC={m['AUROC']:.4f}"
        )
    risk = de_re_posterior_bound(epsilon, prior=0.05) * 100
    print(f"  -> Cận trên xác suất định danh De Re (Prior 5%) tại ε={epsilon}: {risk:.2f}%")

    # Part 3: Privacy Accountant & 60-Day Composition
    print("\n[3/3] KẾ TOÁN NGÂN SÁCH RIÊNG TƯ (60 NGÀY) & CHỐNG CẠN NGÂN SÁCH")
    sigma_ag = calibrate_analytic_gaussian_sigma(0.5, delta, 1.0)
    e_basic, _ = basic_composition(0.5, 60, delta)
    e_zcdp, _ = zcdp_gaussian_composition(sigma_ag, 1.0, 60, target_delta=delta)
    print(f"  - 60 truy vấn (ε₀=0.5): Basic={e_basic:.2f} vs zCDP Analytic Gaussian={e_zcdp:.2f} (Tiết kiệm {e_basic/e_zcdp:.2f}x)")

    acc = PrivacyAccountant(max_epsilon=1.0, max_delta=1e-5)
    acc.spend("Daily_Alert_Report_Day1", 0.6, 5e-6)
    try:
        acc.spend("Daily_Alert_Report_Day2", 0.6, 5e-6)
    except BudgetExhaustedError as e:
        print(f"  - Cơ chế chặn vượt ngân sách hoạt động đúng: {e}")

    print("\nDemo hoàn tất thành công!")


if __name__ == "__main__":
    eps_arg = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    main(epsilon=eps_arg)
