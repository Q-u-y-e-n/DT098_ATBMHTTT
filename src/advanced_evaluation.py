"""
Advanced Evaluation Module for DT098:
1. Probability Calibration (Reliability Diagram, ECE, Brier Score) fitted ONLY on train split
2. Decision-Curve Analysis (DCA - Net Benefit vs Treat-All / Treat-None)
3. Paired McNemar Test at locked threshold tau*
4. Stratified Error & FlipRate Analysis by Alert Density Bins & Distance to tau* ("Why right / Why wrong")
5. Generates Figures 11, 12, 13, 14 (300 DPI)
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from scipy.stats import chi2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.dp_mechanisms import (
    laplace_mechanism,
    gaussian_mechanism,
    analytic_gaussian_mechanism,
    adaptive_clamped_dp_mechanism,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, np.ndarray, np.ndarray]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_confs, bin_accs = [], []
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.sum(mask) > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
            bin_confs.append(conf)
            bin_accs.append(acc)
    return float(ece), np.array(bin_confs), np.array(bin_accs)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    b = int(np.sum(corr_a & ~corr_b))
    c = int(np.sum(~corr_a & corr_b))
    if b + c == 0:
        return {"b_a_right_b_wrong": b, "c_a_wrong_b_right": c, "chi2": 0.0, "p_value": 1.0}
    stat = ((abs(b - c) - 1.0) ** 2) / (b + c)
    pval = float(chi2.sf(stat, df=1))
    return {"b_a_right_b_wrong": b, "c_a_wrong_b_right": c, "chi2": round(float(stat), 4), "p_value": pval}


def decision_curve(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    n = len(y_true)
    nbs = []
    for pt in thresholds:
        preds = (y_prob >= pt).astype(int)
        tp = np.sum((preds == 1) & (y_true == 1))
        fp = np.sum((preds == 1) & (y_true == 0))
        nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nbs.append(nb)
    return np.array(nbs)


def draw_architecture_diagram(out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.set_xlim(0, 10.75)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#1B365D", tc="#111111", fs=8.6, bold=False):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4
        )
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fs, color=tc, fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#2E5984", lw=1.6))

    box(0.2, 4.7, 10.1, 0.55,
        "KIẾN TRÚC KHUNG THỰC NGHIỆM TÍCH HỢP DT098: LOGIC DE RE / DE DICTO + DIFFERENTIAL PRIVACY",
        fc="#1B365D", ec="#1B365D", tc="white", fs=10.2, bold=True)

    box(0.2, 3.25, 2.3, 1.1, "MÔ-ĐUN 1: TÁI LẬP LOGIC\n(Jiang & Naumov, 2025)\nDOI: 10.1093/cybsec/tyae025", fc="#E8F0FE", fs=8.3, bold=True)
    box(2.9, 3.25, 2.3, 1.1, "Mô hình 2D vị kỷ (W, A, ~x, π)\nToán tử: !X, O_X, D_X, R_X\nMở rộng: !^k, R^∃, R^k", fc="#F5F8FC", fs=8.0)
    box(5.6, 3.25, 2.2, 1.1, "Kiểm chứng tự động\n• Hình 1–3 (Khảo sát)\n• ĐL 1–3 (Tập chân lý)\n• ĐL 4 (9 Tiên đề)", fc="#F5F8FC", fs=8.0)
    box(8.15, 3.25, 2.15, 1.1, "Đầu ra Logic (100%)\nRanh giới hình thức:\nD_X (Ẩn danh) vs\nR_X (Định danh)", fc="#E6F4EA", ec="#1E8E3E", fs=8.0, bold=True)
    arrow(2.55, 3.8, 2.85, 3.8)
    arrow(5.25, 3.8, 5.55, 3.8)
    arrow(7.85, 3.8, 8.1, 3.8)

    box(0.2, 1.55, 2.2, 1.25, "MÔ-ĐUN 2: DỮ LIỆU SOC\nSecLogAlert-DP-2026\n• 7.200 cửa sổ sạch\n• Khử trùng + SHA-256\n• Tách cụm theo Host", fc="#FEF7E0", ec="#B06000", fs=7.9)
    box(2.75, 1.55, 2.35, 1.25, "Truy vấn & Khóa ngưỡng\n• Q(D) = High + Critical\n• Độ nhạy Δ₁ = Δ₂ = 1\n• Khóa τ* = 3.005 (Val)\n• U_train = 12.0 (Train)", fc="#F5F8FC", fs=7.9)
    box(5.45, 1.55, 2.35, 1.25, "4 Cơ chế DP & Accountant\n• Laplace / Classical G.\n• Analytic Gaussian\n• Adaptive Clamped DP\n• zCDP / Advanced Comp.", fc="#FCE8E6", ec="#C5221F", fs=7.9)
    box(8.15, 1.55, 2.15, 1.25, "Đánh giá toàn diện\n• MAE, RMSE, FlipRate\n• AUROC, AUPRC, F1@τ*\n• ECE/Brier, DCA\n• Wilcoxon, McNemar", fc="#E6F4EA", ec="#1E8E3E", fs=7.9)
    arrow(2.45, 2.18, 2.7, 2.18)
    arrow(5.15, 2.18, 5.4, 2.18)
    arrow(7.85, 2.18, 8.1, 2.18)

    box(1.5, 0.2, 7.5, 0.9,
        "CẦU NỐI ĐỊNH LƯỢNG: Ánh xạ ngân sách ε (và ε_total từ zCDP qua k = 60 ngày)\n"
        "→ Cận trên xác suất hậu nghiệm Bayes P(target | output) ≤ e^ε·p₀ / (e^ε·p₀ + 1 - p₀)\n"
        "→ Xác định vùng vận hành tối ưu ε ∈ [0.5, 1.5] cân bằng giữa D_X và tiện ích SOC",
        fc="#EEF3F9", ec="#1B365D", fs=8.4, bold=True)

    # Route Module 1 arrow cleanly around the outer right margin (no overlap)
    ax.plot([10.38, 10.62, 10.62], [3.8, 3.8, 0.65], color="#1E8E3E", lw=1.7)
    ax.annotate("", xy=(9.08, 0.65), xytext=(10.62, 0.65),
                arrowprops=dict(arrowstyle="->", color="#1E8E3E", lw=1.7))
    ax.annotate("", xy=(5.25, 1.15), xytext=(6.62, 1.5),
                arrowprops=dict(arrowstyle="->", color="#C5221F", lw=1.7))

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def run_advanced_evaluation() -> dict:
    os.chdir(ROOT)
    df = pd.read_csv("data/seclog_alerts_clean.csv")
    with open("results/runtime_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    tau_star = meta["tau_star_locked_on_val"]
    upper_clip = meta["upper_clip_from_train_p995"]

    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    X_tr = df_train[["high_crit_alerts"]].to_numpy(dtype=float)
    y_tr = df_train["is_incident"].to_numpy(dtype=int)
    X_te = df_test["high_crit_alerts"].to_numpy(dtype=float)
    y_te = df_test["is_incident"].to_numpy(dtype=int)

    cal_model = LogisticRegression(random_state=2026)
    cal_model.fit(X_tr, y_tr)

    rng = np.random.default_rng(2026)
    releases = {
        "Exact Baseline": X_te,
        "Laplace": laplace_mechanism(X_te, 1.0, 1.0, rng=rng),
        "Adaptive_Clamped_DP": adaptive_clamped_dp_mechanism(X_te, 1.0, 1e-5, 1.0, 0.0, upper_clip, rng=rng),
        "Analytic_Gaussian": analytic_gaussian_mechanism(X_te, 1.0, 1e-5, 1.0, rng=rng),
        "Gaussian_Classical": gaussian_mechanism(X_te, 1.0, 1e-5, 1.0, rng=rng),
    }

    cal_summary = {}
    probs = {}
    for name, sc in releases.items():
        p = cal_model.predict_proba(sc.reshape(-1, 1))[:, 1]
        probs[name] = p
        ece, bc, ba = compute_ece(y_te, p, n_bins=10)
        brier = float(brier_score_loss(y_te, p))
        cal_summary[name] = {"ECE": round(ece, 4), "Brier": round(brier, 4), "bin_confs": bc.tolist(), "bin_accs": ba.tolist()}

    pred_prop = (releases["Adaptive_Clamped_DP"] >= tau_star).astype(int)
    pred_cg = (releases["Gaussian_Classical"] >= tau_star).astype(int)
    pred_lap = (releases["Laplace"] >= tau_star).astype(int)
    mcnemar_res = {
        "Adaptive_Clamped_vs_Classical_Gaussian": mcnemar_test(y_te, pred_prop, pred_cg),
        "Adaptive_Clamped_vs_Laplace": mcnemar_test(y_te, pred_prop, pred_lap),
    }

    bins_labels = ["Thấp (0-1)", "Cận ngưỡng (2-3)", "Cao (4-6)", "Đột biến (7+)"]
    def assign_bin(v):
        if v <= 1: return "Thấp (0-1)"
        elif v <= 3: return "Cận ngưỡng (2-3)"
        elif v <= 6: return "Cao (4-6)"
        else: return "Đột biến (7+)"

    bin_arr = np.array([assign_bin(v) for v in X_te])
    dist_arr = np.clip(np.round(np.abs(X_te - tau_star)).astype(int), 0, 7)

    base_pred = (X_te >= tau_star).astype(int)
    rng2 = np.random.default_rng(2026)
    bin_stats = {b: {"mae": [], "flip": []} for b in bins_labels}
    dist_flips = {d: {"Laplace": [], "Adaptive_Clamped_DP": [], "Gaussian_Classical": []} for d in range(8)}

    for _ in range(200):
        n_lap = laplace_mechanism(X_te, 1.0, 1.0, rng=rng2)
        n_prop = adaptive_clamped_dp_mechanism(X_te, 1.0, 1e-5, 1.0, 0.0, upper_clip, rng=rng2)
        n_cg = gaussian_mechanism(X_te, 1.0, 1e-5, 1.0, rng=rng2)

        for b in bins_labels:
            m = (bin_arr == b)
            bin_stats[b]["mae"].append(float(np.mean(np.abs(n_prop[m] - X_te[m]))))
            bin_stats[b]["flip"].append(float(np.mean((n_prop[m] >= tau_star).astype(int) != base_pred[m])))

        for d in range(8):
            m = (dist_arr == d)
            if np.sum(m) > 0:
                dist_flips[d]["Laplace"].append(float(np.mean((n_lap[m] >= tau_star).astype(int) != base_pred[m])))
                dist_flips[d]["Adaptive_Clamped_DP"].append(float(np.mean((n_prop[m] >= tau_star).astype(int) != base_pred[m])))
                dist_flips[d]["Gaussian_Classical"].append(float(np.mean((n_cg[m] >= tau_star).astype(int) != base_pred[m])))

    bin_summary = {
        b: {
            "count": int(np.sum(bin_arr == b)),
            "MAE_mean": round(float(np.mean(bin_stats[b]["mae"])), 4),
            "FlipRate_pct": round(float(np.mean(bin_stats[b]["flip"])) * 100.0, 2),
        }
        for b in bins_labels
    }

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.2, "axes.labelsize": 9.5, "figure.dpi": 300, "axes.grid": True, "grid.alpha": 0.3})

    draw_architecture_diagram("figures/fig11_system_architecture.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, label="Lý tưởng (y = x)")
    col_map = {"Exact Baseline": "#111111", "Laplace": "#1f77b4", "Adaptive_Clamped_DP": "#2ca02c", "Gaussian_Classical": "#d62728"}
    for name in ["Exact Baseline", "Laplace", "Adaptive_Clamped_DP", "Gaussian_Classical"]:
        cs = cal_summary[name]
        lbl = f"{name} (ECE={cs['ECE']:.3f}, Brier={cs['Brier']:.3f})"
        ax1.plot(cs["bin_confs"], cs["bin_accs"], marker="o", lw=1.7, color=col_map[name], label=lbl)
    ax1.set_xlabel("Xác suất dự báo trung bình")
    ax1.set_ylabel("Tần suất sự cố thực tế quan sát")
    ax1.set_title(r"(a) Biểu đồ hiệu chuẩn xác suất ($\varepsilon = 1.0$)")
    ax1.legend(fontsize=7.3, loc="upper left")

    pts = np.linspace(0.05, 0.85, 45)
    prev = float(np.mean(y_te))
    nb_all = prev - (1.0 - prev) * (pts / (1.0 - pts))
    ax2.plot(pts, np.zeros_like(pts), color="grey", linestyle=":", lw=1.3, label="Treat-None (Không cảnh báo)")
    ax2.plot(pts, nb_all, color="orange", linestyle="--", lw=1.3, label="Treat-All (Cảnh báo mọi host)")
    for name in ["Exact Baseline", "Laplace", "Adaptive_Clamped_DP", "Gaussian_Classical"]:
        nb = decision_curve(y_te, probs[name], pts)
        ax2.plot(pts, nb, lw=1.8, color=col_map[name], label=name)
    ax2.set_ylim(-0.08, 0.23)
    ax2.set_xlabel(r"Ngưỡng xác suất quyết định $p_t$")
    ax2.set_ylabel("Lợi ích quyết định ròng (Net Benefit)")
    ax2.set_title(r"(b) Phân tích Đường cong Quyết định DCA ($\varepsilon = 1.0$)")
    ax2.legend(fontsize=7.4, loc="upper right")
    plt.tight_layout()
    plt.savefig("figures/fig12_calibration_and_dca.png", dpi=300)
    plt.close()

    df_sig = pd.read_csv("results/paired_significance_tests.csv")
    sub_cg = df_sig[df_sig["comparator"] == "Gaussian_Classical"]
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.8))
    eps_list = [0.25, 0.5, 1.0, 2.0]
    for ax, (met, title, col) in zip(axes, [
        ("MAE", r"$\Delta$MAE (Âm = Tốt hơn)", "#2ca02c"),
        ("F1_at_tau", r"$\Delta$F1@$\tau^*$ (Dương = Tốt hơn)", "#1f77b4"),
        ("AUROC", r"$\Delta$AUROC (Dương = Tốt hơn)", "#ff7f0e"),
    ]):
        s = sub_cg[sub_cg["metric"] == met].set_index("epsilon").loc[eps_list]
        y_pos = np.arange(len(eps_list))
        means = s["diff_mean_prop_minus_comp"].to_numpy()
        err_lo = means - s["ci95_low"].to_numpy()
        err_hi = s["ci95_high"].to_numpy() - means
        ax.axvline(0.0, color="red", linestyle="--", lw=1.1)
        ax.errorbar(means, y_pos, xerr=[err_lo, err_hi], fmt="o", color=col, capsize=4, lw=1.8, markersize=6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"ε = {e}" for e in eps_list])
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Chênh lệch TB ± 95% CI")
    fig.suptitle("Biểu đồ Forest Plot (Bootstrap 95% CI): Adaptive Clamped DP trừ Classical Gaussian", fontsize=10.2, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/fig13_forest_bootstrap_ci.png", dpi=300)
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    ds = list(range(8))
    for mname, col, lbl in [
        ("Gaussian_Classical", "#d62728", "Classical Gaussian"),
        ("Adaptive_Clamped_DP", "#2ca02c", "Adaptive Clamped DP"),
        ("Laplace", "#1f77b4", "Laplace (ε-DP)"),
    ]:
        ys = [np.mean(dist_flips[d][mname]) * 100.0 for d in ds]
        ax1.plot(ds, ys, marker="o", lw=1.8, color=col, label=lbl)
    ax1.set_xlabel(r"Khoảng cách tới ngưỡng khóa $|Q(D) - \tau^*|$")
    ax1.set_ylabel("Tỷ lệ lật quyết định FlipRate (%)")
    ax1.set_title(r"(a) Giải thích lỗi: FlipRate theo khoảng cách tới $\tau^*$")
    ax1.legend(fontsize=8)

    x_b = np.arange(len(bins_labels))
    flips_b = [bin_summary[b]["FlipRate_pct"] for b in bins_labels]
    maes_b = [bin_summary[b]["MAE_mean"] for b in bins_labels]
    ax2_twin = ax2.twinx()
    ax2.bar(x_b - 0.18, flips_b, width=0.35, color="#ff7f0e", alpha=0.85, label="FlipRate (%)")
    ax2_twin.bar(x_b + 0.18, maes_b, width=0.35, color="#1f77b4", alpha=0.85, label="MAE")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(bins_labels, fontsize=8.3)
    ax2.set_ylabel("FlipRate (%)", color="#cc5500")
    ax2_twin.set_ylabel("MAE (cảnh báo)", color="#1f77b4")
    ax2.set_title(r"(b) Phân tầng lỗi theo phân đoạn mật độ cảnh báo ($\varepsilon=1.0$)")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig("figures/fig14_error_explainability_bins.png", dpi=300)
    plt.close()

    out = {
        "calibration_eps1": {k: {"ECE": v["ECE"], "Brier": v["Brier"]} for k, v in cal_summary.items()},
        "mcnemar_tests_eps1": mcnemar_res,
        "stratified_alert_bins_eps1": bin_summary,
    }
    with open("results/advanced_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


if __name__ == "__main__":
    print(json.dumps(run_advanced_evaluation(), indent=2, ensure_ascii=False))
