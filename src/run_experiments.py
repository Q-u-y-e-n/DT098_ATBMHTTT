"""
Controlled Experiment Runner for DT098:
1. Generates & audits dataset (manifest, checksum, zero train-val-test host leakage)
2. Executes full De Re/De Dicto logic replication (Jiang & Naumov, 2025, DOI 10.1093/cybsec/tyae025)
3. Locks operating threshold tau* on validation split ONLY, freezes on test split
4. Runs controlled DP experiment matrix:
   5 seeds x 8 epsilons x 4 DP mechanisms (Laplace, Classical Gaussian, Analytic Gaussian, Adaptive Clamped DP)
   x 40 Monte Carlo trials + Non-private Exact Baseline
5. Performs paired statistical significance tests (Wilcoxon signed-rank & 95% Bootstrap CI)
6. Computes Composition Accounting table (Basic vs Advanced vs zCDP)
7. Runs Ablation Study (removing Analytic calibration vs removing Domain Clamping)
8. Saves all raw results, summaries, runtime/memory profiles, and leakage audit to results/
"""
from __future__ import annotations
import os, sys, json, time, platform, tracemalloc
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# Ensure project root is on sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.generate_dataset import generate_seclog_dataset
from src.logic_de_re_de_dicto import run_full_logic_replication
from src.dp_mechanisms import (
    laplace_mechanism,
    gaussian_mechanism,
    analytic_gaussian_mechanism,
    adaptive_clamped_dp_mechanism,
    calibrate_classical_gaussian_sigma,
    calibrate_analytic_gaussian_sigma,
    HAS_OPENDP,
)
from src.privacy_accountant import (
    basic_composition,
    advanced_composition,
    zcdp_gaussian_composition,
)
from src.queries_and_utility import (
    compute_alert_risk_score,
    lock_threshold_on_validation,
    evaluate_dp_release,
    de_re_posterior_bound,
)


def bootstrap_ci_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diffs = a - b
    mean_d = float(np.mean(diffs))
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_d, float(lo), float(hi)


def main() -> None:
    os.chdir(ROOT)
    os.makedirs("results", exist_ok=True)
    t_start = time.perf_counter()
    tracemalloc.start()

    with open("config/experiment_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Step 1: Dataset generation & leakage audit
    manifest = generate_seclog_dataset("config/experiment_config.json")
    df = pd.read_csv("data/seclog_alerts_clean.csv")
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    # Leakage audit
    train_h = set(df_train["host_id"])
    val_h = set(df_val["host_id"])
    test_h = set(df_test["host_id"])
    leakage_audit = {
        "train_val_host_overlap": len(train_h & val_h),
        "train_test_host_overlap": len(train_h & test_h),
        "val_test_host_overlap": len(val_h & test_h),
        "duplicate_rows_in_clean": int(df.duplicated(subset=["date", "host_id"]).sum()),
        "zero_leakage_verified": (len(train_h & val_h) == 0 and len(train_h & test_h) == 0 and len(val_h & test_h) == 0),
        "split_sizes": {"train": len(df_train), "val": len(df_val), "test": len(df_test)},
        "incident_prevalence": {
            "train": round(float(df_train["is_incident"].mean()), 4),
            "val": round(float(df_val["is_incident"].mean()), 4),
            "test": round(float(df_test["is_incident"].mean()), 4),
        },
    }
    with open("results/leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(leakage_audit, f, indent=2)

    # Step 2: Logic Replication (tyae025)
    logic_report = run_full_logic_replication()
    with open("results/logic_replication_report.json", "w", encoding="utf-8") as f:
        json.dump(logic_report, f, indent=2)

    # Step 3: Lock operating threshold tau* on validation ONLY
    val_scores = compute_alert_risk_score(df_val)
    y_val = df_val["is_incident"].to_numpy(dtype=int)
    tau_star = lock_threshold_on_validation(val_scores, y_val)

    test_scores = compute_alert_risk_score(df_test)
    y_test = df_test["is_incident"].to_numpy(dtype=int)
    upper_clip = float(np.percentile(compute_alert_risk_score(df_train), 99.5))

    # Non-private Exact Baseline on test
    exact_metrics = evaluate_dp_release(test_scores, test_scores, y_test, tau_star)

    # Step 4: Controlled DP Experiment Matrix
    seeds = cfg["seeds"]
    eps_grid = cfg["epsilon_grid"]
    delta = cfg["delta"]
    n_trials = cfg["n_trials_per_seed"]
    sensitivity = cfg["queries"]["Q1_window_count"]["sensitivity_l1"]

    mechanisms = {
        "Laplace": lambda vals, eps, rng: laplace_mechanism(vals, eps, sensitivity, rng=rng),
        "Gaussian_Classical": lambda vals, eps, rng: gaussian_mechanism(vals, eps, delta, sensitivity, rng=rng),
        "Analytic_Gaussian": lambda vals, eps, rng: analytic_gaussian_mechanism(vals, eps, delta, sensitivity, rng=rng),
        "Adaptive_Clamped_DP": lambda vals, eps, rng: adaptive_clamped_dp_mechanism(
            vals, eps, delta, sensitivity, lower_bound=0.0, upper_bound=upper_clip, rng=rng
        ),
    }

    raw_rows = []
    timing_rows = []

    for mech_name, mech_fn in mechanisms.items():
        for eps in eps_grid:
            de_re_risk = de_re_posterior_bound(eps, prior=0.05)
            for seed in seeds:
                rng = np.random.default_rng(seed * 10000 + int(round(eps * 100)))
                t0 = time.perf_counter()
                for trial in range(n_trials):
                    noisy = mech_fn(test_scores, eps, rng)
                    m = evaluate_dp_release(test_scores, noisy, y_test, tau_star)
                    m.update({
                        "mechanism": mech_name,
                        "epsilon": eps,
                        "delta": 0.0 if mech_name == "Laplace" else delta,
                        "seed": seed,
                        "trial": trial,
                        "tau_star": tau_star,
                        "de_re_posterior_bound": de_re_risk,
                    })
                    raw_rows.append(m)
                dt_ms = (time.perf_counter() - t0) * 1000.0 / n_trials
                timing_rows.append({"mechanism": mech_name, "epsilon": eps, "seed": seed, "avg_ms_per_release": dt_ms})

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv("results/raw_experiment_results.csv", index=False)

    # Summary by mechanism & epsilon
    metrics_cols = ["MAE", "RMSE", "RelErr", "FlipRate", "DecisionStability", "ACC_at_tau", "F1_at_tau", "Precision_at_tau", "Recall_at_tau", "AUROC", "AUPRC"]
    summary = df_raw.groupby(["mechanism", "epsilon"])[metrics_cols].agg(["mean", "std"]).reset_index()
    summary.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in summary.columns.values]
    summary.to_csv("results/summary_by_mechanism_eps.csv", index=False)

    # Step 5: Paired statistical tests (Adaptive_Clamped_DP vs Laplace, Gaussian_Classical, Analytic_Gaussian) at eps in [0.5, 1.0, 2.0]
    sig_rows = []
    for eps in [0.25, 0.5, 1.0, 2.0]:
        sub_prop = df_raw[(df_raw["mechanism"] == "Adaptive_Clamped_DP") & (df_raw["epsilon"] == eps)].sort_values(["seed", "trial"])
        for comp in ["Laplace", "Gaussian_Classical", "Analytic_Gaussian"]:
            sub_comp = df_raw[(df_raw["mechanism"] == comp) & (df_raw["epsilon"] == eps)].sort_values(["seed", "trial"])
            for metric in ["MAE", "F1_at_tau", "DecisionStability", "AUROC"]:
                a = sub_prop[metric].to_numpy()
                b = sub_comp[metric].to_numpy()
                mean_d, lo, hi = bootstrap_ci_diff(a, b, n_boot=cfg["bootstrap_iterations"], seed=2026)
                try:
                    stat, pval = wilcoxon(a, b)
                except ValueError:
                    stat, pval = 0.0, 1.0
                sig_rows.append({
                    "epsilon": eps,
                    "comparator": comp,
                    "metric": metric,
                    "diff_mean_prop_minus_comp": round(mean_d, 5),
                    "ci95_low": round(lo, 5),
                    "ci95_high": round(hi, 5),
                    "wilcoxon_p": float(pval),
                })
    df_sig = pd.DataFrame(sig_rows)
    df_sig.to_csv("results/paired_significance_tests.csv", index=False)

    # Step 6: Composition Accounting Table (for k = 1, 5, 10, 30, 60 daily queries at eps_0 = 0.5, delta = 1e-5)
    comp_rows = []
    eps0 = 0.5
    sigma_ag = calibrate_analytic_gaussian_sigma(eps0, delta, sensitivity=1.0)
    sigma_cg = calibrate_classical_gaussian_sigma(eps0, delta, sensitivity=1.0)
    for k in [1, 5, 10, 20, 30, 60]:
        e_basic, d_basic = basic_composition(eps0, k, delta)
        e_adv, d_adv = advanced_composition(eps0, k, delta, delta_prime=delta)
        e_zcdp_ag, d_zcdp_ag = zcdp_gaussian_composition(sigma_ag, 1.0, k, target_delta=delta)
        e_zcdp_cg, d_zcdp_cg = zcdp_gaussian_composition(sigma_cg, 1.0, k, target_delta=delta)
        comp_rows.append({
            "num_queries_k": k,
            "eps_per_query": eps0,
            "basic_eps_total": round(e_basic, 4),
            "advanced_eps_total": round(e_adv, 4),
            "zcdp_analytic_gaussian_eps": round(e_zcdp_ag, 4),
            "zcdp_classical_gaussian_eps": round(e_zcdp_cg, 4),
            "target_delta": delta,
        })
    pd.DataFrame(comp_rows).to_csv("results/composition_budget_table.csv", index=False)

    # Step 7: Ablation Study at eps = 1.0
    ablation_rows = []
    for name, fn in [
        ("Full: Adaptive_Clamped_DP (Analytic + Clamp)", mechanisms["Adaptive_Clamped_DP"]),
        ("w/o Clamping (Analytic_Gaussian only)", mechanisms["Analytic_Gaussian"]),
        ("w/o Analytic (Classical Gaussian + Clamp)", lambda v, e, r: np.clip(gaussian_mechanism(v, e, delta, sensitivity, rng=r), 0.0, upper_clip)),
        ("w/o Both (Classical Gaussian only)", mechanisms["Gaussian_Classical"]),
        ("Baseline: Standard Laplace", mechanisms["Laplace"]),
    ]:
        rng = np.random.default_rng(2026)
        ms = [evaluate_dp_release(test_scores, fn(test_scores, 1.0, rng), y_test, tau_star) for _ in range(200)]
        df_m = pd.DataFrame(ms)
        ablation_rows.append({
            "variant": name,
            "MAE_mean": round(float(df_m["MAE"].mean()), 4),
            "RMSE_mean": round(float(df_m["RMSE"].mean()), 4),
            "FlipRate_mean": round(float(df_m["FlipRate"].mean()), 4),
            "F1_mean": round(float(df_m["F1_at_tau"].mean()), 4),
            "AUROC_mean": round(float(df_m["AUROC"].mean()), 4),
            "AUPRC_mean": round(float(df_m["AUPRC"].mean()), 4),
        })
    pd.DataFrame(ablation_rows).to_csv("results/ablation_results.csv", index=False)

    # Runtime & environment metadata
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_sec = time.perf_counter() - t_start
    df_time = pd.DataFrame(timing_rows).groupby("mechanism", as_index=False)["avg_ms_per_release"].mean()
    runtime_meta = {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "opendp_installed": HAS_OPENDP,
        "tau_star_locked_on_val": round(tau_star, 4),
        "upper_clip_from_train_p995": round(upper_clip, 4),
        "exact_baseline_test": exact_metrics,
        "total_runtime_seconds": round(total_sec, 3),
        "peak_memory_mb": round(peak_mem / (1024 * 1024), 2),
        "avg_ms_per_release_by_mechanism": {
            r["mechanism"]: round(float(r["avg_ms_per_release"]), 4) for _, r in df_time.iterrows()
        },
        "total_experiment_runs": len(df_raw),
    }
    with open("results/runtime_metadata.json", "w", encoding="utf-8") as f:
        json.dump(runtime_meta, f, indent=2)

    print("Experiments completed successfully!")
    print(json.dumps(runtime_meta, indent=2))


if __name__ == "__main__":
    main()
