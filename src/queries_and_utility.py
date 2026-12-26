"""
Aggregate Security Alert Queries, Sensitivity Calibration, Validation-Locked Threshold (tau*),
and Downstream SOC Utility & Decision Stability Metrics.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, confusion_matrix


def compute_alert_risk_score(df: pd.DataFrame) -> np.ndarray:
    """
    Aggregate alert count per host-day window:
    Q_high_crit = count_high + count_critical (sensitivity Delta_1 = 1 per single alert event,
    or clipped contribution C=10 for host-window level).
    """
    return df["high_crit_alerts"].to_numpy(dtype=float)


def lock_threshold_on_validation(scores_val: np.ndarray, y_val: np.ndarray) -> float:
    """
    Finds optimal operating threshold tau* maximizing F1 on the validation split ONLY,
    then freezes tau* for unbiased test evaluation (prevents test-set threshold leakage).
    """
    candidates = np.linspace(float(np.min(scores_val)), float(np.max(scores_val)), 200)
    best_tau = 3.0
    best_f1 = -1.0
    for tau in candidates:
        preds = (scores_val >= tau).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
    return best_tau


def evaluate_dp_release(
    true_vals: np.ndarray,
    noisy_vals: np.ndarray,
    y_true: np.ndarray,
    tau_star: float,
) -> dict:
    """
    Computes comprehensive error, classification utility, and decision stability metrics.
    """
    err = noisy_vals - true_vals
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rel_err = float(np.mean(np.abs(err) / np.maximum(np.abs(true_vals), 1.0)))

    base_pred = (true_vals >= tau_star).astype(int)
    dp_pred = (noisy_vals >= tau_star).astype(int)
    flip_rate = float(np.mean(base_pred != dp_pred))
    decision_agreement = 1.0 - flip_rate

    acc = float(np.mean(dp_pred == y_true))
    f1 = float(f1_score(y_true, dp_pred, zero_division=0))
    prec = float(precision_score(y_true, dp_pred, zero_division=0))
    rec = float(recall_score(y_true, dp_pred, zero_division=0))
    auroc = float(roc_auc_score(y_true, noisy_vals))
    auprc = float(average_precision_score(y_true, noisy_vals))
    tn, fp, fn, tp = confusion_matrix(y_true, dp_pred, labels=[0, 1]).ravel()

    return {
        "MAE": mae,
        "RMSE": rmse,
        "RelErr": rel_err,
        "FlipRate": flip_rate,
        "DecisionStability": decision_agreement,
        "ACC_at_tau": acc,
        "F1_at_tau": f1,
        "Precision_at_tau": prec,
        "Recall_at_tau": rec,
        "AUROC": auroc,
        "AUPRC": auprc,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def de_re_posterior_bound(epsilon: float, prior: float = 0.05) -> float:
    """
    Bayesian posterior upper bound on an adversary's de re singling-out probability
    given an epsilon-DP release (quantifies the soft boundary between D_X and R_X):
    P(target | output) <= (e^eps * prior) / (e^eps * prior + (1 - prior)).
    """
    e = np.exp(min(epsilon, 50.0))
    return float((e * prior) / (e * prior + (1.0 - prior)))
