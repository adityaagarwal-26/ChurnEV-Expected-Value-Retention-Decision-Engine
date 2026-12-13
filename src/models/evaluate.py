"""Model evaluation, bootstrap CIs, calibration curves, lift/gain, and segment error analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)


def bootstrap_pr_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute PR-AUC and 95% bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(average_precision_score(y_true, y_prob))
    scores = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        scores.append(average_precision_score(yt, y_prob[idx]))
    if not scores:
        return point, point, point
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return point, float(lo), float(hi)


def precision_recall_at_k(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k_frac: float,
) -> Tuple[float, float]:
    """Compute precision and recall at the top-k fraction of highest-risk customers."""
    n = len(y_true)
    k = max(1, int(round(n * k_frac)))
    top_idx = np.argsort(y_prob)[::-1][:k]
    hits = y_true[top_idx].sum()
    precision = float(hits / k)
    total_pos = max(1, int(y_true.sum()))
    recall = float(hits / total_pos)
    return precision, recall


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 300,
) -> Dict[str, float]:
    """Compute full suite of classification and calibration metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    pr_auc, pr_lo, pr_hi = bootstrap_pr_auc(y_true, y_prob, n_bootstrap=n_bootstrap)
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    brier = float(brier_score_loss(y_true, y_prob))

    p10, r10 = precision_recall_at_k(y_true, y_prob, 0.10)
    p20, r20 = precision_recall_at_k(y_true, y_prob, 0.20)
    p30, r30 = precision_recall_at_k(y_true, y_prob, 0.30)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "pr_auc_ci_low": pr_lo,
        "pr_auc_ci_high": pr_hi,
        "brier_score": brier,
        "precision_at_10pct": p10,
        "recall_at_10pct": r10,
        "precision_at_20pct": p20,
        "recall_at_20pct": r20,
        "precision_at_30pct": p30,
        "recall_at_30pct": r30,
    }


def segment_error_analysis(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> pd.DataFrame:
    """Break down model performance by tenure bucket and plan type."""
    work = df_test[["tenure_days", "last_plan_days"]].copy()
    work["y_true"] = y_true
    work["y_prob"] = y_prob

    work["tenure_bucket"] = pd.cut(
        work["tenure_days"],
        bins=[-1, 90, 365, 100000],
        labels=["<90d", "90-365d", "365d+"],
    )
    work["plan_bucket"] = np.where(
        work["last_plan_days"] <= 30,
        "Monthly (<=30d)",
        np.where(work["last_plan_days"] <= 90, "Quarterly (90d)", "Long-term (180d+)"),
    )

    rows = []
    for seg_col in ["tenure_bucket", "plan_bucket"]:
        for val, grp in work.groupby(seg_col, observed=False):
            if len(grp) < 10:
                continue
            yt = grp["y_true"].values
            yp = grp["y_prob"].values
            pr = float(average_precision_score(yt, yp)) if yt.sum() > 0 else 0.0
            roc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.5
            brier = float(brier_score_loss(yt, yp))
            rows.append(
                {
                    "segment_type": seg_col,
                    "segment": str(val),
                    "count": int(len(grp)),
                    "churn_rate": float(yt.mean()),
                    "avg_pred_prob": float(yp.mean()),
                    "roc_auc": roc,
                    "pr_auc": pr,
                    "brier_score": brier,
                }
            )
    return pd.DataFrame(rows)


def plot_calibration_curves(
    y_true: np.ndarray,
    prob_dict: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save reliability diagram comparing uncalibrated vs calibrated probabilities."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    for label, probs in prob_dict.items():
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_true, probs)
        ax.plot(mean_pred, frac_pos, marker="o", label=f"{label} (Brier={brier:.4f})")
    ax.set_xlabel("Mean Predicted Churn Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.set_title("Reliability Curve (Probability Calibration)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_lift_and_gain(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path,
) -> None:
    """Save cumulative gain and lift charts."""
    order = np.argsort(y_prob)[::-1]
    y_sorted = y_true[order]
    n = len(y_sorted)
    total_pos = max(1, y_sorted.sum())

    deciles = np.linspace(0.05, 1.0, 20)
    gains = []
    lifts = []
    base_rate = y_sorted.mean()
    for frac in deciles:
        k = max(1, int(round(n * frac)))
        captured = y_sorted[:k].sum() / total_pos
        gains.append(captured)
        lifts.append((y_sorted[:k].mean()) / max(base_rate, 1e-6))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(deciles * 100, np.array(gains) * 100, marker="o", label="Model")
    ax1.plot([0, 100], [0, 100], "k--", label="Random")
    ax1.set_xlabel("% of Customers Targeted")
    ax1.set_ylabel("% of Churners Captured (Gain)")
    ax1.set_title("Cumulative Gain Chart")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(deciles * 100, lifts, marker="o", color="tab:orange", label="Model Lift")
    ax2.axhline(1.0, color="k", linestyle="--", label="Baseline (1.0x)")
    ax2.set_xlabel("% of Customers Targeted")
    ax2.set_ylabel("Lift Multiplier")
    ax2.set_title("Lift Chart")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pr_curves(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save Precision-Recall curve comparison across models."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, probs in model_probs.items():
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(rec, prec, label=f"{name} (PR-AUC={ap:.3f})")
    ax.axhline(y_true.mean(), color="k", linestyle="--", label=f"No-Skill ({y_true.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Test Snapshot)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
