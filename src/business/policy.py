"""Expected-value targeting policy, naive baseline comparisons, and sensitivity analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_BUDGET,
    DEFAULT_CLV,
    DEFAULT_OFFER_COST,
    DEFAULT_OFFER_SUCCESS_RATE,
    FIGURES_DIR,
    RANDOM_SEED,
)


def compute_expected_value(
    churn_probs: np.ndarray,
    offer_cost: float = DEFAULT_OFFER_COST,
    offer_success_rate: float = DEFAULT_OFFER_SUCCESS_RATE,
    clv: float = DEFAULT_CLV,
) -> np.ndarray:
    """Compute per-customer expected net value: P(churn) * P(offer_works) * CLV - offer_cost."""
    probs = np.asarray(churn_probs, dtype=float)
    return probs * offer_success_rate * clv - offer_cost


def select_target_cohort(
    df: pd.DataFrame,
    churn_probs: np.ndarray,
    offer_cost: float = DEFAULT_OFFER_COST,
    offer_success_rate: float = DEFAULT_OFFER_SUCCESS_RATE,
    clv: float = DEFAULT_CLV,
    budget: Optional[float] = DEFAULT_BUDGET,
) -> pd.DataFrame:
    """Rank customers by expected net value and select EV > 0 within budget."""
    out = df.copy()
    out["churn_prob"] = np.asarray(churn_probs, dtype=float)
    out["expected_net_value"] = compute_expected_value(
        out["churn_prob"].values,
        offer_cost=offer_cost,
        offer_success_rate=offer_success_rate,
        clv=clv,
    )
    out = out.sort_values("expected_net_value", ascending=False).reset_index(drop=True)
    out["ev_rank"] = np.arange(1, len(out) + 1)

    max_targets = len(out) if budget is None or offer_cost <= 0 else int(budget // offer_cost)
    out["targeted"] = (out["expected_net_value"] > 0) & (out["ev_rank"] <= max_targets)
    return out


def _evaluate_mask(
    mask: np.ndarray,
    churn_probs: np.ndarray,
    y_true: Optional[np.ndarray],
    offer_cost: float,
    offer_success_rate: float,
    clv: float,
) -> Dict[str, float]:
    n_targeted = int(mask.sum())
    total_cost = n_targeted * offer_cost
    expected_saved_rev = float((churn_probs[mask] * offer_success_rate * clv).sum()) if n_targeted > 0 else 0.0
    expected_profit = expected_saved_rev - total_cost
    roi = (expected_profit / total_cost) if total_cost > 0 else 0.0

    result = {
        "targeted_count": n_targeted,
        "target_rate": float(n_targeted / max(1, len(mask))),
        "campaign_cost": float(total_cost),
        "expected_revenue_saved": expected_saved_rev,
        "expected_net_profit": expected_profit,
        "expected_roi": float(roi),
    }

    if y_true is not None:
        actual_churners_targeted = int(y_true[mask].sum()) if n_targeted > 0 else 0
        realized_saved_rev = actual_churners_targeted * offer_success_rate * clv
        result["realized_net_profit"] = float(realized_saved_rev - total_cost)
    return result


def compare_policies(
    df: pd.DataFrame,
    churn_probs: np.ndarray,
    y_true: Optional[np.ndarray] = None,
    offer_cost: float = DEFAULT_OFFER_COST,
    offer_success_rate: float = DEFAULT_OFFER_SUCCESS_RATE,
    clv: float = DEFAULT_CLV,
    budget: Optional[float] = DEFAULT_BUDGET,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compare Optimized EV policy against naive retention policies."""
    n = len(df)
    probs = np.asarray(churn_probs, dtype=float)
    yt = np.asarray(y_true, dtype=int) if y_true is not None else None
    max_targets = n if budget is None or offer_cost <= 0 else int(budget // offer_cost)

    # 1. Optimized EV Policy
    ev = compute_expected_value(probs, offer_cost, offer_success_rate, clv)
    opt_order = np.argsort(ev)[::-1]
    opt_mask = np.zeros(n, dtype=bool)
    pos_idx = [i for i in opt_order if ev[i] > 0][:max_targets]
    opt_mask[pos_idx] = True

    # 2. Target Everyone (unconstrained)
    all_mask = np.ones(n, dtype=bool)

    # 3. Target No One
    none_mask = np.zeros(n, dtype=bool)

    # 4. Random Sample (same count as optimized policy, or max_targets if opt=0)
    rng = np.random.default_rng(seed)
    rand_k = max(len(pos_idx), min(max_targets, n // 5))
    rand_mask = np.zeros(n, dtype=bool)
    if rand_k > 0:
        rand_mask[rng.choice(n, size=min(rand_k, n), replace=False)] = True

    # 5. Simple Inactivity Rule (lowest 7d usage / highest days since last log within budget)
    rule_mask = np.zeros(n, dtype=bool)
    if "secs_7d" in df.columns:
        inactivity_order = np.argsort(df["secs_7d"].values)  # ascending usage
        rule_mask[inactivity_order[:max_targets]] = True

    policies = {
        "Optimized EV Policy (Model)": opt_mask,
        "Simple Inactivity Rule": rule_mask,
        "Random Sample": rand_mask,
        "Target Everyone": all_mask,
        "Target No One": none_mask,
    }

    rows = []
    for name, mask in policies.items():
        stats = _evaluate_mask(mask, probs, yt, offer_cost, offer_success_rate, clv)
        stats["policy"] = name
        rows.append(stats)

    cols = [
        "policy",
        "targeted_count",
        "target_rate",
        "campaign_cost",
        "expected_revenue_saved",
        "expected_net_profit",
        "expected_roi",
    ]
    if yt is not None:
        cols.append("realized_net_profit")
    return pd.DataFrame(rows)[cols].sort_values("expected_net_profit", ascending=False).reset_index(drop=True)


def compute_profit_curve(
    churn_probs: np.ndarray,
    offer_cost: float = DEFAULT_OFFER_COST,
    offer_success_rate: float = DEFAULT_OFFER_SUCCESS_RATE,
    clv: float = DEFAULT_CLV,
) -> Tuple[pd.DataFrame, float]:
    """Compute profit curve across targeting thresholds and return optimal threshold."""
    probs = np.asarray(churn_probs, dtype=float)
    order = np.argsort(probs)[::-1]
    sorted_probs = probs[order]
    ev_sorted = compute_expected_value(sorted_probs, offer_cost, offer_success_rate, clv)
    cum_profit = np.cumsum(ev_sorted)

    n = len(probs)
    fracs = np.arange(1, n + 1) / n
    curve_df = pd.DataFrame(
        {
            "target_fraction": fracs,
            "threshold_prob": sorted_probs,
            "cumulative_expected_profit": cum_profit,
        }
    )

    best_idx = int(np.argmax(cum_profit))
    if cum_profit[best_idx] <= 0:
        opt_threshold = 1.0
    else:
        opt_threshold = float(sorted_probs[best_idx])
    return curve_df, opt_threshold


def sensitivity_analysis(
    churn_probs: np.ndarray,
    offer_cost: float = DEFAULT_OFFER_COST,
    budget: Optional[float] = DEFAULT_BUDGET,
) -> pd.DataFrame:
    """Evaluate how optimal target rate and expected profit vary with CLV and offer success rate."""
    clv_grid = [100.0, 140.0, 180.0, 240.0, 300.0]
    success_grid = [0.15, 0.20, 0.25, 0.35, 0.45]

    n = len(churn_probs)
    max_targets = n if budget is None or offer_cost <= 0 else int(budget // offer_cost)

    rows = []
    for clv_val in clv_grid:
        for sr in success_grid:
            ev = compute_expected_value(churn_probs, offer_cost, sr, clv_val)
            pos_ev = np.sort(ev[ev > 0])[::-1][:max_targets]
            rows.append(
                {
                    "clv": clv_val,
                    "offer_success_rate": sr,
                    "optimal_targets": int(len(pos_ev)),
                    "optimal_target_rate": float(len(pos_ev) / max(1, n)),
                    "expected_net_profit": float(pos_ev.sum()),
                }
            )
    return pd.DataFrame(rows)


def plot_profit_curve(
    curve_df: pd.DataFrame,
    opt_threshold: float,
    out_path: Path = FIGURES_DIR / "profit_curve.png",
) -> None:
    """Save profit curve figure showing peak expected net profit."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(
        curve_df["target_fraction"] * 100,
        curve_df["cumulative_expected_profit"],
        color="#16a34a",
        linewidth=2,
        label="Expected Net Profit ($)",
    )
    best_row = curve_df.loc[curve_df["cumulative_expected_profit"].idxmax()]
    ax.axvline(best_row["target_fraction"] * 100, color="#dc2626", linestyle="--", label=f"Optimal Cutoff (p >= {opt_threshold:.2f})")
    ax.scatter(
        [best_row["target_fraction"] * 100],
        [best_row["cumulative_expected_profit"]],
        color="#dc2626",
        zorder=5,
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xlabel("% of Customers Targeted (Ranked by Expected Value)")
    ax.set_ylabel("Cumulative Expected Net Profit ($)")
    ax.set_title("Retention Campaign Profit Curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_policy_comparison(
    policy_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "policy_comparison.png",
) -> None:
    """Save bar chart comparing expected net profit across targeting policies."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ordered = policy_df.sort_values("expected_net_profit", ascending=True)
    colors = ["#16a34a" if v > 0 else "#dc2626" for v in ordered["expected_net_profit"]]
    ax.barh(ordered["policy"], ordered["expected_net_profit"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Expected Net Profit ($)")
    ax.set_title("Retention Policy Comparison (Expected Net Profit)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
