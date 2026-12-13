"""SHAP global and per-customer explainability utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import ARTIFACTS_DIR, FEATURE_COLUMNS, FIGURES_DIR


FEATURE_LABELS: Dict[str, str] = {
    "tenure_days": "Account tenure (days)",
    "city": "City code",
    "bd": "Customer age",
    "registered_via": "Registration channel",
    "gender_encoded": "Gender",
    "recency_tx_days": "Days since last transaction",
    "tx_count_90d": "Transactions (last 90d)",
    "monetary_total_90d": "Spend (last 90d, $)",
    "monetary_avg_tx": "Average transaction spend ($)",
    "last_plan_days": "Current plan length (days)",
    "last_auto_renew": "Auto-renew enabled",
    "auto_renew_rate": "Historical auto-renew rate",
    "last_discount_ratio": "Last plan discount ratio",
    "days_to_expire": "Days until membership expires",
    "payment_method_id": "Payment method ID",
    "cancel_count_90d": "Cancellations (last 90d)",
    "last_is_cancel": "Latest event was cancellation",
    "active_days_7d": "Active days (last 7d)",
    "active_days_30d": "Active days (last 30d)",
    "active_days_90d": "Active days (last 90d)",
    "secs_7d": "Listening seconds (last 7d)",
    "secs_30d": "Listening seconds (last 30d)",
    "secs_90d": "Listening seconds (last 90d)",
    "tracks_completed_30d": "Completed tracks (last 30d)",
    "completion_rate_30d": "Track completion rate (30d)",
    "usage_ratio_7d_30d": "Usage trend (7d vs 30d)",
    "usage_ratio_30d_90d": "Usage trend (30d vs 90d)",
    "days_since_last_log": "Days since last activity",
}


def create_explainer(base_model: Any) -> shap.TreeExplainer:
    """Create a SHAP TreeExplainer for a tree-based classifier."""
    return shap.TreeExplainer(base_model)


def _extract_positive_shap(shap_vals: Any) -> np.ndarray:
    """Normalize SHAP output across versions to shape (n_samples, n_features)."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])
    else:
        arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        arr = arr[:, :, 1]
    return arr


def explain_rows(
    explainer: shap.TreeExplainer,
    X: pd.DataFrame,
    top_k: int = 3,
) -> List[List[Dict[str, Any]]]:
    """Return top-k SHAP reasons per row in X."""
    X_ordered = X[FEATURE_COLUMNS]
    raw_shap = explainer.shap_values(X_ordered)
    shap_mat = _extract_positive_shap(raw_shap)

    results: List[List[Dict[str, Any]]] = []
    for i in range(len(X_ordered)):
        row_shap = shap_mat[i]
        top_idx = np.argsort(np.abs(row_shap))[::-1][:top_k]
        reasons = []
        for idx in top_idx:
            feat = FEATURE_COLUMNS[idx]
            val = float(X_ordered.iloc[i, idx])
            impact = float(row_shap[idx])
            reasons.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "value": round(val, 3),
                    "shap_impact": round(impact, 4),
                    "direction": "increases_risk" if impact > 0 else "decreases_risk",
                }
            )
        results.append(reasons)
    return results


def format_reasons_text(reasons: List[Dict[str, Any]]) -> str:
    """Format top-k SHAP reasons into a concise readable string."""
    parts = []
    for r in reasons:
        arrow = "+" if r["shap_impact"] > 0 else ""
        parts.append(f"{r['label']}={r['value']} ({arrow}{r['shap_impact']:.2f})")
    return "; ".join(parts)


def generate_global_explanations(
    base_model: Any,
    X_sample: pd.DataFrame,
    out_fig: Path = FIGURES_DIR / "shap_summary.png",
    out_csv: Path = ARTIFACTS_DIR / "global_feature_importance.csv",
) -> pd.DataFrame:
    """Compute global mean(|SHAP|) importance and save summary bar plot."""
    explainer = create_explainer(base_model)
    X_ordered = X_sample[FEATURE_COLUMNS]
    shap_mat = _extract_positive_shap(explainer.shap_values(X_ordered))

    mean_abs = np.abs(shap_mat).mean(axis=0)
    imp_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "label": [FEATURE_LABELS.get(f, f) for f in FEATURE_COLUMNS],
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_df.to_csv(out_csv, index=False)

    top_imp = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top_imp["label"], top_imp["mean_abs_shap"], color="#2563eb")
    ax.set_xlabel("Mean |SHAP value| (Impact on Churn Log-Odds)")
    ax.set_title("Global Feature Importance (Top 15 SHAP Drivers)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)

    return imp_df
