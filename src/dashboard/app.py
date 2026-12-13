"""Streamlit interactive dashboard for Churn Prediction & Business-Impact Framing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run src/dashboard/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.business.policy import (
    compare_policies,
    compute_profit_curve,
    select_target_cohort,
    sensitivity_analysis,
)
from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_BUDGET,
    DEFAULT_CLV,
    DEFAULT_OFFER_COST,
    DEFAULT_OFFER_SUCCESS_RATE,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    PROCESSED_DATA_DIR,
)
from src.models.explain import create_explainer, explain_rows, format_reasons_text

st.set_page_config(
    page_title="Churn Prediction & Retention Impact",
    page_icon="📉",
    layout="wide",
)


@st.cache_resource
def load_model():
    model_path = ARTIFACTS_DIR / "model.joblib"
    if not model_path.exists():
        return None, None
    mdl = joblib.load(model_path)
    explainer = create_explainer(mdl.base_model)
    return mdl, explainer


@st.cache_data
def load_default_cohort():
    path = PROCESSED_DATA_DIR / "test_scored.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def main() -> None:
    st.title("Customer Churn Prediction & Retention Decision Engine")
    st.caption(
        "Translating calibrated churn probabilities into a dollar-denominated retention policy: "
        "`EV = P(churn) * P(offer_works) * CLV - offer_cost`"
    )

    model, explainer = load_model()
    default_df = load_default_cohort()

    if model is None or default_df is None:
        st.error(
            "Trained model or scored test cohort not found. Please run `python -m src.pipeline` (or `make train`) first."
        )
        return

    # Sidebar: Cohort & Business Parameters
    st.sidebar.header("1. Cohort Selection")
    uploaded = st.sidebar.file_uploader("Upload customer cohort CSV (optional)", type=["csv"])

    if uploaded is not None:
        cohort_df = pd.read_csv(uploaded)
        missing_cols = [c for c in FEATURE_COLUMNS if c not in cohort_df.columns]
        if missing_cols:
            st.error(f"Uploaded CSV is missing required feature columns: {missing_cols}")
            return
        cohort_df = cohort_df.copy()
        cohort_df["churn_prob"] = model.predict_proba(cohort_df[FEATURE_COLUMNS])[:, 1]
        if "msno" not in cohort_df.columns:
            cohort_df["msno"] = [f"uploaded_{i:04d}" for i in range(len(cohort_df))]
        if "top_reasons" not in cohort_df.columns:
            sample_cap = min(len(cohort_df), 300)
            reasons = explain_rows(explainer, cohort_df[FEATURE_COLUMNS].iloc[:sample_cap], top_k=3)
            cohort_df["top_reasons"] = ""
            cohort_df.loc[: sample_cap - 1, "top_reasons"] = [format_reasons_text(r) for r in reasons]
    else:
        cohort_df = default_df.copy()

    st.sidebar.header("2. Business Parameters")
    offer_cost = st.sidebar.slider("Offer Cost ($)", min_value=5.0, max_value=50.0, value=float(DEFAULT_OFFER_COST), step=1.0)
    offer_success_rate = st.sidebar.slider("Offer Success Rate (%)", min_value=5, max_value=60, value=int(DEFAULT_OFFER_SUCCESS_RATE * 100), step=5) / 100.0
    clv = st.sidebar.slider("Customer Lifetime Value ($)", min_value=50.0, max_value=500.0, value=float(DEFAULT_CLV), step=10.0)
    budget = st.sidebar.slider("Campaign Budget ($)", min_value=500.0, max_value=25000.0, value=float(DEFAULT_BUDGET), step=500.0)

    # Recompute targeting policy dynamically
    ranked_df = select_target_cohort(
        cohort_df,
        cohort_df["churn_prob"].values,
        offer_cost=offer_cost,
        offer_success_rate=offer_success_rate,
        clv=clv,
        budget=budget,
    )
    y_true = cohort_df["is_churn"].values if "is_churn" in cohort_df.columns else None
    policy_df = compare_policies(
        cohort_df,
        cohort_df["churn_prob"].values,
        y_true=y_true,
        offer_cost=offer_cost,
        offer_success_rate=offer_success_rate,
        clv=clv,
        budget=budget,
    )
    curve_df, opt_threshold = compute_profit_curve(
        cohort_df["churn_prob"].values,
        offer_cost=offer_cost,
        offer_success_rate=offer_success_rate,
        clv=clv,
    )

    opt_row = policy_df[policy_df["policy"] == "Optimized EV Policy (Model)"].iloc[0]

    # KPI Row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers Targeted", f"{int(opt_row['targeted_count']):,} / {len(ranked_df):,}")
    c2.metric("Projected Net Profit", f"${opt_row['expected_net_profit']:,.0f}")
    c3.metric("Campaign Cost", f"${opt_row['campaign_cost']:,.0f}")
    c4.metric("Expected ROI", f"{opt_row['expected_roi']:.1%}")

    tab1, tab2, tab3 = st.tabs(
        ["Target Cohort & Policy", "Customer SHAP Inspector", "Model Rigor & Calibration"]
    )

    with tab1:
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Policy Comparison")
            st.dataframe(
                policy_df.style.format(
                    {
                        "target_rate": "{:.1%}",
                        "campaign_cost": "${:,.0f}",
                        "expected_revenue_saved": "${:,.0f}",
                        "expected_net_profit": "${:,.0f}",
                        "expected_roi": "{:.1%}",
                        "realized_net_profit": "${:,.0f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        with col_right:
            st.subheader(f"Profit Curve (Optimal Cutoff: P(churn) >= {opt_threshold:.2f})")
            chart_df = curve_df.set_index("target_fraction")[["cumulative_expected_profit"]]
            chart_df.index = (chart_df.index * 100).round(1)
            st.line_chart(chart_df)

        st.subheader("Ranked Retention Target List")
        display_cols = [
            c
            for c in [
                "ev_rank",
                "msno",
                "churn_prob",
                "expected_net_value",
                "targeted",
                "top_reasons",
                "tenure_days",
                "last_auto_renew",
                "secs_7d",
            ]
            if c in ranked_df.columns
        ]
        st.dataframe(
            ranked_df[display_cols].head(200).style.format(
                {"churn_prob": "{:.3f}", "expected_net_value": "${:,.2f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        csv_bytes = ranked_df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Full Ranked Target List (CSV)",
            data=csv_bytes,
            file_name="retention_target_list.csv",
            mime="text/csv",
        )

    with tab2:
        st.subheader("Per-Customer Prediction & Top 3 SHAP Reasons")
        selected_msno = st.selectbox(
            "Select Customer ID",
            options=ranked_df["msno"].head(100).tolist(),
        )
        cust_row = ranked_df[ranked_df["msno"] == selected_msno].iloc[[0]]
        reasons = explain_rows(explainer, cust_row[FEATURE_COLUMNS], top_k=3)[0]

        prob = float(cust_row["churn_prob"].iloc[0])
        ev = float(cust_row["expected_net_value"].iloc[0])
        action = "SEND RETENTION OFFER" if bool(cust_row["targeted"].iloc[0]) else "NO OFFER"

        m1, m2, m3 = st.columns(3)
        m1.metric("Calibrated P(churn)", f"{prob:.1%}")
        m2.metric("Expected Net Value", f"${ev:,.2f}")
        m3.metric("Recommended Action", action)

        st.markdown("**Top 3 Drivers (SHAP):**")
        st.dataframe(pd.DataFrame(reasons), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Time-Based Validation & Model Comparison")
        comp_path = ARTIFACTS_DIR / "model_comparison.csv"
        if comp_path.exists():
            st.dataframe(pd.read_csv(comp_path), use_container_width=True, hide_index=True)

        fig_cols = st.columns(2)
        if (FIGURES_DIR / "calibration_curve.png").exists():
            fig_cols[0].image(str(FIGURES_DIR / "calibration_curve.png"), caption="Probability Calibration")
        if (FIGURES_DIR / "pr_curves.png").exists():
            fig_cols[1].image(str(FIGURES_DIR / "pr_curves.png"), caption="Precision-Recall Curves")

        fig_cols2 = st.columns(2)
        if (FIGURES_DIR / "lift_gain.png").exists():
            fig_cols2[0].image(str(FIGURES_DIR / "lift_gain.png"), caption="Lift & Gain Charts")
        if (FIGURES_DIR / "shap_summary.png").exists():
            fig_cols2[1].image(str(FIGURES_DIR / "shap_summary.png"), caption="Global SHAP Importance")

        seg_path = ARTIFACTS_DIR / "segment_analysis.csv"
        if seg_path.exists():
            st.subheader("Segment Error Analysis")
            st.dataframe(pd.read_csv(seg_path), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
