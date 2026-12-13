"""End-to-end reproducible training, evaluation, explanation, and reporting pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.business.policy import (
    compare_policies,
    compute_profit_curve,
    plot_policy_comparison,
    plot_profit_curve,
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
    REPORTS_DIR,
    ensure_directories,
)
from src.data.ingest import load_or_generate_raw_data
from src.features.build_features import build_feature_matrix
from src.models.explain import (
    create_explainer,
    explain_rows,
    format_reasons_text,
    generate_global_explanations,
)
from src.models.train import train_and_evaluate


def _df_to_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without requiring tabulate."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, (float,)):
                cells.append(format(val, floatfmt))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_evaluation_report(
    train_results: dict,
    policy_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    opt_threshold: float,
    out_path: Path = REPORTS_DIR / "evaluation_report.md",
) -> None:
    comp = train_results["comparison_df"]
    seg = train_results["segment_df"]

    comp_md = _df_to_markdown(
        comp[
            [
                "model",
                "pr_auc",
                "pr_auc_ci_low",
                "pr_auc_ci_high",
                "roc_auc",
                "brier_score",
                "precision_at_20pct",
                "recall_at_20pct",
            ]
        ],
        floatfmt=".4f",
    )

    seg_md = _df_to_markdown(seg, floatfmt=".4f")
    pol_md = _df_to_markdown(policy_df, floatfmt=".2f")
    sens_pivot = sensitivity_df.pivot(
        index="offer_success_rate", columns="clv", values="expected_net_profit"
    ).reset_index()
    sens_pivot["offer_success_rate"] = sens_pivot["offer_success_rate"].map(lambda v: f"{v:.0%}")
    sens_md = _df_to_markdown(sens_pivot, floatfmt=".0f")
    top_feats_md = _df_to_markdown(imp_df.head(10)[["label", "mean_abs_shap"]], floatfmt=".4f")

    report = f"""# Churn Prediction & Business Impact Evaluation Report

## 1. Model Comparison (Time-Based Test Snapshot)
Models were trained on earlier snapshots, calibrated/validated on the intermediate snapshot, and evaluated strictly on the held-out future snapshot.

{comp_md}

- **Calibration Impact:** Brier score moved from `{train_results["brier_raw"]:.4f}` (uncalibrated) to `{train_results["brier_calibrated"]:.4f}` using `{train_results["calibration_method"]}` calibration.

## 2. Segment Error Analysis
{seg_md}

## 3. Global Explainability (Top 10 SHAP Drivers)
{top_feats_md}

## 4. Business Impact Policy Comparison
Default parameters: Offer Cost = `${DEFAULT_OFFER_COST:.2f}`, Offer Success Rate = `{DEFAULT_OFFER_SUCCESS_RATE:.0%}`, CLV = `${DEFAULT_CLV:.2f}`, Budget = `${DEFAULT_BUDGET:,.0f}`.
Optimal probability cutoff (unconstrained EV > 0): `P(churn) >= {opt_threshold:.3f}`.

{pol_md}

## 5. Sensitivity Analysis: Expected Net Profit ($) by Offer Success Rate vs. CLV
{sens_md}

## 6. Generated Figures
- `reports/figures/pr_curves.png`
- `reports/figures/calibration_curve.png`
- `reports/figures/lift_gain.png`
- `reports/figures/shap_summary.png`
- `reports/figures/profit_curve.png`
- `reports/figures/policy_comparison.png`
"""
    out_path.write_text(report, encoding="utf-8")


def run_pipeline(n_customers: int = 3000, n_optuna_trials: int = 15) -> None:
    """Execute the full end-to-end pipeline."""
    ensure_directories()

    print("[1/5] Ingesting raw tables...")
    members, transactions, user_logs, snapshots = load_or_generate_raw_data(
        n_customers=n_customers
    )

    print("[2/5] Building leakage-free snapshot feature matrix...")
    feature_df = build_feature_matrix(members, transactions, user_logs, snapshots)
    feature_df.to_parquet(PROCESSED_DATA_DIR / "features.parquet", index=False)

    print("[3/5] Training, tuning, calibrating, and evaluating models...")
    train_results = train_and_evaluate(feature_df, n_optuna_trials=n_optuna_trials)
    calibrated_model = train_results["calibrated_model"]
    test_scored = train_results["test_scored"]

    print("[4/5] Generating SHAP global & per-customer explanations...")
    sample_n = min(600, len(test_scored))
    X_sample = test_scored[FEATURE_COLUMNS].iloc[:sample_n]
    imp_df = generate_global_explanations(calibrated_model.base_model, X_sample)

    explainer = create_explainer(calibrated_model.base_model)
    reasons_list = explain_rows(explainer, test_scored[FEATURE_COLUMNS], top_k=3)
    test_scored["top_reasons"] = [format_reasons_text(r) for r in reasons_list]

    print("[5/5] Computing business impact policies, profit curve, and report...")
    target_df = select_target_cohort(
        test_scored,
        test_scored["churn_prob"].values,
        offer_cost=DEFAULT_OFFER_COST,
        offer_success_rate=DEFAULT_OFFER_SUCCESS_RATE,
        clv=DEFAULT_CLV,
        budget=DEFAULT_BUDGET,
    )
    target_df.to_parquet(PROCESSED_DATA_DIR / "test_scored.parquet", index=False)

    policy_df = compare_policies(
        test_scored,
        test_scored["churn_prob"].values,
        y_true=test_scored["is_churn"].values,
    )
    policy_df.to_csv(ARTIFACTS_DIR / "policy_comparison.csv", index=False)

    curve_df, opt_threshold = compute_profit_curve(test_scored["churn_prob"].values)
    plot_profit_curve(curve_df, opt_threshold, FIGURES_DIR / "profit_curve.png")
    plot_policy_comparison(policy_df, FIGURES_DIR / "policy_comparison.png")

    sens_df = sensitivity_analysis(test_scored["churn_prob"].values)
    sens_df.to_csv(ARTIFACTS_DIR / "sensitivity_analysis.csv", index=False)

    summary_meta = {
        "n_rows_total": int(len(feature_df)),
        "n_test_rows": int(len(test_scored)),
        "test_churn_rate": float(test_scored["is_churn"].mean()),
        "calibration_method": train_results["calibration_method"],
        "brier_raw": train_results["brier_raw"],
        "brier_calibrated": train_results["brier_calibrated"],
        "optimal_prob_threshold": opt_threshold,
    }
    (ARTIFACTS_DIR / "run_summary.json").write_text(
        json.dumps(summary_meta, indent=2), encoding="utf-8"
    )

    _write_evaluation_report(
        train_results=train_results,
        policy_df=policy_df,
        sensitivity_df=sens_df,
        imp_df=imp_df,
        opt_threshold=opt_threshold,
    )
    print("Pipeline complete! Report written to reports/evaluation_report.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end churn prediction pipeline.")
    parser.add_argument("--n-customers", type=int, default=3000)
    parser.add_argument("--trials", type=int, default=15)
    args = parser.parse_args()
    run_pipeline(n_customers=args.n_customers, n_optuna_trials=args.trials)


if __name__ == "__main__":
    main()
