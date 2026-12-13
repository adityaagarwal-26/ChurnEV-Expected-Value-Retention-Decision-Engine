# Churn Prediction & Business Impact Evaluation Report

## 1. Model Comparison (Time-Based Test Snapshot)
Models were trained on earlier snapshots, calibrated/validated on the intermediate snapshot, and evaluated strictly on the held-out future snapshot.

| model | pr_auc | pr_auc_ci_low | pr_auc_ci_high | roc_auc | brier_score | precision_at_20pct | recall_at_20pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm_oversampled | 0.6157 | 0.5774 | 0.6526 | 0.8201 | 0.1712 | 0.6032 | 0.5138 |
| lightgbm_tuned | 0.6147 | 0.5741 | 0.6510 | 0.8204 | 0.1322 | 0.5996 | 0.5107 |
| lightgbm_calibrated (platt) | 0.6147 | 0.5741 | 0.6510 | 0.8204 | 0.1319 | 0.5996 | 0.5107 |
| lightgbm_class_weight | 0.6114 | 0.5713 | 0.6485 | 0.8197 | 0.1741 | 0.6050 | 0.5153 |
| xgboost | 0.6092 | 0.5722 | 0.6429 | 0.8168 | 0.1332 | 0.6032 | 0.5138 |
| random_forest | 0.6069 | 0.5651 | 0.6431 | 0.8155 | 0.1339 | 0.6032 | 0.5138 |
| logistic_regression | 0.6066 | 0.5651 | 0.6419 | 0.8144 | 0.1335 | 0.5943 | 0.5061 |
| majority_class | 0.2348 | 0.2192 | 0.2488 | 0.5000 | 0.2348 | 0.2208 | 0.1881 |

- **Calibration Impact:** Brier score moved from `0.1322` (uncalibrated) to `0.1319` using `platt` calibration.

## 2. Segment Error Analysis
| segment_type | segment | count | churn_rate | avg_pred_prob | roc_auc | pr_auc | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tenure_bucket | 90-365d | 569 | 0.2496 | 0.2401 | 0.8231 | 0.6436 | 0.1344 |
| tenure_bucket | 365d+ | 2216 | 0.2310 | 0.2216 | 0.8196 | 0.6063 | 0.1312 |
| plan_bucket | Long-term (180d+) | 473 | 0.1924 | 0.1793 | 0.7986 | 0.5159 | 0.1227 |
| plan_bucket | Monthly (<=30d) | 1832 | 0.2653 | 0.2494 | 0.8259 | 0.6606 | 0.1391 |
| plan_bucket | Quarterly (90d) | 480 | 0.1604 | 0.1792 | 0.7941 | 0.4226 | 0.1136 |

## 3. Global Explainability (Top 10 SHAP Drivers)
| label | mean_abs_shap |
| --- | --- |
| Auto-renew enabled | 0.5664 |
| Active days (last 90d) | 0.3020 |
| Days until membership expires | 0.2622 |
| Historical auto-renew rate | 0.2019 |
| Track completion rate (30d) | 0.1495 |
| Latest event was cancellation | 0.1461 |
| Listening seconds (last 7d) | 0.1406 |
| Listening seconds (last 30d) | 0.1030 |
| Usage trend (7d vs 30d) | 0.0751 |
| Listening seconds (last 90d) | 0.0609 |

## 4. Business Impact Policy Comparison
Default parameters: Offer Cost = `$15.00`, Offer Success Rate = `25%`, CLV = `$180.00`, Budget = `$6,000`.
Optimal probability cutoff (unconstrained EV > 0): `P(churn) >= 0.334`.

| policy | targeted_count | target_rate | campaign_cost | expected_revenue_saved | expected_net_profit | expected_roi | realized_net_profit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Optimized EV Policy (Model) | 400 | 0.14 | 6000.00 | 11421.03 | 5421.03 | 0.90 | 5610.00 |
| Simple Inactivity Rule | 400 | 0.14 | 6000.00 | 8613.47 | 2613.47 | 0.44 | 2820.00 |
| Target No One | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Random Sample | 400 | 0.14 | 6000.00 | 4092.31 | -1907.69 | -0.32 | -1545.00 |
| Target Everyone | 2785 | 1.00 | 41775.00 | 28245.02 | -13529.98 | -0.32 | -12345.00 |

## 5. Sensitivity Analysis: Expected Net Profit ($) by Offer Success Rate vs. CLV
| offer_success_rate | 100.0 | 140.0 | 180.0 | 240.0 | 300.0 |
| --- | --- | --- | --- | --- | --- |
| 15% | 0 | 142 | 918 | 3137 | 5421 |
| 20% | 80 | 1130 | 3137 | 6182 | 9228 |
| 25% | 568 | 2883 | 5421 | 9228 | 13035 |
| 35% | 2883 | 6436 | 9989 | 15319 | 20649 |
| 45% | 5421 | 9989 | 14558 | 21410 | 28263 |

## 6. Generated Figures
- `reports/figures/pr_curves.png`
- `reports/figures/calibration_curve.png`
- `reports/figures/lift_gain.png`
- `reports/figures/shap_summary.png`
- `reports/figures/profit_curve.png`
- `reports/figures/policy_comparison.png`
