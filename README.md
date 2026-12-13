# Customer Churn Prediction with Business-Impact Framing

An end-to-end customer churn prediction and retention decisioning system built to answer the question interviewers actually ask:

> **"What decision would this model change, and how much is it worth?"**

Instead of stopping at a churn probability score, this system predicts **30-day churn risk** from leakage-free behavioral snapshots, calibrates probabilities for expected-value math, explains **why** each customer is at risk using **SHAP**, and recommends **who to target with a retention offer** under a budget constraint.

---

## Key Results (Held-Out Future Test Snapshot, `n = 2,785`)

| Metric / Policy | Result |
|---|---|
| **Best Model** | LightGBM (Optuna-tuned + Platt Calibration) |
| **PR-AUC (95% Bootstrap CI)** | **0.6147** `[0.5741, 0.6510]` (vs. `0.2348` majority baseline, `0.6066` logistic baseline) |
| **ROC-AUC** | **0.8204** |
| **Brier Score** | **0.1319** (improved from `0.1322` uncalibrated; vs. `0.1741` class-weighted) |
| **Optimized EV Policy Net Profit** | **\$5,421** expected (**\$5,610** realized, **90% ROI** on \$6,000 budget) |
| **vs. Simple Inactivity Rule** | **\$2,613** expected (**\$2,820** realized, 44% ROI) — **+107% profit lift** |
| **vs. Target Everyone** | **-\$13,530** expected net loss |

Full evaluation metrics, segment error analysis, sensitivity analysis, and plots are generated in [reports/evaluation_report.md](reports/evaluation_report.md).

---

## Architecture & Pipeline

1. **Snapshot-Based Data & Feature Pipeline** (`src/data/ingest.py`, `src/features/build_features.py`)
   - Multi-table subscription schema (`members`, `transactions`, `user_logs`, `snapshots`) matching the KKBox churn structure, with a deterministic synthetic generator fallback so the entire pipeline runs out-of-the-box.
   - **Strict Leakage Guard:** All RFM, 7/30/90-day usage trends, plan/auto-renew, and cancellation features at snapshot $T_s$ use only records with timestamps $\le T_s$, enforced by `max_feature_timestamp <= snapshot_date` assertions.
2. **Time-Aware Modeling & Calibration** (`src/models/train.py`, `src/models/evaluate.py`)
   - Strict temporal split: train on earlier snapshots (`2025-07` to `2025-09`), validate/calibrate on `2025-10`, test on `2025-11`.
   - Compares Majority Class, Regularized Logistic Regression, Random Forest, XGBoost, Optuna-tuned LightGBM, class-weighted LightGBM, and oversampled LightGBM.
   - Post-hoc probability calibration (Platt vs. Isotonic) with reliability curves, lift/gain charts, and segment error analysis.
3. **SHAP Explainability** (`src/models/explain.py`)
   - Global feature importance (`mean(|SHAP|)`) and per-customer **top 3 drivers** surfaced in both the API and dashboard.
4. **Business-Impact Decision Layer** (`src/business/policy.py`)
   - Expected Net Value per customer:
     $$\text{EV}_i = \hat{p}_{\text{churn}, i} \cdot P(\text{offer works}) \cdot \text{CLV} - \text{offer cost}$$
   - Ranks customers by $\text{EV}_i > 0$ within a campaign budget and benchmarks against naive policies (Target Everyone, Target No One, Random Sample, Simple Inactivity Rule) plus CLV/success-rate sensitivity analysis.
5. **Serving API & Interactive Dashboard** (`src/api/app.py`, `src/dashboard/app.py`)
   - **FastAPI** `/predict` endpoint returning calibrated `churn_probability`, `expected_net_value`, `recommended_action`, and `top_reasons`.
   - **Streamlit** dashboard with interactive sliders for offer cost, offer success rate, CLV, and budget, CSV cohort upload, ranked target list export, and per-customer SHAP inspector.

---

## Quickstart (One-Command Reproduction)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (ingest -> features -> train/calibrate -> SHAP -> business report)
python -m src.pipeline
# Or with Make:
make train

# 3. Run the test suite (leakage assertions, business policy math, FastAPI endpoints)
pytest -v

# 4. Launch the interactive Streamlit dashboard
streamlit run src/dashboard/app.py

# 5. Launch the FastAPI serving endpoint
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

### Docker
```bash
docker compose up --build
```
- FastAPI docs: `http://localhost:8000/docs`
- Streamlit dashboard: `http://localhost:8501`

---

## 2-Minute Demo Walkthrough
1. Open the **Streamlit dashboard** (`http://localhost:8501`).
2. In the sidebar, adjust **Offer Cost (\$15)**, **Offer Success Rate (25%)**, **CLV (\$180)**, and **Budget (\$6,000)** to watch the **Target Count**, **Projected Net Profit**, and **Optimal Cutoff** update live.
3. Inspect the **Policy Comparison** table and **Profit Curve** in Tab 1 to see why targeting by expected value beats blanket or rule-based campaigns.
4. Switch to **Customer SHAP Inspector** (Tab 2) to inspect any high-risk customer's calibrated churn probability and top 3 SHAP drivers.
5. Review **Model Rigor & Calibration** (Tab 3) for time-split PR-AUC confidence intervals, calibration curves, and segment error analysis.

---

## Limitations & Next Steps
- **Uplift vs. Propensity:** The policy assumes a uniform `offer_success_rate` across targeted customers; a natural next step is causal uplift modeling (CATE) from an A/B retention test.
- **Data Source:** Default execution uses a deterministic multi-table synthetic generator matching the KKBox schema; drop real Kaggle KKBox Parquet/CSV files into `data/raw/` to train on real-world logs at scale.
