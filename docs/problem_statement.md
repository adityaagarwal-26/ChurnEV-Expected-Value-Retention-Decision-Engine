# Problem Statement

## Business Context
Subscription businesses lose recurring revenue when customers churn silently. Most churn models stop at outputting a probability score (`P(churn)`), leaving retention teams to guess who to target and how much to spend.

**Core Question:** *"What decision would this model change, and how much is it worth?"*

## Problem Framing
- **Prediction Target:** Whether an active customer churns within a fixed **30-day horizon** after a chosen monthly **snapshot date** $T_s$.
- **Unit of Analysis:** One row per `(msno, snapshot_date)` — an active subscriber at $T_s$.
- **Time-Aware Validation:**
  - Train on earlier snapshots (e.g., `2025-07-31`, `2025-08-31`, `2025-09-30`)
  - Validate / calibrate on `2025-10-31`
  - Test on `2025-11-30`
  - **Strict Leakage Guard:** Every feature at snapshot $T_s$ uses only transactions, user logs, and membership records with timestamps $\le T_s$.

## Decision & Business Impact Layer
Given a retention offer with:
- Offer cost $C_{\text{offer}}$ (e.g., \$15 discount/perk)
- Offer success rate $p_{\text{save}} = P(\text{retained} \mid \text{targeted}, \text{would churn})$ (e.g., 25%)
- Customer Lifetime Value $\text{CLV}$ (e.g., \$180)
- Campaign budget $B$ (maximum total offer spend)

The **Expected Net Value** of targeting customer $i$ is:
$$\text{EV}_i = \hat{p}_{\text{churn}, i} \cdot p_{\text{save}} \cdot \text{CLV} - C_{\text{offer}}$$

Customers are ranked by $\text{EV}_i$ descending, and we target all customers with $\text{EV}_i > 0$ up to the budget constraint $B$.
All business parameters ($C_{\text{offer}}$, $p_{\text{save}}$, $\text{CLV}$, $B$) are exposed as interactive parameters in the dashboard and API rather than hidden constants.
