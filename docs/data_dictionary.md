# Data Dictionary

The dataset follows the multi-table **KKBox Subscription Churn** schema (with an automatic realistic synthetic generator fallback when raw Kaggle CSVs are not present in `data/raw/`, plus optional IBM Telco adapter support).

## Raw Tables

### 1. `members`
| Column | Type | Description |
|---|---|---|
| `msno` | string | Unique customer identifier |
| `city` | int | City code |
| `bd` | int | Customer age (cleaned to valid range) |
| `gender` | string | `male`, `female`, or `unknown` |
| `registered_via` | int | Registration channel ID |
| `registration_init_time` | date | Account registration date (used for tenure) |

### 2. `transactions`
| Column | Type | Description |
|---|---|---|
| `msno` | string | Customer identifier |
| `payment_method_id` | int | Payment method code |
| `payment_plan_days` | int | Length of membership plan in days (e.g., 30, 90, 180, 365) |
| `plan_list_price` | float | Listed price of the plan (USD) |
| `actual_amount_paid` | float | Actual amount paid after discounts (USD) |
| `is_auto_renew` | int (0/1) | Whether auto-renewal is enabled |
| `transaction_date` | date | Date of transaction |
| `membership_expire_date` | date | Membership expiration date |
| `is_cancel` | int (0/1) | Whether the transaction is a cancellation event |

### 3. `user_logs`
| Column | Type | Description |
|---|---|---|
| `msno` | string | Customer identifier |
| `date` | date | Usage log date |
| `num_25` | int | Tracks played < 25% |
| `num_50` | int | Tracks played 25%–50% |
| `num_75` | int | Tracks played 50%–75% |
| `num_985` | int | Tracks played 75%–98.5% |
| `num_100` | int | Tracks played >= 98.5% (completed) |
| `num_unq` | int | Unique tracks played |
| `total_secs` | float | Total listening seconds on `date` |

### 4. `snapshots` (Labels)
| Column | Type | Description |
|---|---|---|
| `msno` | string | Customer identifier |
| `snapshot_date` | date | Observation cutoff date $T_s$ |
| `is_churn` | int (0/1) | 1 if customer churns within $(T_s, T_s + 30\text{ days}]$, else 0 |

---

## Engineered Snapshot Features (All strictly $\le T_s$)

| Feature | Family | Description |
|---|---|---|
| `tenure_days` | Tenure | Days since `registration_init_time` at $T_s$ |
| `city`, `bd`, `registered_via`, `gender_encoded` | Demographics | Member profile attributes |
| `recency_tx_days` | RFM | Days since last transaction at $T_s$ |
| `tx_count_90d` | RFM | Number of transactions in $(T_s - 90, T_s]$ |
| `monetary_total_90d` | RFM | Total `actual_amount_paid` in $(T_s - 90, T_s]$ |
| `monetary_avg_tx` | RFM | Average `actual_amount_paid` per transaction up to $T_s$ |
| `last_plan_days` | Plan & Payment | `payment_plan_days` of most recent transaction $\le T_s$ |
| `last_auto_renew` | Plan & Payment | `is_auto_renew` flag of most recent transaction $\le T_s$ |
| `auto_renew_rate` | Plan & Payment | Share of transactions with `is_auto_renew == 1` up to $T_s$ |
| `last_discount_ratio` | Plan & Payment | `(plan_list_price - actual_amount_paid) / max(plan_list_price, 1)` |
| `days_to_expire` | Plan & Payment | `membership_expire_date - T_s` from latest transaction $\le T_s$ |
| `payment_method_id` | Plan & Payment | Most recent payment method ID $\le T_s$ |
| `cancel_count_90d` | Cancellation | Count of `is_cancel == 1` transactions in $(T_s - 90, T_s]$ |
| `last_is_cancel` | Cancellation | Whether most recent transaction $\le T_s$ was a cancellation |
| `active_days_7d`, `active_days_30d`, `active_days_90d` | Usage Trends | Active usage days in last 7 / 30 / 90 days $\le T_s$ |
| `secs_7d`, `secs_30d`, `secs_90d` | Usage Trends | Total listening seconds in last 7 / 30 / 90 days $\le T_s$ |
| `tracks_completed_30d` | Usage Trends | Sum of `num_100` in last 30 days $\le T_s$ |
| `completion_rate_30d` | Usage Trends | `num_100 / total_tracks` in last 30 days $\le T_s$ |
| `usage_ratio_7d_30d` | Usage Trends | `(secs_7d / 7) / (secs_30d / 30 + 1)` — short-term engagement trend |
| `usage_ratio_30d_90d` | Usage Trends | `(secs_30d / 30) / (secs_90d / 90 + 1)` — medium-term engagement trend |
| `days_since_last_log` | Usage Trends | Days between $T_s$ and most recent usage log $\le T_s$ |
| `max_feature_timestamp` | Leakage Guard | Audit column recording max timestamp used (must be $\le T_s$) |
