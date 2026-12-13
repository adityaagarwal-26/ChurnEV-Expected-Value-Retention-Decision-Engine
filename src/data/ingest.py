"""Reproducible data ingestion for multi-table subscription churn data.

Supports loading raw KKBox-schema CSV/Parquet files from ``data/raw/`` or
generating a realistic, deterministic multi-table behavioral dataset when
external files are not present.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import (
    RAW_DATA_DIR,
    RANDOM_SEED,
    SNAPSHOT_DATES,
    ensure_directories,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def generate_synthetic_subscription_data(
    n_customers: int = 3000,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate realistic multi-table subscription data matching KKBox schema.

    Tables:
        - members: static customer demographics and registration date
        - transactions: subscription renewals, plan changes, and cancellations
        - user_logs: daily usage logs (listening seconds and track completions)
        - snapshots: (msno, snapshot_date, is_churn) 30-day forward labels
    """
    rng = np.random.default_rng(seed)
    snapshot_dts = [pd.Timestamp(d) for d in SNAPSHOT_DATES]
    min_snapshot = min(snapshot_dts)
    max_snapshot = max(snapshot_dts)

    # 1. Members table
    msnos = [f"cust_{i:05d}" for i in range(n_customers)]
    reg_offsets = rng.integers(30, 1100, size=n_customers)
    reg_dates = [min_snapshot - pd.Timedelta(days=int(d)) for d in reg_offsets]

    members = pd.DataFrame(
        {
            "msno": msnos,
            "city": rng.choice([1, 4, 5, 6, 13, 14, 15, 22], size=n_customers, p=[0.25, 0.12, 0.15, 0.10, 0.15, 0.08, 0.08, 0.07]),
            "bd": np.clip(rng.normal(29, 8, size=n_customers).astype(int), 16, 68),
            "gender": rng.choice(["male", "female", "unknown"], size=n_customers, p=[0.44, 0.42, 0.14]),
            "registered_via": rng.choice([3, 4, 7, 9], size=n_customers, p=[0.20, 0.25, 0.35, 0.20]),
            "registration_init_time": pd.to_datetime(reg_dates),
        }
    )

    # Latent customer traits
    latent_loyalty = rng.normal(0.0, 1.0, size=n_customers)
    base_engagement = np.exp(rng.normal(7.2, 0.7, size=n_customers))  # daily secs baseline
    pref_plan = rng.choice([30, 90, 180, 365], size=n_customers, p=[0.68, 0.16, 0.08, 0.08])
    pref_pay_method = rng.choice([36, 38, 39, 40, 41], size=n_customers, p=[0.12, 0.15, 0.18, 0.20, 0.35])
    base_auto_renew = (latent_loyalty + rng.normal(0.4, 0.6, size=n_customers)) > 0

    plan_prices = {30: 14.99, 90: 39.99, 180: 74.99, 365: 139.99}

    # 2. Transactions table (from 120 days before first snapshot through max_snapshot)
    history_start = min_snapshot - pd.Timedelta(days=120)
    tx_rows = []
    for idx in range(n_customers):
        msno = msnos[idx]
        plan_days = int(pref_plan[idx])
        price = plan_prices[plan_days]
        cur_date = max(
            pd.Timestamp(reg_dates[idx]),
            history_start + pd.Timedelta(days=int(rng.integers(0, min(plan_days, 35)))),
        )
        auto_renew = int(base_auto_renew[idx])
        pm = int(pref_pay_method[idx])

        while cur_date <= max_snapshot:
            discount = rng.choice([0.0, 0.0, 0.0, 0.10, 0.20, 0.50], p=[0.55, 0.10, 0.10, 0.12, 0.08, 0.05])
            paid = round(price * (1.0 - discount), 2)
            # Small chance of cancellation event
            is_cancel = int(rng.random() < (0.04 if latent_loyalty[idx] > 0 else 0.14))
            if is_cancel:
                auto_renew = 0
                expire_date = cur_date + pd.Timedelta(days=int(rng.integers(3, 20)))
            else:
                expire_date = cur_date + pd.Timedelta(days=plan_days)

            tx_rows.append(
                (
                    msno,
                    pm,
                    plan_days,
                    price,
                    paid,
                    auto_renew,
                    cur_date,
                    expire_date,
                    is_cancel,
                )
            )
            if is_cancel and rng.random() < 0.65:
                # Churned after cancel or delayed re-subscribe
                cur_date = cur_date + pd.Timedelta(days=int(rng.integers(45, 95)))
            else:
                jitter = int(rng.integers(-2, 5)) if not auto_renew else 0
                cur_date = cur_date + pd.Timedelta(days=max(15, plan_days + jitter))
                # Occasional auto-renew toggle
                if rng.random() < 0.08:
                    auto_renew = 1 - auto_renew

    transactions = pd.DataFrame(
        tx_rows,
        columns=[
            "msno",
            "payment_method_id",
            "payment_plan_days",
            "plan_list_price",
            "actual_amount_paid",
            "is_auto_renew",
            "transaction_date",
            "membership_expire_date",
            "is_cancel",
        ],
    )

    # 3. User logs table (weekly-sampled daily logs for speed & realistic sparsity)
    # Generate dense 90-day windows before each snapshot by sampling active days
    all_days = pd.date_range(history_start, max_snapshot, freq="D")
    n_days = len(all_days)
    log_rows = []

    # Pre-compute customer-level churn-prone trajectory
    decay_start_offset = rng.integers(0, n_days, size=n_customers)
    has_decay = latent_loyalty < -0.2

    for idx in range(n_customers):
        msno = msnos[idx]
        # Activity probability per day
        p_active = np.clip(0.35 + 0.18 * latent_loyalty[idx], 0.08, 0.88)
        active_mask = rng.random(n_days) < p_active

        if has_decay[idx]:
            # Engagement drops sharply after decay_start_offset
            decay_mask = np.arange(n_days) >= decay_start_offset[idx]
            drop_mask = rng.random(n_days) < 0.65
            active_mask = active_mask & ~(decay_mask & drop_mask)

        active_indices = np.where(active_mask)[0]
        if len(active_indices) == 0:
            active_indices = np.array([0])

        secs_arr = np.clip(
            base_engagement[idx] * rng.lognormal(0.0, 0.45, size=len(active_indices)),
            60.0,
            28800.0,
        )
        if has_decay[idx]:
            after_decay = active_indices >= decay_start_offset[idx]
            secs_arr[after_decay] *= 0.35

        total_tracks = np.maximum(1, (secs_arr / 210.0).astype(int))
        comp_rate = np.clip(0.55 + 0.12 * latent_loyalty[idx] + rng.normal(0, 0.1, len(active_indices)), 0.15, 0.95)
        n100 = np.maximum(0, (total_tracks * comp_rate).astype(int))
        rem = np.maximum(0, total_tracks - n100)
        n25 = (rem * 0.45).astype(int)
        n50 = (rem * 0.25).astype(int)
        n75 = (rem * 0.15).astype(int)
        n985 = np.maximum(0, rem - n25 - n50 - n75)
        nunq = np.maximum(1, (total_tracks * rng.uniform(0.6, 0.95, len(active_indices))).astype(int))

        for k, day_i in enumerate(active_indices):
            log_rows.append(
                (
                    msno,
                    all_days[day_i],
                    int(n25[k]),
                    int(n50[k]),
                    int(n75[k]),
                    int(n985[k]),
                    int(n100[k]),
                    int(nunq[k]),
                    round(float(secs_arr[k]), 1),
                )
            )

    user_logs = pd.DataFrame(
        log_rows,
        columns=[
            "msno",
            "date",
            "num_25",
            "num_50",
            "num_75",
            "num_985",
            "num_100",
            "num_unq",
            "total_secs",
        ],
    )

    # 4. Snapshots & 30-day forward churn label
    # Pre-index transactions & logs by msno for fast label generation
    tx_by_msno = {k: g.sort_values("transaction_date") for k, g in transactions.groupby("msno")}
    logs_by_msno = {k: g.sort_values("date") for k, g in user_logs.groupby("msno")}

    snap_rows = []
    for s_idx, snap_dt in enumerate(snapshot_dts):
        # Slight temporal drift across snapshots
        drift = 0.05 * s_idx
        for idx, msno in enumerate(msnos):
            reg_dt = pd.Timestamp(reg_dates[idx])
            if reg_dt > snap_dt - pd.Timedelta(days=14):
                continue

            tx_cust = tx_by_msno.get(msno)
            if tx_cust is None:
                continue
            tx_past = tx_cust[tx_cust["transaction_date"] <= snap_dt]
            if tx_past.empty:
                continue

            last_tx = tx_past.iloc[-1]
            # Active at snapshot if membership expires after snap_dt - 15 days
            if pd.Timestamp(last_tx["membership_expire_date"]) < snap_dt - pd.Timedelta(days=15):
                continue

            tenure_days = (snap_dt - reg_dt).days
            days_to_expire = (pd.Timestamp(last_tx["membership_expire_date"]) - snap_dt).days
            last_auto = int(last_tx["is_auto_renew"])
            last_cancel = int(last_tx["is_cancel"])

            logs_cust = logs_by_msno.get(msno)
            if logs_cust is not None:
                logs_past = logs_cust[logs_cust["date"] <= snap_dt]
                secs_7d = logs_past[logs_past["date"] > snap_dt - pd.Timedelta(days=7)]["total_secs"].sum()
                secs_30d = logs_past[logs_past["date"] > snap_dt - pd.Timedelta(days=30)]["total_secs"].sum()
            else:
                secs_7d, secs_30d = 0.0, 0.0

            usage_ratio = (secs_7d / 7.0) / (secs_30d / 30.0 + 10.0)

            # Structural churn log-odds grounded in observable behavioral drivers
            logit = (
                -1.85
                + drift
                + 1.35 * (1 - last_auto)
                + 1.55 * last_cancel
                + 0.70 * float(days_to_expire <= 10)
                + 0.55 * float(tenure_days < 120)
                - 0.85 * np.tanh(usage_ratio)
                - 0.45 * np.log1p(secs_30d / 3600.0)
                - 0.35 * latent_loyalty[idx]
            )
            p_churn = float(_sigmoid(np.array([logit]))[0])
            is_churn = int(rng.random() < p_churn)
            snap_rows.append((msno, snap_dt, is_churn))

    snapshots = pd.DataFrame(snap_rows, columns=["msno", "snapshot_date", "is_churn"])
    return members, transactions, user_logs, snapshots


def load_or_generate_raw_data(
    raw_dir: Path = RAW_DATA_DIR,
    n_customers: int = 3000,
    force_regenerate: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw tables from ``raw_dir`` if present, else generate and persist them."""
    ensure_directories()
    files = {
        "members": raw_dir / "members.parquet",
        "transactions": raw_dir / "transactions.parquet",
        "user_logs": raw_dir / "user_logs.parquet",
        "snapshots": raw_dir / "snapshots.parquet",
    }

    if not force_regenerate and all(p.exists() for p in files.values()):
        return (
            pd.read_parquet(files["members"]),
            pd.read_parquet(files["transactions"]),
            pd.read_parquet(files["user_logs"]),
            pd.read_parquet(files["snapshots"]),
        )

    members, transactions, user_logs, snapshots = generate_synthetic_subscription_data(
        n_customers=n_customers,
        seed=RANDOM_SEED,
    )
    members.to_parquet(files["members"], index=False)
    transactions.to_parquet(files["transactions"], index=False)
    user_logs.to_parquet(files["user_logs"], index=False)
    snapshots.to_parquet(files["snapshots"], index=False)
    return members, transactions, user_logs, snapshots


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest or generate raw churn datasets.")
    parser.add_argument("--n-customers", type=int, default=3000)
    parser.add_argument("--force", action="store_true", help="Force regeneration of raw data.")
    args = parser.parse_args()

    members, transactions, user_logs, snapshots = load_or_generate_raw_data(
        n_customers=args.n_customers,
        force_regenerate=args.force,
    )
    print(
        f"Ingested: members={len(members):,}, transactions={len(transactions):,}, "
        f"user_logs={len(user_logs):,}, snapshots={len(snapshots):,} "
        f"(churn_rate={snapshots['is_churn'].mean():.2%})"
    )


if __name__ == "__main__":
    main()
