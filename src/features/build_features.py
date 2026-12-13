"""Snapshot-based feature construction for subscription churn prediction.

Every feature for a given (msno, snapshot_date) row is computed strictly from
records with timestamps <= snapshot_date. An explicit audit column
``max_feature_timestamp`` is emitted and verified to prevent temporal leakage.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.config import FEATURE_COLUMNS


GENDER_MAP = {"male": 1, "female": 2, "unknown": 0}


def _build_single_snapshot(
    snap_dt: pd.Timestamp,
    snap_df: pd.DataFrame,
    members: pd.DataFrame,
    transactions: pd.DataFrame,
    user_logs: pd.DataFrame,
) -> pd.DataFrame:
    """Build leakage-free features for a single snapshot date."""
    base = snap_df[["msno", "snapshot_date", "is_churn"]].copy()
    base = base.merge(members, on="msno", how="left")

    # Demographics & tenure
    base["tenure_days"] = (snap_dt - pd.to_datetime(base["registration_init_time"])).dt.days.clip(lower=0)
    base["gender_encoded"] = base["gender"].map(GENDER_MAP).fillna(0).astype(int)
    base["bd"] = base["bd"].fillna(29).clip(14, 90)
    base["city"] = base["city"].fillna(1).astype(int)
    base["registered_via"] = base["registered_via"].fillna(7).astype(int)

    # Strict temporal filter on transactions
    tx_past = transactions[transactions["transaction_date"] <= snap_dt].copy()
    tx_past = tx_past[tx_past["msno"].isin(base["msno"])]

    if not tx_past.empty:
        tx_sorted = tx_past.sort_values(["msno", "transaction_date", "membership_expire_date"])
        tx_latest = tx_sorted.groupby("msno", as_index=False).last()
        tx_latest["recency_tx_days"] = (snap_dt - tx_latest["transaction_date"]).dt.days
        tx_latest["days_to_expire"] = (tx_latest["membership_expire_date"] - snap_dt).dt.days
        tx_latest["last_discount_ratio"] = (
            (tx_latest["plan_list_price"] - tx_latest["actual_amount_paid"])
            / tx_latest["plan_list_price"].clip(lower=1.0)
        ).clip(0.0, 1.0)

        tx_all_agg = tx_sorted.groupby("msno", as_index=False).agg(
            monetary_avg_tx=("actual_amount_paid", "mean"),
            auto_renew_rate=("is_auto_renew", "mean"),
            max_tx_date=("transaction_date", "max"),
        )

        tx_90 = tx_sorted[tx_sorted["transaction_date"] > snap_dt - pd.Timedelta(days=90)]
        tx_90_agg = tx_90.groupby("msno", as_index=False).agg(
            tx_count_90d=("transaction_date", "count"),
            monetary_total_90d=("actual_amount_paid", "sum"),
            cancel_count_90d=("is_cancel", "sum"),
        )

        base = base.merge(
            tx_latest[
                [
                    "msno",
                    "recency_tx_days",
                    "days_to_expire",
                    "payment_plan_days",
                    "is_auto_renew",
                    "is_cancel",
                    "last_discount_ratio",
                    "payment_method_id",
                ]
            ].rename(
                columns={
                    "payment_plan_days": "last_plan_days",
                    "is_auto_renew": "last_auto_renew",
                    "is_cancel": "last_is_cancel",
                }
            ),
            on="msno",
            how="left",
        )
        base = base.merge(tx_all_agg, on="msno", how="left")
        base = base.merge(tx_90_agg, on="msno", how="left")
    else:
        for col in [
            "recency_tx_days",
            "days_to_expire",
            "last_plan_days",
            "last_auto_renew",
            "last_is_cancel",
            "last_discount_ratio",
            "payment_method_id",
            "monetary_avg_tx",
            "auto_renew_rate",
            "tx_count_90d",
            "monetary_total_90d",
            "cancel_count_90d",
        ]:
            base[col] = 0
        base["max_tx_date"] = pd.NaT

    # Strict temporal filter on user_logs
    logs_past = user_logs[user_logs["date"] <= snap_dt].copy()
    logs_past = logs_past[logs_past["msno"].isin(base["msno"])]

    if not logs_past.empty:
        logs_90 = logs_past[logs_past["date"] > snap_dt - pd.Timedelta(days=90)]
        logs_30 = logs_90[logs_90["date"] > snap_dt - pd.Timedelta(days=30)]
        logs_7 = logs_30[logs_30["date"] > snap_dt - pd.Timedelta(days=7)]

        agg_all = logs_past.groupby("msno", as_index=False).agg(max_log_date=("date", "max"))
        agg_90 = logs_90.groupby("msno", as_index=False).agg(
            active_days_90d=("date", "nunique"),
            secs_90d=("total_secs", "sum"),
        )
        agg_30 = logs_30.groupby("msno", as_index=False).agg(
            active_days_30d=("date", "nunique"),
            secs_30d=("total_secs", "sum"),
            tracks_completed_30d=("num_100", "sum"),
            num_25_30d=("num_25", "sum"),
            num_50_30d=("num_50", "sum"),
            num_75_30d=("num_75", "sum"),
            num_985_30d=("num_985", "sum"),
        )
        agg_7 = logs_7.groupby("msno", as_index=False).agg(
            active_days_7d=("date", "nunique"),
            secs_7d=("total_secs", "sum"),
        )

        base = base.merge(agg_all, on="msno", how="left")
        base = base.merge(agg_90, on="msno", how="left")
        base = base.merge(agg_30, on="msno", how="left")
        base = base.merge(agg_7, on="msno", how="left")

        base["days_since_last_log"] = (snap_dt - base["max_log_date"]).dt.days.fillna(999)
        total_tracks_30 = (
            base["tracks_completed_30d"].fillna(0)
            + base["num_25_30d"].fillna(0)
            + base["num_50_30d"].fillna(0)
            + base["num_75_30d"].fillna(0)
            + base["num_985_30d"].fillna(0)
        )
        base["completion_rate_30d"] = (
            base["tracks_completed_30d"].fillna(0) / total_tracks_30.clip(lower=1)
        )
    else:
        base["max_log_date"] = pd.NaT
        base["days_since_last_log"] = 999
        base["completion_rate_30d"] = 0.0
        for col in [
            "active_days_7d",
            "active_days_30d",
            "active_days_90d",
            "secs_7d",
            "secs_30d",
            "secs_90d",
            "tracks_completed_30d",
        ]:
            base[col] = 0.0

    # Fill missing numeric aggregates
    fill_zero_cols = [
        "recency_tx_days",
        "tx_count_90d",
        "monetary_total_90d",
        "monetary_avg_tx",
        "last_plan_days",
        "last_auto_renew",
        "auto_renew_rate",
        "last_discount_ratio",
        "days_to_expire",
        "payment_method_id",
        "cancel_count_90d",
        "last_is_cancel",
        "active_days_7d",
        "active_days_30d",
        "active_days_90d",
        "secs_7d",
        "secs_30d",
        "secs_90d",
        "tracks_completed_30d",
        "completion_rate_30d",
    ]
    for col in fill_zero_cols:
        base[col] = base[col].fillna(0)

    # Usage trend ratios (normalized per day)
    base["usage_ratio_7d_30d"] = (base["secs_7d"] / 7.0) / (base["secs_30d"] / 30.0 + 10.0)
    base["usage_ratio_30d_90d"] = (base["secs_30d"] / 30.0) / (base["secs_90d"] / 90.0 + 10.0)

    # Audit column: max timestamp used in feature construction
    reg_ts = pd.to_datetime(base["registration_init_time"])
    tx_ts = pd.to_datetime(base["max_tx_date"]).fillna(reg_ts)
    log_ts = pd.to_datetime(base["max_log_date"]).fillna(reg_ts)
    base["max_feature_timestamp"] = pd.concat([reg_ts, tx_ts, log_ts], axis=1).max(axis=1)

    keep_cols = ["msno", "snapshot_date", "is_churn", "max_feature_timestamp"] + FEATURE_COLUMNS
    return base[keep_cols]


def build_feature_matrix(
    members: pd.DataFrame,
    transactions: pd.DataFrame,
    user_logs: pd.DataFrame,
    snapshots: pd.DataFrame,
) -> pd.DataFrame:
    """Build the full snapshot-aligned feature matrix and assert zero temporal leakage."""
    members = members.copy()
    transactions = transactions.copy()
    user_logs = user_logs.copy()
    snapshots = snapshots.copy()

    members["registration_init_time"] = pd.to_datetime(members["registration_init_time"])
    transactions["transaction_date"] = pd.to_datetime(transactions["transaction_date"])
    transactions["membership_expire_date"] = pd.to_datetime(transactions["membership_expire_date"])
    user_logs["date"] = pd.to_datetime(user_logs["date"])
    snapshots["snapshot_date"] = pd.to_datetime(snapshots["snapshot_date"])

    parts = []
    for snap_dt, snap_df in snapshots.groupby("snapshot_date"):
        part = _build_single_snapshot(snap_dt, snap_df, members, transactions, user_logs)
        parts.append(part)

    feature_df = pd.concat(parts, ignore_index=True)
    feature_df = feature_df.sort_values(["snapshot_date", "msno"]).reset_index(drop=True)

    # Strict temporal leakage assertion
    leaked = feature_df[feature_df["max_feature_timestamp"] > feature_df["snapshot_date"]]
    if not leaked.empty:
        raise AssertionError(
            f"Temporal leakage detected in {len(leaked)} rows! "
            f"Max feature timestamp exceeded snapshot_date."
        )

    return feature_df
