"""Tests for snapshot feature construction and strict temporal leakage prevention."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS
from src.data.ingest import generate_synthetic_subscription_data
from src.features.build_features import build_feature_matrix


def test_no_future_data_leakage_in_features():
    """Assert that no feature timestamp exceeds snapshot_date and future records are ignored."""
    members = pd.DataFrame(
        {
            "msno": ["c1"],
            "city": [1],
            "bd": [30],
            "gender": ["male"],
            "registered_via": [7],
            "registration_init_time": [pd.Timestamp("2025-01-01")],
        }
    )
    snap_dt = pd.Timestamp("2025-08-31")
    snapshots = pd.DataFrame(
        {"msno": ["c1"], "snapshot_date": [snap_dt], "is_churn": [0]}
    )

    # One transaction BEFORE snapshot, one transaction AFTER snapshot (future!)
    transactions = pd.DataFrame(
        {
            "msno": ["c1", "c1"],
            "payment_method_id": [41, 41],
            "payment_plan_days": [30, 30],
            "plan_list_price": [15.0, 15.0],
            "actual_amount_paid": [15.0, 999.0],
            "is_auto_renew": [1, 0],
            "transaction_date": [pd.Timestamp("2025-08-15"), pd.Timestamp("2025-09-10")],
            "membership_expire_date": [pd.Timestamp("2025-09-14"), pd.Timestamp("2025-10-10")],
            "is_cancel": [0, 1],
        }
    )

    # One log BEFORE snapshot, one log AFTER snapshot (future!)
    user_logs = pd.DataFrame(
        {
            "msno": ["c1", "c1"],
            "date": [pd.Timestamp("2025-08-29"), pd.Timestamp("2025-09-05")],
            "num_25": [1, 100],
            "num_50": [1, 100],
            "num_75": [1, 100],
            "num_985": [1, 100],
            "num_100": [10, 1000],
            "num_unq": [12, 1200],
            "total_secs": [1200.0, 50000.0],
        }
    )

    feat_df = build_feature_matrix(members, transactions, user_logs, snapshots)
    assert len(feat_df) == 1
    row = feat_df.iloc[0]

    # Audit timestamp must not exceed snapshot_date
    assert row["max_feature_timestamp"] <= row["snapshot_date"]
    # Future $999 tx and future cancellation must NOT leak
    assert row["monetary_total_90d"] == pytest.approx(15.0)
    assert row["last_is_cancel"] == 0
    assert row["last_auto_renew"] == 1
    # Future 50,000s log must NOT leak
    assert row["secs_7d"] == pytest.approx(1200.0)


def test_synthetic_pipeline_feature_columns_complete():
    """Verify all expected FEATURE_COLUMNS are produced without NaNs."""
    members, transactions, user_logs, snapshots = generate_synthetic_subscription_data(
        n_customers=120, seed=7
    )
    feat_df = build_feature_matrix(members, transactions, user_logs, snapshots)
    assert not feat_df.empty
    for col in FEATURE_COLUMNS:
        assert col in feat_df.columns
        assert feat_df[col].isna().sum() == 0
    assert (feat_df["max_feature_timestamp"] <= feat_df["snapshot_date"]).all()
