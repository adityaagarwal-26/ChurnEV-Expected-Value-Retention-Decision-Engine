"""Central configuration for paths, splits, modeling, and business parameters."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_SEED = 42

# Snapshot dates (monthly observation cutoffs)
SNAPSHOT_DATES = [
    "2025-07-31",
    "2025-08-31",
    "2025-09-30",
    "2025-10-31",
    "2025-11-30",
]

TRAIN_SNAPSHOTS = ["2025-07-31", "2025-08-31", "2025-09-30"]
VAL_SNAPSHOTS = ["2025-10-31"]
TEST_SNAPSHOTS = ["2025-11-30"]

CHURN_HORIZON_DAYS = 30

# Default business assumptions (exposed as sliders in dashboard & API params)
DEFAULT_OFFER_COST = 15.0          # USD cost per retention offer
DEFAULT_OFFER_SUCCESS_RATE = 0.25  # P(offer prevents churn | customer would churn)
DEFAULT_CLV = 180.0                # USD Customer Lifetime Value
DEFAULT_BUDGET = 6000.0            # USD max campaign budget per cycle

# Feature columns used by models (excludes identifiers, target, and audit columns)
FEATURE_COLUMNS = [
    "tenure_days",
    "city",
    "bd",
    "registered_via",
    "gender_encoded",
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
    "usage_ratio_7d_30d",
    "usage_ratio_30d_90d",
    "days_since_last_log",
]


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        ARTIFACTS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
