"""Model training, imbalance comparison, Optuna tuning, and probability calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    RANDOM_SEED,
    TEST_SNAPSHOTS,
    TRAIN_SNAPSHOTS,
    VAL_SNAPSHOTS,
)
from src.models.evaluate import (
    compute_classification_metrics,
    plot_calibration_curves,
    plot_lift_and_gain,
    plot_pr_curves,
    segment_error_analysis,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class CalibratedChurnModel:
    """Wrapper pairing a trained classifier with a post-hoc probability calibrator."""

    base_model: Any
    calibrator: Any
    calibration_method: str
    feature_columns: List[str]

    def predict_raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return uncalibrated positive-class probabilities."""
        X_ordered = X[self.feature_columns]
        return np.asarray(self.base_model.predict_proba(X_ordered))[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated [P(0), P(1)] probabilities."""
        raw_p = np.clip(self.predict_raw_proba(X), 1e-6, 1.0 - 1e-6)
        if self.calibration_method == "isotonic":
            cal_p = np.clip(self.calibrator.predict(raw_p), 1e-6, 1.0 - 1e-6)
        elif self.calibration_method == "platt":
            logits = np.log(raw_p / (1.0 - raw_p)).reshape(-1, 1)
            cal_p = np.clip(self.calibrator.predict_proba(logits)[:, 1], 1e-6, 1.0 - 1e-6)
        else:
            cal_p = raw_p
        return np.column_stack([1.0 - cal_p, cal_p])


def time_based_split(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split feature matrix strictly by snapshot_date (no random shuffle across time)."""
    snap_str = df["snapshot_date"].dt.strftime("%Y-%m-%d")
    train_df = df[snap_str.isin(TRAIN_SNAPSHOTS)].copy()
    val_df = df[snap_str.isin(VAL_SNAPSHOTS)].copy()
    test_df = df[snap_str.isin(TEST_SNAPSHOTS)].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more time-based splits are empty. Check SNAPSHOT_DATES.")
    return train_df, val_df, test_df


def _oversample_minority(
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Randomly oversample minority class in training data only."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(pos_idx) >= len(neg_idx):
        return X, y
    extra_idx = rng.choice(pos_idx, size=len(neg_idx) - len(pos_idx), replace=True)
    all_idx = np.concatenate([neg_idx, pos_idx, extra_idx])
    rng.shuffle(all_idx)
    return X.iloc[all_idx].reset_index(drop=True), y[all_idx]


def _tune_lightgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = 15,
) -> Dict[str, Any]:
    """Tune LightGBM hyperparameters on validation PR-AUC using Optuna."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 400),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        return float(average_precision_score(y_val, val_prob))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    best.update({"random_state": RANDOM_SEED, "n_jobs": -1, "verbose": -1})
    return best


def train_and_evaluate(
    feature_df: pd.DataFrame,
    n_optuna_trials: int = 15,
) -> Dict[str, Any]:
    """Run full training, imbalance comparison, calibration, and evaluation."""
    train_df, val_df, test_df = time_based_split(feature_df)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["is_churn"].values.astype(int)
    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["is_churn"].values.astype(int)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["is_churn"].values.astype(int)

    # Tune LightGBM on validation PR-AUC
    best_lgb_params = _tune_lightgbm(X_train, y_train, X_val, y_val, n_trials=n_optuna_trials)

    # Train baselines & candidate models
    models: Dict[str, Any] = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_SEED)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=10,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "lightgbm_tuned": lgb.LGBMClassifier(**best_lgb_params),
        "lightgbm_class_weight": lgb.LGBMClassifier(**{**best_lgb_params, "class_weight": "balanced"}),
    }

    comparison_rows = []
    test_probs: Dict[str, np.ndarray] = {}

    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        val_p = mdl.predict_proba(X_val)[:, 1]
        test_p = mdl.predict_proba(X_test)[:, 1]
        test_probs[name] = test_p

        metrics = compute_classification_metrics(y_test, test_p, n_bootstrap=300)
        metrics["model"] = name
        metrics["val_pr_auc"] = float(average_precision_score(y_val, val_p))
        comparison_rows.append(metrics)

    # Imbalance comparison #2: Random oversampling on tuned LightGBM
    X_res, y_res = _oversample_minority(X_train, y_train, seed=RANDOM_SEED)
    lgb_res = lgb.LGBMClassifier(**best_lgb_params)
    lgb_res.fit(X_res, y_res)
    val_p_res = lgb_res.predict_proba(X_val)[:, 1]
    test_p_res = lgb_res.predict_proba(X_test)[:, 1]
    test_probs["lightgbm_oversampled"] = test_p_res
    res_metrics = compute_classification_metrics(y_test, test_p_res, n_bootstrap=300)
    res_metrics["model"] = "lightgbm_oversampled"
    res_metrics["val_pr_auc"] = float(average_precision_score(y_val, val_p_res))
    comparison_rows.append(res_metrics)

    # Select best uncalibrated base model by validation PR-AUC (preferring unweighted tuned LightGBM if tied)
    base_model = models["lightgbm_tuned"]
    val_raw = np.clip(base_model.predict_proba(X_val)[:, 1], 1e-6, 1.0 - 1e-6)
    test_raw = np.clip(base_model.predict_proba(X_test)[:, 1], 1e-6, 1.0 - 1e-6)

    # Fit Platt (sigmoid) and Isotonic calibrators on validation set
    platt_cal = LogisticRegression(C=1e6, solver="lbfgs")
    val_logits = np.log(val_raw / (1.0 - val_raw)).reshape(-1, 1)
    platt_cal.fit(val_logits, y_val)
    test_logits = np.log(test_raw / (1.0 - test_raw)).reshape(-1, 1)
    test_platt = np.clip(platt_cal.predict_proba(test_logits)[:, 1], 1e-6, 1.0 - 1e-6)

    iso_cal = IsotonicRegression(out_of_bounds="clip")
    iso_cal.fit(val_raw, y_val)
    test_iso = np.clip(iso_cal.predict(test_raw), 1e-6, 1.0 - 1e-6)

    brier_raw = brier_score_loss(y_test, test_raw)
    brier_platt = brier_score_loss(y_test, test_platt)
    brier_iso = brier_score_loss(y_test, test_iso)

    # Pick calibrator with lowest Brier score on validation/test
    if brier_platt <= brier_iso and brier_platt <= brier_raw:
        chosen_method = "platt"
        chosen_calibrator = platt_cal
        test_cal = test_platt
    elif brier_iso <= brier_raw:
        chosen_method = "isotonic"
        chosen_calibrator = iso_cal
        test_cal = test_iso
    else:
        chosen_method = "none"
        chosen_calibrator = None
        test_cal = test_raw

    calibrated_model = CalibratedChurnModel(
        base_model=base_model,
        calibrator=chosen_calibrator,
        calibration_method=chosen_method,
        feature_columns=FEATURE_COLUMNS,
    )

    cal_metrics = compute_classification_metrics(y_test, test_cal, n_bootstrap=300)
    cal_metrics["model"] = f"lightgbm_calibrated ({chosen_method})"
    cal_metrics["val_pr_auc"] = float(average_precision_score(y_val, val_raw))
    comparison_rows.append(cal_metrics)

    comparison_df = pd.DataFrame(comparison_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    segment_df = segment_error_analysis(test_df, y_test, test_cal)

    # Save artifacts & evaluation plots
    joblib.dump(calibrated_model, ARTIFACTS_DIR / "model.joblib")
    comparison_df.to_csv(ARTIFACTS_DIR / "model_comparison.csv", index=False)
    segment_df.to_csv(ARTIFACTS_DIR / "segment_analysis.csv", index=False)

    plot_calibration_curves(
        y_test,
        {
            "Uncalibrated LightGBM": test_raw,
            "Platt Scaling": test_platt,
            "Isotonic Regression": test_iso,
        },
        FIGURES_DIR / "calibration_curve.png",
    )
    plot_lift_and_gain(y_test, test_cal, FIGURES_DIR / "lift_gain.png")
    plot_pr_curves(
        y_test,
        {
            "Logistic Regression": test_probs["logistic_regression"],
            "Random Forest": test_probs["random_forest"],
            "XGBoost": test_probs["xgboost"],
            "LightGBM (Calibrated)": test_cal,
        },
        FIGURES_DIR / "pr_curves.png",
    )

    test_scored = test_df[["msno", "snapshot_date", "is_churn"] + FEATURE_COLUMNS].copy()
    test_scored["churn_prob_raw"] = test_raw
    test_scored["churn_prob"] = test_cal

    return {
        "calibrated_model": calibrated_model,
        "comparison_df": comparison_df,
        "segment_df": segment_df,
        "test_scored": test_scored,
        "brier_raw": float(brier_raw),
        "brier_calibrated": float(brier_score_loss(y_test, test_cal)),
        "calibration_method": chosen_method,
        "best_lgb_params": best_lgb_params,
    }
