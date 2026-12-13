"""FastAPI endpoint for churn probability, top SHAP reasons, and retention action."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.business.policy import compute_expected_value
from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_CLV,
    DEFAULT_OFFER_COST,
    DEFAULT_OFFER_SUCCESS_RATE,
    FEATURE_COLUMNS,
)
from src.models.explain import create_explainer, explain_rows

app = FastAPI(
    title="Customer Churn & Retention Decision API",
    description="Predicts calibrated 30-day churn probability, explains top SHAP drivers, and recommends a dollar-denominated retention action.",
    version="1.0.0",
)


class CustomerFeaturesRequest(BaseModel):
    """Input payload for single-customer scoring."""

    tenure_days: float = Field(180.0, ge=0)
    city: int = Field(1)
    bd: int = Field(29, ge=14, le=90)
    registered_via: int = Field(7)
    gender_encoded: int = Field(1, ge=0, le=2)
    recency_tx_days: float = Field(15.0, ge=0)
    tx_count_90d: float = Field(3.0, ge=0)
    monetary_total_90d: float = Field(44.97, ge=0)
    monetary_avg_tx: float = Field(14.99, ge=0)
    last_plan_days: float = Field(30.0, ge=1)
    last_auto_renew: int = Field(1, ge=0, le=1)
    auto_renew_rate: float = Field(1.0, ge=0, le=1)
    last_discount_ratio: float = Field(0.0, ge=0, le=1)
    days_to_expire: float = Field(15.0)
    payment_method_id: int = Field(41)
    cancel_count_90d: float = Field(0.0, ge=0)
    last_is_cancel: int = Field(0, ge=0, le=1)
    active_days_7d: float = Field(4.0, ge=0)
    active_days_30d: float = Field(16.0, ge=0)
    active_days_90d: float = Field(45.0, ge=0)
    secs_7d: float = Field(5400.0, ge=0)
    secs_30d: float = Field(24000.0, ge=0)
    secs_90d: float = Field(72000.0, ge=0)
    tracks_completed_30d: float = Field(80.0, ge=0)
    completion_rate_30d: float = Field(0.72, ge=0, le=1)
    usage_ratio_7d_30d: float = Field(0.95, ge=0)
    usage_ratio_30d_90d: float = Field(1.0, ge=0)
    days_since_last_log: float = Field(1.0, ge=0)

    # Optional business parameters
    offer_cost: float = Field(DEFAULT_OFFER_COST, ge=0)
    offer_success_rate: float = Field(DEFAULT_OFFER_SUCCESS_RATE, ge=0, le=1)
    clv: float = Field(DEFAULT_CLV, ge=0)


class ReasonItem(BaseModel):
    feature: str
    label: str
    value: float
    shap_impact: float
    direction: str


class PredictionResponse(BaseModel):
    churn_probability: float
    expected_net_value: float
    recommended_action: str
    top_reasons: List[ReasonItem]


@lru_cache(maxsize=1)
def _load_model_and_explainer():
    model_path = ARTIFACTS_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `make train` first."
        )
    model = joblib.load(model_path)
    explainer = create_explainer(model.base_model)
    return model, explainer


@app.get("/health")
def health() -> Dict[str, Any]:
    """Health check endpoint."""
    model_exists = (ARTIFACTS_DIR / "model.joblib").exists()
    return {"status": "ok", "model_loaded": model_exists}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeaturesRequest) -> PredictionResponse:
    """Score a customer, compute expected net value, and return top 3 SHAP reasons."""
    try:
        model, explainer = _load_model_and_explainer()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    row_dict = payload.model_dump()
    X = pd.DataFrame([{col: row_dict[col] for col in FEATURE_COLUMNS}])

    churn_prob = float(model.predict_proba(X)[0, 1])
    ev = float(
        compute_expected_value(
            [churn_prob],
            offer_cost=payload.offer_cost,
            offer_success_rate=payload.offer_success_rate,
            clv=payload.clv,
        )[0]
    )
    action = "SEND_RETENTION_OFFER" if ev > 0 else "NO_OFFER"
    reasons = explain_rows(explainer, X, top_k=3)[0]

    return PredictionResponse(
        churn_probability=round(churn_prob, 4),
        expected_net_value=round(ev, 2),
        recommended_action=action,
        top_reasons=[ReasonItem(**r) for r in reasons],
    )
