"""Tests for the expected-value business impact layer and policy comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.business.policy import (
    compare_policies,
    compute_expected_value,
    compute_profit_curve,
    select_target_cohort,
)


def test_expected_value_formula():
    probs = np.array([0.0, 0.5, 1.0])
    ev = compute_expected_value(probs, offer_cost=15.0, offer_success_rate=0.25, clv=180.0)
    # 0.5 * 0.25 * 180 - 15 = 22.5 - 15 = 7.5
    assert ev[0] == pytest.approx(-15.0)
    assert ev[1] == pytest.approx(7.5)
    assert ev[2] == pytest.approx(30.0)


def test_budget_constraint_and_positive_ev_selection():
    df = pd.DataFrame(
        {
            "msno": ["a", "b", "c", "d"],
            "secs_7d": [100.0, 200.0, 300.0, 400.0],
        }
    )
    probs = np.array([0.80, 0.60, 0.40, 0.10])
    # Break-even prob = 15 / (0.25 * 180) = 0.3333 -> a, b, c have EV > 0
    # Budget = $30 allows at most 2 offers at $15 each
    ranked = select_target_cohort(
        df, probs, offer_cost=15.0, offer_success_rate=0.25, clv=180.0, budget=30.0
    )
    assert ranked["targeted"].sum() == 2
    assert set(ranked.loc[ranked["targeted"], "msno"]) == {"a", "b"}


def test_optimized_policy_beats_naive_policies():
    rng = np.random.default_rng(42)
    n = 500
    probs = np.concatenate([rng.uniform(0.55, 0.90, 80), rng.uniform(0.02, 0.20, n - 80)])
    df = pd.DataFrame({"msno": [f"c_{i}" for i in range(n)], "secs_7d": rng.uniform(0, 5000, n)})
    policies = compare_policies(
        df, probs, offer_cost=15.0, offer_success_rate=0.25, clv=180.0, budget=1500.0
    )
    opt_profit = policies.loc[
        policies["policy"] == "Optimized EV Policy (Model)", "expected_net_profit"
    ].iloc[0]
    other_profits = policies.loc[
        policies["policy"] != "Optimized EV Policy (Model)", "expected_net_profit"
    ]
    assert opt_profit >= other_profits.max()


def test_profit_curve_optimal_threshold():
    probs = np.array([0.9, 0.7, 0.5, 0.2, 0.05])
    curve_df, opt_thresh = compute_profit_curve(
        probs, offer_cost=15.0, offer_success_rate=0.25, clv=180.0
    )
    assert len(curve_df) == 5
    # Break-even is 0.333, so 0.9, 0.7, 0.5 are profitable -> optimal threshold is 0.5
    assert opt_thresh == pytest.approx(0.5)
