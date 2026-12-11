from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fingot.portfolio import decide
from fingot.utils import load_config


def test_portfolio_respects_caps_and_near_zero_signal_does_not_trade() -> None:
    config = load_config()["portfolio"]
    config = {
        **config,
        "horizon_bars": 48,
        "total_one_way_cost": 0.0012,
    }
    context = np.random.default_rng(42).normal(0, 0.002, size=(10, 96))
    previous = np.zeros(10)
    mu = np.zeros(10)
    sigma = np.full(10, 0.01)
    decision = decide(mu, sigma, context, previous, 0, config)
    assert not decision.weights.any()
    assert not decision.traded
    strong = np.linspace(-0.004, 0.004, 10)
    target = decide(strong, np.full(10, 0.005), context, previous, 0, config)
    assert np.abs(target.weights).max() <= config["max_asset_weight"] + 1e-12
    assert np.abs(target.weights).sum() <= config["target_gross"] + 1e-8
    assert abs(target.weights.sum()) <= config["max_net_weight"] + 1e-8


def test_zero_trade_test_cashflows_reconcile() -> None:
    metrics = json.loads(
        (Path("artifacts/final/test_backtest/test_metrics.json")).read_text(encoding="utf-8")
    )
    equity = pd.read_parquet("artifacts/final/test_backtest/test_equity_5m.parquet")
    assert metrics["trade_coverage"] == 0.0
    assert metrics["cashflow_reconciliation_max_error"] < 1e-10
    assert np.allclose(equity["equity"], metrics["initial_equity"])

