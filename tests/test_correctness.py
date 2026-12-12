from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fingot.portfolio_optimizer import optimize_portfolio
from fingot.spo import spo_plus_loss
from r10_rolling_walkforward import select_splits


def test_forced_exit_is_not_hidden_by_tradability() -> None:
    previous = np.array([0.40, -0.05, 0.10, 0.0, 0.0, 0.0])
    valid = np.ones(6, dtype=bool)
    tradable = np.array([False, True, True, True, True, True])
    forced_zero = np.array([True, False, False, False, False, False])
    decision = optimize_portfolio(
        expected_return=np.array([0.0, -0.02, 0.01, 0.03, -0.01, 0.0]),
        previous_weights=previous,
        valid_mask=valid,
        asset_cap=0.10,
        max_gross=1.0,
        net_exposure=0.0,
        turnover_cost=0.0012,
        max_turnover=0.10,
        forced_zero_mask=forced_zero,
    )
    assert decision.solved
    assert decision.weights[0] == 0.0
    assert decision.turnover >= np.abs(previous[0]) - 1e-9
    assert abs(decision.weights[tradable].sum()) < 1e-9


def test_spo_plus_gradient_matches_finite_difference() -> None:
    realized = torch.tensor([[0.02, -0.02, 0.01, -0.01]], dtype=torch.float32)
    previous = torch.zeros(1, 4)
    valid = torch.ones(1, 4, dtype=torch.bool)
    predicted = torch.tensor(
        [[0.01, -0.01, 0.02, -0.02]],
        dtype=torch.float32,
        requires_grad=True,
    )
    direction = torch.tensor([[1.0, -1.0, -1.0, 1.0]], dtype=torch.float32) * 1e-3
    loss = spo_plus_loss(
        predicted,
        realized,
        previous,
        valid,
        asset_cap=0.20,
        max_gross=1.0,
        turnover_cost=1e-4,
        max_turnover=0.75,
    )
    loss.backward()
    expected_directional = float((predicted.grad * direction).sum())

    epsilon = 1e-5
    plus = spo_plus_loss(
        (predicted.detach() + epsilon * direction).requires_grad_(True),
        realized,
        previous,
        valid,
        asset_cap=0.20,
        max_gross=1.0,
        turnover_cost=1e-4,
        max_turnover=0.75,
    ).item()
    minus = spo_plus_loss(
        (predicted.detach() - epsilon * direction).requires_grad_(True),
        realized,
        previous,
        valid,
        asset_cap=0.20,
        max_gross=1.0,
        turnover_cost=1e-4,
        max_turnover=0.75,
    ).item()
    finite_difference = (plus - minus) / (2 * epsilon)
    # LP solvers and float32 values introduce small piecewise-linear noise.
    assert abs(finite_difference - expected_directional) < 2e-4


def test_rolling_train_validation_time_windows_do_not_overlap() -> None:
    import os
    processed = Path(os.getenv("FINGOT_PANEL", ROOT / "artifacts/r2/processed_v15"))
    if not (processed / "anchor_time.npy").exists():
        import pytest
        pytest.skip("Requires locally rebuilt panel")
    anchor_time = np.load(processed / "anchor_time.npy", mmap_mode="r")
    anchor_bar = np.load(processed / "anchor_bar.npy", mmap_mode="r")
    timestamps = np.load(processed / "timestamps.npy", mmap_mode="r")
    cutoff = pd.Timestamp("2026-10-09 00:00:00", tz="UTC")
    train, validation = select_splits(
        processed,
        int(cutoff.timestamp() * 1000),
        365,
        40,
        72,
        12,
    )
    train_time = pd.to_datetime(anchor_time[train], unit="ms", utc=True)
    validation_time = pd.to_datetime(anchor_time[validation], unit="ms", utc=True)
    assert train_time.max() < validation_time.min()
    train_exit_time = pd.to_datetime(timestamps[anchor_bar[train] + 2 + 72 * 12], unit="ms", utc=True)
    assert train_exit_time.max() < validation_time.min()
    assert validation_time.max() < cutoff
    assert timestamps[anchor_bar[validation].max() + 2 + 72 * 12] <= cutoff.value // 10**6

def test_spo_uses_training_cap_only_for_infeasible_row() -> None:
    import pytest
    from fingot.spo import spo_plus_value_and_gradient

    pred = torch.tensor([[.05, -.04, .03, -.02]] * 2)
    prev = torch.tensor([[0., 0., 0., 0.], [.32, 0., 0., 0.]])
    valid = torch.ones_like(prev, dtype=torch.bool)
    args = (pred, -pred, prev, valid, .1, 1., .006)
    with pytest.raises(RuntimeError, match="true oracle failed at row 1"):
        spo_plus_value_and_gradient(*args, .15)
    values, gradients = spo_plus_value_and_gradient(*args, [.15, .75])
    for i, cap in enumerate((.15, .75)):
        expected = spo_plus_value_and_gradient(
            pred[i:i+1], -pred[i:i+1], prev[i:i+1], valid[i:i+1], .1, 1., .006, cap
        )
        torch.testing.assert_close(values[i], expected[0][0])
        torch.testing.assert_close(gradients[i], expected[1][0])
