from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fingot.llm_ops import load_program
from fingot.r2_model import R2GraphOperatorTransformer
from fingot.r2_training import R2Dataset, _drifted_weights, predict
from fingot.utils import load_config, read_json
from r10_rolling_walkforward import drift_weights, lp_decide


import os
import pytest
PROCESSED = Path(os.getenv("FINGOT_PANEL", ROOT / "artifacts/r2/processed_v15"))
INITIAL = ROOT / "artifacts/r2/rolling/v16_r2/initial_model"


def _small_config() -> dict:
    config = load_config(ROOT / "configs/v16_r2.yaml")
    return {
        "data": config["data"],
        "source": {"symbols": [f"A{i}" for i in range(6)]},
        "portfolio": config["portfolio"],
        "training": {"economic_cost": 0.0012},
        "optimizer": {"max_turnover": 0.75},
    }


def test_lp_decide_includes_forced_exit_variable() -> None:
    prediction = {
        "mu": np.zeros((1, 6, 4), dtype=np.float32),
        "target_mask": np.ones((1, 6, 4), dtype=bool),
        "trade_mask": np.array([[False, True, True, True, True, True]], dtype=bool),
    }
    prediction["mu"][0, :, 2] = np.array([0.0, 0.05, -0.03, 0.04, -0.02, 0.01])
    previous = np.array([0.40, -0.04, 0.0, 0.0, 0.0, 0.0])
    liquidity = np.array([np.nan, 2.0, 3.0, 4.0, 1.0, 0.5], dtype=np.float32)
    weights, drifted, status = lp_decide(
        prediction,
        liquidity,
        previous,
        _small_config(),
        target_scale=1.0,
    )
    assert status["solved"]
    assert status['forced_turnover'] == abs(previous[0])
    assert weights[0] == 0.0
    assert np.abs(drifted[0]) > 0.30
    assert np.abs(weights - drifted).sum() >= np.abs(drifted[0]) - 1e-9


def test_drift_denominator_uses_funding_and_costs() -> None:
    previous = torch.tensor([0.5, -0.5])
    returns = torch.tensor([0.04, 0.02])
    # Price P&L is 1%. Funding and fees reduce the account return to 0.6%.
    expected = np.array([.52, -.51]) / 1.006
    np.testing.assert_allclose(_drifted_weights(previous, returns, .006), expected, rtol=1e-6)
    np.testing.assert_allclose(drift_weights(previous.numpy(), returns.numpy(), .006), expected, rtol=1e-6)


@pytest.mark.skipif(not (PROCESSED / "stats.json").exists(), reason="Requires panel")
def test_future_labels_do_not_change_model_output_or_decision() -> None:
    config = load_config(ROOT / "configs/v16_r2.yaml")
    stats = read_json(PROCESSED / "stats.json")
    tokenizer = read_json(PROCESSED / "tokenizer.json")
    program = load_program(ROOT / "artifacts/r2/final_repaired/operator_program.json")
    model = R2GraphOperatorTransformer(
        node_dim=len(stats["state_features"]),
        edge_dim=len(stats["edge_features"]),
        residual_dim=len(stats["state_features"]),
        local_dim=len(stats["local_features"]),
        codebook_1=int(tokenizer["codebook_1"]),
        codebook_2=int(tokenizer["codebook_2"]),
        program=program,
        local_mean=torch.tensor(stats["local_mean"]),
        local_scale=torch.tensor(stats["local_scale"]),
        state_mean=torch.tensor(stats["state_mean"]),
        state_scale=torch.tensor(stats["state_scale"]),
        edge_mean=torch.tensor(stats["edge_mean"]),
        edge_scale=torch.tensor(stats["edge_scale"]),
        hidden_dim=int(config["model"]["hidden_dim"]),
        temporal_layers=int(config["model"]["temporal_layers"]),
        global_layers=int(config["model"]["global_layers"]),
        heads=int(config["model"]["attention_heads"]),
        dropout=0.0,
        operator_dim=int(config["model"]["operator_dim"]),
        horizons=int(config["model"]["horizon_count"]),
        residual_gate_init=float(config["model"]["residual_gate_init"]),
        residual_scale_max=float(config["model"]["residual_scale_max"]),
        state_width=int(config["model"]["state_width"]),
        dynamic_iterations=int(config["model"]["dynamic_iterations"]),
        predict_funding=bool(config["model"]["predict_funding"]),
    )
    checkpoint = torch.load(INITIAL / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    causal_node = np.load(PROCESSED / "causal_node_mask.npy", mmap_mode="r")
    causal_trade = np.load(PROCESSED / "causal_trade_mask.npy", mmap_mode="r")
    eligible = np.flatnonzero(causal_node.sum(axis=1) >= 30)
    eligible = eligible[np.isin(eligible, np.load(PROCESSED / "holdout_indices.npy"))]
    index = int(eligible[len(eligible) // 2])
    baseline_data = R2Dataset(PROCESSED, np.asarray([index]), 2, False)
    counterfactual_data = R2Dataset(PROCESSED, np.asarray([index]), 2, False)
    counterfactual_data.target = np.full_like(np.asarray(baseline_data.target), 9.0)
    counterfactual_data.target_mask = np.zeros_like(np.asarray(baseline_data.target_mask), dtype=bool)
    counterfactual_data.funding_cashflows = np.full_like(baseline_data.funding_cashflows, -7.)
    counterfactual_data.pretrade = np.full_like(baseline_data.pretrade, 3.)
    assert np.array_equal(baseline_data.node_mask, counterfactual_data.node_mask)
    assert np.array_equal(baseline_data.trade_mask, counterfactual_data.trade_mask)

    baseline = predict(model, torch.utils.data.DataLoader(baseline_data, batch_size=1), torch.device("cpu"))
    changed = predict(model, torch.utils.data.DataLoader(counterfactual_data, batch_size=1), torch.device("cpu"))
    for key in ("mu", "sigma", "prior", "got", "funding_prediction"):
        np.testing.assert_allclose(baseline[key], changed[key], rtol=1e-6, atol=1e-7)

    previous = np.zeros(len(stats["symbols"]))
    liquidity = np.linspace(10, 1, len(previous), dtype=np.float32)
    weights_a, drifted_a, status_a = lp_decide(baseline, liquidity, previous, config, stats["target_scale"][2])
    weights_b, drifted_b, status_b = lp_decide(changed, liquidity, previous, config, stats["target_scale"][2])
    assert status_a["solved"] and status_b["solved"]
    np.testing.assert_allclose(drifted_a, drifted_b)
    np.testing.assert_allclose(weights_a, weights_b, rtol=1e-6, atol=1e-7)
