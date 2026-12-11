from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fingot.operators import compile_program
from fingot.r2_data import EDGE_FEATURES, STATE_FEATURES
from fingot.utils import read_json


def test_r2_holdout_is_positive_costed_and_has_coverage() -> None:
    metrics = read_json("artifacts/r2/final/holdout_backtest/holdout_metrics.json")
    selected = metrics["selected_result"]
    assert metrics["selected_score"] == "prior_only"
    assert selected["total_return"] > 0
    assert selected["sharpe"] > 0
    assert selected["trade_coverage"] == 1.0
    assert selected["traded_intervals"] == 90
    assert selected["total_fee"] > 0
    assert selected["total_spread"] > 0
    assert selected["total_impact"] > 0
    assert selected["largest_asset_abs_share"] < 0.15
    ledger = pd.read_parquet(
        "artifacts/r2/final/holdout_backtest/prior_only_daily_ledger.parquet"
    )
    assert np.allclose(ledger["gross_exposure"], 1.0)
    assert ledger["net_exposure"].abs().max() < 1e-12
    assert ledger["turnover"].mean() > 0.2


def test_r2_anchor_and_holdout_timestamps_use_global_bar_indices() -> None:
    processed = Path("artifacts/r2/processed")
    timestamps = np.load(processed / "timestamps.npy", mmap_mode="r")
    anchor_bar = np.load(processed / "anchor_bar.npy", mmap_mode="r")
    holdout = np.load(processed / "holdout_indices.npy", mmap_mode="r")
    entry = anchor_bar[holdout] + 1
    entry = entry[entry < len(timestamps)]
    first = pd.Timestamp(int(timestamps[entry[0]]), unit="ms", tz="UTC")
    last = pd.Timestamp(int(timestamps[entry[-1]]), unit="ms", tz="UTC")
    assert str(first.date()) == "2026-07-02"
    assert str(last.date()) == "2026-09-30"


def test_r2_final_operator_contract_and_fixed_prior() -> None:
    payload = read_json("artifacts/r2/final/operator_program.json")
    program = payload["program"]
    assert program["prior_params"][0] == 1.0
    assert all(value == 0.0 for value in program["prior_params"][1:])
    from fingot.llm_ops import load_program

    value = load_program("artifacts/r2/final/operator_program.json")
    contract = compile_program(
        value,
        state_dim=len(STATE_FEATURES),
        edge_dim=len(EDGE_FEATURES),
        horizons=4,
    )
    assert contract["status"] == "PASS"
    assert contract["prior_shape"] == [2, 5, 4]


def test_r2_data_audit_has_no_synthetic_price_rows() -> None:
    audit = read_json("docs/R2_DATA_AUDIT.json")
    assert audit["assets"] == 50
    assert audit["synthetic_price_rows"] == 0
    assert audit["full_history_assets"] >= 40

