from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from fingot.r3_model import R3JointOperatorTransformer
from fingot.r3_operators import DiscreteContinuousOperator, check_operator
from fingot.utils import read_json


def _model(run: str) -> R3JointOperatorTransformer:
    stats = read_json("artifacts/r2/processed/stats.json")
    tokenizer = read_json("artifacts/r2/processed/tokenizer.json")
    program = DiscreteContinuousOperator.from_dict(
        read_json(Path(run) / "operator_program.json")["program"]
    )
    return R3JointOperatorTransformer(
        program=program,
        state_mean=torch.tensor(stats["state_mean"]),
        state_scale=torch.tensor(stats["state_scale"]),
        codebook_1=int(tokenizer["codebook_1"]),
        codebook_2=int(tokenizer["codebook_2"]),
        code_1_dim=5,
        code_2_dim=3,
        local_dim=len(stats["local_features"]),
        hidden_dim=64,
        heads=4,
        temporal_layers=1,
        global_layers=2,
        dropout=0.0,
        residual_gate_init=0.05,
        residual_gate_min=0.02,
        residual_gate_max=0.25,
    )


def test_r3_operator_and_transformer_are_active() -> None:
    model = _model("artifacts/r3/runs/round1")
    checkpoint = torch.load(
        "artifacts/r3/runs/round1/model.pt",
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    from fingot.r3_eval import FastEconomicEvaluator
    from fingot.r3_training import R3DailyDataset
    from fingot.utils import load_config

    config = load_config("configs/r2.yaml")
    evaluator = FastEconomicEvaluator(
        Path(config["paths"]["processed_dir"]),
        config,
    )
    indices = evaluator.daily[
        (evaluator.dates >= __import__("pandas").Timestamp("2026-04-01", tz="UTC"))
        & (evaluator.dates < __import__("pandas").Timestamp("2026-07-01", tz="UTC"))
    ][:2]
    dataset = R3DailyDataset(Path(config["paths"]["processed_dir"]), indices)
    batch = [
        {key: dataset[i][key] for key in dataset[0]}
        for i in range(len(dataset))
    ]
    batch = {
        key: torch.stack([row[key] for row in batch])
        for key in batch[0]
    }
    output = model(
        batch["state"],
        batch["local"],
        batch["code1"],
        batch["code2"],
        batch["target_mask"],
    )
    assert output["transformer_residual"].std() > 1e-4
    assert float(output["residual_scale"].detach()) >= 0.02
    original = output["score"].clone()
    changed = model(
        batch["state"],
        batch["local"],
        (batch["code1"] + 1) % model.code_1.num_embeddings,
        batch["code2"],
        batch["target_mask"],
    )
    assert not torch.allclose(original, changed["score"])


def test_r3_validation_and_holdout_results() -> None:
    validation = read_json("artifacts/r3/runs/round1/validation_economics.json")
    holdout = read_json(
        "artifacts/r3/backtests/holdout_round1/holdout_metrics.json"
    )
    assert validation["total_return"] > 0
    assert validation["positive_month_fraction"] == 1.0
    assert holdout["full"]["total_return"] > 0
    assert holdout["full"]["sharpe"] > 0


def test_r3_operator_contract() -> None:
    payload = read_json("artifacts/r3/llm/operator_round1.json")
    program = DiscreteContinuousOperator.from_dict(payload["program"])
    contract = check_operator(program)
    assert contract["status"] == "PASS"
    assert contract["code1_grad"] > 0
    assert contract["code2_grad"] > 0


def test_r3_independent_test_is_locked_and_reconciled() -> None:
    frozen = read_json("artifacts/r3/final/FROZEN.json")
    metrics = read_json(
        "artifacts/r3/final/independent_backtest/INDEPENDENT_METRICS.json"
    )
    diagnostics = read_json(
        "artifacts/r3/final/independent_backtest/DIAGNOSTICS.json"
    )
    ledger = __import__("pandas").read_parquet(
        "artifacts/r3/final/independent_backtest/full_daily_ledger.parquet"
    )
    assert frozen["independent_test_executed"] is True
    assert metrics["results"]["full"]["trade_coverage"] == 1.0
    assert ledger["fee"].sum() > 0
    assert metrics["results"]["full"]["mark_funding_events"] > 0
    assert metrics["results"]["full"]["mark_trade_close_fallbacks"] == 0
    assert abs(diagnostics["cashflow_error"]) < 1e-8
    assert metrics["results"]["full"]["total_return"] < 0

