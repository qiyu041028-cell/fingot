from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fingot.llm_ops import load_program
from fingot.portfolio_optimizer import optimize_portfolio
from fingot.r2_model import R2GraphOperatorTransformer
from fingot.r2_training import R2Dataset, predict, train_staged_model
from fingot.utils import load_config, read_json, seed_everything, utc_now, write_json


def _matured_mask(
    anchor_time: np.ndarray,
    anchor_bar: np.ndarray,
    cutoff_ms: int,
    longest_horizon_hours: int,
    bars_per_hour: int,
) -> np.ndarray:
    cutoff_anchor = int(np.searchsorted(anchor_time, cutoff_ms, side="right") - 1)
    cutoff_bar = int(anchor_bar[cutoff_anchor])
    return (anchor_time < cutoff_ms) & (
        anchor_bar + int(longest_horizon_hours * bars_per_hour) <= cutoff_bar
    )


def build_model(
    config: dict[str, Any],
    processed: Path,
    program_path: str,
    device: torch.device,
) -> R2GraphOperatorTransformer:
    stats = read_json(processed / "stats.json")
    tokenizer = read_json(processed / "tokenizer.json")
    program = load_program(program_path)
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
        dropout=float(config["model"]["dropout"]),
        operator_dim=int(config["model"]["operator_dim"]),
        horizons=int(config["model"]["horizon_count"]),
        residual_gate_init=float(config["model"]["residual_gate_init"]),
        residual_scale_max=float(config["model"]["residual_scale_max"]),
        state_width=int(config["model"].get("state_width", 16)),
        dynamic_iterations=int(config["model"].get("dynamic_iterations", 1)),
        predict_funding=bool(config["model"].get("predict_funding", False)),
    )
    return model.to(device)


def select_splits(
    processed: Path,
    cutoff_ms: int,
    training_days: int,
    validation_days: int,
    longest_horizon_hours: int,
    bars_per_hour: int,
) -> tuple[np.ndarray, np.ndarray]:
    all_train = np.concatenate(
        [
            np.load(processed / "train_indices.npy"),
            np.load(processed / "validation_indices.npy"),
            np.load(processed / "holdout_indices.npy"),
        ]
    )
    anchor_time = np.load(processed / "anchor_time.npy", mmap_mode="r")
    anchor_bar = np.load(processed / "anchor_bar.npy", mmap_mode="r")
    matured = _matured_mask(
        anchor_time,
        anchor_bar,
        cutoff_ms,
        longest_horizon_hours,
        bars_per_hour,
    )
    validation_pool = all_train
    validation_dates = pd.to_datetime(anchor_time[validation_pool], unit="ms", utc=True)
    daily_validation = validation_pool[validation_dates.hour == 23]
    daily_matured = matured[daily_validation]
    daily_validation = daily_validation[daily_matured]
    validation_time = anchor_time[daily_validation]
    validation_start = cutoff_ms - validation_days * 24 * 60 * 60 * 1000
    validation = daily_validation[
        (validation_time >= validation_start) & (validation_time < cutoff_ms)
    ][-max(30, validation_days):]
    validation_set = set(int(index) for index in validation)
    # High-density samples must not overlap the validation time interval even
    # when their exact anchor indices differ from the daily validation anchors.
    train_pool = all_train[matured[all_train]]
    train_time = anchor_time[train_pool]
    training_start = cutoff_ms - training_days * 24 * 60 * 60 * 1000
    train = train_pool[
        (train_time >= training_start)
        & (train_time < validation_start)
        & np.asarray([int(index) not in validation_set for index in train_pool])
    ]
    return train, validation


def update_model(
    config: dict[str, Any],
    processed: Path,
    program_path: str,
    model: R2GraphOperatorTransformer,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    run_dir: Path,
    device: torch.device,
    update_config: dict[str, Any],
) -> tuple[R2GraphOperatorTransformer, dict[str, Any]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = R2Dataset(
        processed,
        train_indices,
        int(config["data"]["primary_horizon_index"]),
        training=True,
    )
    validation_dataset = R2Dataset(
        processed,
        validation_indices,
        int(config["data"]["primary_horizon_index"]),
        training=False,
    )
    started = pd.Timestamp.utcnow()
    trained_model, result = train_staged_model(
        train_dataset,
        validation_dataset,
        validation_indices,
        model,
        update_config,
        run_dir,
    )
    finished = pd.Timestamp.utcnow()
    try:
        metadata = {
            "created_at": utc_now(),
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(validation_indices)),
            "device": str(result.get("device")),
            "best_epoch": int(result.get("best_epoch", 0)),
            "epochs_ran": int(result.get("epochs_ran", 0)),
            "stage_results": json.loads(json.dumps(result.get("stage_results", {}), default=lambda value: value.item() if isinstance(value, torch.Tensor) else str(value))),
            "training_wall_seconds": float((finished - started).total_seconds()),
            "checkpoint": str(run_dir / "model.pt"),
        }
        write_json(run_dir / "rolling_metadata.json", metadata)
    except Exception as exc:
        metadata = {
            "created_at": utc_now(),
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(validation_indices)),
            "success": True,
            "metadata_error": repr(exc),
            "checkpoint": str(run_dir / "model.pt"),
        }
        write_json(run_dir / "rolling_metadata.json", metadata)
    shutil.copy2(processed / "stats.json", run_dir / "stats.json")
    shutil.copy2(processed / "tokenizer.json", run_dir / "tokenizer.json")
    return trained_model, metadata


def predict_row(model: R2GraphOperatorTransformer, dataset: R2Dataset, index: int, device: torch.device):
    row_dataset = R2Dataset(
        dataset.processed_dir,
        np.asarray([index]),
        dataset.primary,
        False,
    )
    loader = DataLoader(row_dataset, batch_size=1, shuffle=False, num_workers=0)
    return predict(model, loader, device)


def lp_decide(
    prediction: dict[str, np.ndarray],
    liquidity: np.ndarray,
    drifted_previous: np.ndarray,
    config: dict[str, Any],
    target_scale: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    primary = int(config["data"]["primary_horizon_index"])
    universe_size = min(
        int(config["portfolio"]["universe_size"]),
        len(config["source"]["symbols"]),
    )
    price_prediction = prediction["mu"][0, :, primary] * target_scale
    funding_prediction = prediction["funding_prediction"][0] if "funding_prediction" in prediction else np.zeros_like(price_prediction)
    expected_net = price_prediction - funding_prediction
    # target_mask describes whether a future label is observable and must never
    # decide the tradable universe. Liquidity is causal at the anchor time.
    causal_mask = np.isfinite(liquidity)
    valid = causal_mask & np.isfinite(expected_net)
    ids = np.flatnonzero(valid)
    top_ids = ids[np.argsort(liquidity[ids])[-int(config["portfolio"]["universe_size"]):]]
    prior_nonzero = np.abs(drifted_previous) > 1e-10
    tradable = np.zeros_like(valid)
    tradable[top_ids] = True
    forced_zero = prior_nonzero & ~tradable
    decision = optimize_portfolio(
        expected_net,
        drifted_previous,
        tradable,
        config["portfolio"]["max_asset_weight"],
        config["portfolio"]["max_gross"],
        0.0,
        config["training"]["economic_cost"],
        config["optimizer"]["max_turnover"],
        forced_zero,
    )
    return decision.weights, drifted_previous, {"solved": decision.solved, "status": decision.status}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2_round10_spo.yaml")
    parser.add_argument("--processed", default="artifacts/r2/processed_extended")
    parser.add_argument("--program", default="artifacts/r2/llm/program_round8_insession.json")
    parser.add_argument("--initial-run", default=None)
    parser.add_argument("--output", default="artifacts/r2/rolling/round10_weekly_2026")
    parser.add_argument("--initial", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    processed = Path(args.processed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(config["project"]["device"] if torch.cuda.is_available() else "cpu")
    seed_everything(int(config["project"]["seed"]))
    if args.initial:
        train_indices, validation_indices = select_splits(
            processed,
            int(pd.Timestamp("2026-06-30 23:55:00", tz="UTC").timestamp() * 1000),
            365,
            60,
            max(config["data"]["horizons_hours"]),
            int(60 / config["data"]["bar_minutes"]),
        )
        model = build_model(config, processed, args.program, device)
        run_dir = output / "initial_model"
        model, metadata = update_model(
            config,
            processed,
            args.program,
            model,
            train_indices,
            validation_indices,
            run_dir,
            device,
            config,
        )
        write_json(output / "initial_summary.json", metadata)
        print(json.dumps(metadata, indent=2))
        return

    if args.initial_run is None:
        raise ValueError("--initial-run is required for rolling evaluation")
    initial_run = Path(args.initial_run)
    checkpoint = torch.load(initial_run / "model.pt", map_location=device, weights_only=False)
    model = build_model(config, processed, args.program, device)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    anchor_time = np.load(processed / "anchor_time.npy", mmap_mode="r")
    anchor_bar = np.load(processed / "anchor_bar.npy", mmap_mode="r")
    bar_timestamp = np.load(processed / "timestamps.npy", mmap_mode="r")
    liquidity_all = np.load(processed / "liquidity_5d.npy", mmap_mode="r")
    validation_indices = np.load(processed / "validation_indices.npy")
    holdout_indices = np.load(processed / "holdout_indices.npy")
    primary = int(config["data"]["primary_horizon_index"])
    universe_size = min(
        int(config["portfolio"]["universe_size"]),
        len(config["source"]["symbols"]),
    )
    evaluation = np.unique(np.concatenate([validation_indices, holdout_indices]))
    evaluation_dates = pd.to_datetime(anchor_time[evaluation], unit="ms", utc=True)
    evaluation = evaluation[(evaluation_dates >= "2026-07-01") & (evaluation_dates.hour == 23)]
    evaluation_target_mask = np.load(processed / "target_masks.npy", mmap_mode="r")
    evaluation = evaluation[
        evaluation_target_mask[evaluation][:, :, primary].sum(axis=1) >= universe_size
    ]
    target_scale = float(read_json(processed / "stats.json")["target_scale"][primary])
    initial_equity = float(config["portfolio"]["initial_equity"])
    total_cost = (
        float(config["portfolio"]["fee_bps"])
        + float(config["portfolio"]["half_spread_bps"])
        + float(config["portfolio"]["impact_bps"])
    ) / 1e4
    previous_weights = np.zeros(len(config["source"]["symbols"]))
    last_realized_returns = np.zeros(len(config["source"]["symbols"]))
    equity = initial_equity
    ledger = []
    update_records = []
    pending_update = None
    cutoff_dates = pd.date_range("2026-07-03", "2026-12-08", freq="W-FRI", tz="UTC")
    cutoff_index = 0
    stats = read_json(processed / "stats.json")
    for row, index in enumerate(evaluation):
        timestamp_ms = int(anchor_time[index])
        timestamp = pd.Timestamp(timestamp_ms, unit="ms", tz="UTC")
        while cutoff_index < len(cutoff_dates) and cutoff_dates[cutoff_index] <= timestamp:
            cutoff = cutoff_dates[cutoff_index]
            cutoff_ms = int(cutoff.timestamp() * 1000)
            train_indices, validation_indices = select_splits(
                processed,
                cutoff_ms,
                365,
                40,
                max(config["data"]["horizons_hours"]),
                int(60 / config["data"]["bar_minutes"]),
            )
            run_dir = output / f"update_{cutoff.strftime('%Y%m%d_%H%M')}"
            run_dir.mkdir(parents=True, exist_ok=True)
            update_config = copy.deepcopy(config)
            update_config["training"]["prediction_epochs"] = 4
            update_config["training"]["prediction_patience"] = 2
            update_config["training"]["economic_finetune_epochs"] = 4
            update_config["training"]["economic_finetune_patience"] = 2
            model_state_cache = copy.deepcopy(model.state_dict())
            try:
                model, metadata = update_model(
                    config,
                    processed,
                    args.program,
                    model,
                    train_indices,
                    validation_indices,
                    run_dir,
                    device,
                    update_config,
                )
                metadata.update({"cutoff": cutoff.isoformat(), "success": True, "solver_failures": 0})
            except Exception as exc:
                model.load_state_dict(model_state_cache)
                metadata = {
                    "cutoff": cutoff.isoformat(),
                    "success": False,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                    "train_rows": int(len(train_indices)),
                    "validation_rows": int(len(validation_indices)),
                }
            update_records.append(metadata)
            pending_update = metadata
            cutoff_index += 1
        dataset = R2Dataset(processed, np.asarray([index]), primary, training=False)
        prediction = predict_row(model, dataset, index, device)
        liquidity = liquidity_all[index]
        drifted_previous = previous_weights * (1.0 + np.nan_to_num(last_realized_returns))
        drift_scale = float(np.abs(drifted_previous).sum())
        drifted_previous = drifted_previous / drift_scale if drift_scale > 1e-12 else drifted_previous
        weights, _, lp_status = lp_decide(
            prediction,
            liquidity,
            drifted_previous,
            config,
            target_scale,
        )
        target = prediction["target"][0, :, primary]
        funding = prediction["funding"][0]
        price_return = float(weights @ np.nan_to_num(target))
        funding_return = -float(weights @ funding)
        turnover = float(np.abs(weights - drifted_previous).sum())
        fee = turnover * float(config["portfolio"]["fee_bps"]) / 1e4
        spread = turnover * float(config["portfolio"]["half_spread_bps"]) / 1e4
        impact = turnover * float(config["portfolio"]["impact_bps"]) / 1e4
        net = price_return + funding_return - fee - spread - impact
        previous_equity = equity
        equity *= 1.0 + net
        previous_weights = weights
        last_realized_returns = np.nan_to_num(target)
        ledger.append(
            {
                "anchor_timestamp": timestamp,
                "entry_timestamp": pd.Timestamp(
                    int(bar_timestamp[int(anchor_bar[index]) + 1]), unit="ms", tz="UTC"
                ),
                "anchor_index": int(index),
                "price_return": price_return,
                "funding_return": funding_return,
                "fee": fee,
                "spread": spread,
                "impact": impact,
                "net_return": net,
                "turnover": turnover,
                "gross_exposure": float(np.abs(weights).sum()),
                "net_exposure": float(weights.sum()),
                "previous_equity": previous_equity,
                "equity": equity,
                "lp_solved": lp_status["solved"],
                "lp_status": lp_status["status"],
                "update_cutoff": pending_update.get("cutoff") if pending_update else None,
                "update_success": pending_update.get("success") if pending_update else None,
            }
        )
    ledger_frame = pd.DataFrame(ledger)
    ledger_frame.to_parquet(output / "continuous_ledger.parquet", index=False)
    returns = ledger_frame["net_return"].to_numpy()
    equity_curve = initial_equity * np.cumprod(1.0 + returns)
    rolling_frame = pd.Series(returns).rolling(30)
    rolling_sharpe = (
        rolling_frame.mean()
        / rolling_frame.std().clip(lower=1e-12)
        * math.sqrt(365.0)
    ).dropna().tolist()
    dollar_costs = ledger_frame.assign(
        cost=ledger_frame["fee"] + ledger_frame["spread"] + ledger_frame["impact"]
    )
    if "previous_equity" in ledger_frame:
        dollar_costs = ledger_frame.assign(
            fee=ledger_frame["fee"] * ledger_frame["previous_equity"],
            spread=ledger_frame["spread"] * ledger_frame["previous_equity"],
            impact=ledger_frame["impact"] * ledger_frame["previous_equity"],
            cost=(
                ledger_frame["fee"]
                + ledger_frame["spread"]
                + ledger_frame["impact"]
            )
            * ledger_frame["previous_equity"],
        )
    monthly = dollar_costs.assign(
        month=pd.to_datetime(ledger_frame["anchor_timestamp"], utc=True).dt.strftime("%Y-%m")
    ).groupby("month").agg(
        net=("net_return", lambda values: float(np.prod(1.0 + values) - 1.0)),
        price=("price_return", "sum"),
        funding=("funding_return", "sum"),
        cost=("cost", lambda values: float(np.sum(values))),
        turnover=("turnover", "mean"),
    )
    summary = {
        "created_at": utc_now(),
        "initial_equity": initial_equity,
        "final_equity": float(equity_curve[-1]),
        "total_return": float(equity_curve[-1] / initial_equity - 1.0),
        "daily_mean_bp": float(np.mean(returns) * 1e4),
        "daily_vol_annual": float(np.std(returns) * math.sqrt(365.0)),
        "sharpe": float(np.mean(returns) / max(np.std(returns), 1e-12) * math.sqrt(365.0)),
        "rolling_30d_sharpe_mean": float(np.mean(rolling_sharpe)),
        "rolling_30d_sharpe_min": float(np.min(rolling_sharpe)),
        "rolling_30d_sharpe_max": float(np.max(rolling_sharpe)),
        "max_drawdown": float(
            np.min(equity_curve / np.maximum.accumulate(equity_curve) - 1.0)
        ),
        "average_turnover": float(ledger_frame["turnover"].mean()),
        "trade_coverage": float((ledger_frame["turnover"] > 1e-10).mean()),
        "lp_solved_fraction": float(ledger_frame["lp_solved"].mean()),
        "total_funding": float((ledger_frame["funding_return"] * ledger_frame["previous_equity"]).sum())
        if "previous_equity" in ledger_frame
        else float(ledger_frame["funding_return"].sum()),
        "total_fee": float((dollar_costs["fee"]).sum()),
        "total_spread": float((dollar_costs["spread"]).sum()),
        "total_impact": float((dollar_costs["impact"]).sum()),
        "monthly": monthly.to_dict(orient="index"),
        "updates": update_records,
        "ledger_rows": int(len(ledger_frame)),
    }
    write_json(output / "rolling_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
