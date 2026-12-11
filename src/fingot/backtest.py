from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .llm_ops import load_program
from .metrics import monthly_returns, performance_metrics
from .model import FinancialGraphOperatorTransformer
from .portfolio import decide
from .training import load_split, predict, prediction_frame
from .utils import read_json, sha256_file, to_local_path, utc_now, write_json


def _funding_events(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    time_col = next(c for c in frame.columns if c.lower() in {"fundingtime", "timestamp", "time"})
    rate_col = next(c for c in frame.columns if c.lower().replace("_", "") in {"realizedrate", "fundingrate", "rate"})
    return frame[time_col].astype("int64").to_numpy(), frame[rate_col].astype(float).to_numpy()


def _mark_prices(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=float)
    with np.load(path, allow_pickle=False) as value:
        bars = value["bars"]
    return bars[:, 0].astype(np.int64), bars[:, 3].astype(float)


def run_backtest(
    config: dict[str, Any],
    final_dir: Path,
    split_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    frozen_path = final_dir / "FROZEN.json"
    if not frozen_path.exists():
        raise FileNotFoundError("FROZEN.json is required before test inference")
    frozen = read_json(frozen_path)
    if frozen.get("test_predictions_run") and split_name == "test":
        raise RuntimeError("Test backtest has already been executed; refusing repeated evaluation")
    processed = Path(config["paths"]["processed_dir"])
    tokenizer = read_json(final_dir / "tokenizer.json")
    stats = read_json(final_dir / "train_stats.json")
    split = load_split(processed / f"{split_name}.npz")
    program = load_program(final_dir / "operator_program.json")
    model = FinancialGraphOperatorTransformer(
        node_dim=split.x_seq.shape[-1],
        edge_dim=split.graph.shape[-1],
        residual_dim=split.residual.shape[-1],
        codebook_1=int(tokenizer["codebook_1"]),
        codebook_2=int(tokenizer["codebook_2"]),
        program=program,
        hidden_dim=int(config["model"]["hidden_dim"]),
        temporal_layers=int(config["model"]["temporal_layers"]),
        global_layers=int(config["model"]["global_layers"]),
        heads=int(config["model"]["attention_heads"]),
        dropout=0.0,
        operator_dim=int(config["model"]["operator_dim"]),
        target_scale=float(config["model"]["target_scale"]),
    )
    device = torch.device(config["project"]["device"] if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(final_dir / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    inference_start = pd.Timestamp.now(tz="UTC")
    prediction = predict(model, split, int(config["training"]["batch_size"]), device)
    inference_seconds = (pd.Timestamp.now(tz="UTC") - inference_start).total_seconds()
    prediction_frame(split, prediction, stats["symbols"]).to_parquet(
        output_dir / f"{split_name}_predictions.parquet",
        index=False,
    )

    with np.load(processed / "panel.npz", allow_pickle=False) as panel:
        timestamps = panel["timestamps"].astype(np.int64)
        bars = panel["bars"].astype(np.float64)
    symbols = list(stats["symbols"])
    index_by_time = {int(ts): i for i, ts in enumerate(timestamps)}
    source_root = to_local_path(config["source"]["root"])
    risk_dir = source_root / config["source"]["risk_dir"]
    funding = {symbol: _funding_events(risk_dir / f"{symbol}_funding.csv") for symbol in symbols}
    marks = {
        symbol: _mark_prices(risk_dir / f"{symbol}_mark-price_1m.npz")
        for symbol in symbols
    }
    portfolio_config = {
        **config["portfolio"],
        "horizon_bars": int(config["data"]["horizon_bars"]),
        "total_one_way_cost": (
            float(config["portfolio"]["fee_bps"])
            + float(config["portfolio"]["half_spread_bps"])
            + float(config["portfolio"]["impact_bps"])
        )
        / 1e4,
    }
    interval_records = []
    equity_records = []
    previous = np.zeros(len(symbols), dtype=float)
    carry_age = 0
    equity = float(portfolio_config["initial_equity"])
    start_timestamp = None
    funding_mark_fallback = 0
    with np.load(processed / f"{split_name}.npz", allow_pickle=False) as raw:
        node_mean = raw["node_mean"]
        node_scale = raw["node_scale"]
        x_seq = raw["x_seq"]
    for i, anchor in enumerate(split.anchor_index):
        entry = int(split.entry_index[i])
        exit_ = int(split.exit_index[i])
        entry_time = int(timestamps[entry])
        exit_time = int(timestamps[exit_])
        if start_timestamp is None:
            start_timestamp = entry_time
        raw_returns = (
            x_seq[i, :, :, 0] * node_scale[0] + node_mean[0]
        )
        decision = decide(
            prediction["mu"][i],
            prediction["sigma"][i],
            raw_returns,
            previous,
            carry_age,
            portfolio_config,
        )
        turnover = decision.turnover
        fee_fraction = turnover * float(portfolio_config["fee_bps"]) / 1e4
        spread_fraction = turnover * float(portfolio_config["half_spread_bps"]) / 1e4
        impact_fraction = turnover * float(portfolio_config["impact_bps"]) / 1e4
        total_cost_fraction = fee_fraction + spread_fraction + impact_fraction

        path_prices = bars[entry : exit_ + 1, :, 3].copy()
        path_prices[-1, :] = bars[exit_, :, 0]
        entry_prices = bars[entry, :, 0]
        asset_path_returns = path_prices / entry_prices[None, :] - 1.0
        gross_path_return = asset_path_returns @ decision.weights
        path_times = timestamps[entry : exit_ + 1]
        funding_by_step = np.zeros(len(path_times), dtype=float)
        interval_funding_events = []
        for j, symbol in enumerate(symbols):
            if abs(decision.weights[j]) < 1e-12:
                continue
            ftime, frate = funding[symbol]
            left = np.searchsorted(ftime, entry_time, side="right")
            right = np.searchsorted(ftime, exit_time, side="right")
            for event_index in range(left, right):
                event_time = int(ftime[event_index])
                mark_time, mark_value = marks[symbol]
                mark_index = np.searchsorted(mark_time, event_time, side="right") - 1
                if mark_index >= 0 and event_time - int(mark_time[mark_index]) <= 300_000:
                    mark = float(mark_value[mark_index])
                else:
                    mark = float(bars[min(index_by_time.get(event_time, entry), exit_), j, 3])
                    funding_mark_fallback += 1
                rate = float(frate[event_index])
                event_step = int(np.ceil((event_time - entry_time) / 300_000))
                event_step = min(max(event_step, 0), len(path_times) - 1)
                funding_fraction = -decision.weights[j] * rate * mark / entry_prices[j]
                funding_by_step[event_step] += funding_fraction
                interval_funding_events.append(
                    {
                        "symbol": symbol,
                        "time": pd.Timestamp(event_time, unit="ms", tz="UTC").isoformat(),
                        "rate": rate,
                        "weight": float(decision.weights[j]),
                        "mark": mark,
                        "mark_source": "1m_mark_close" if mark_index >= 0 and event_time - int(mark_time[mark_index]) <= 300_000 else "trade_close_fallback",
                    }
                )
        funding_cumulative = np.cumsum(funding_by_step)
        equity_path = equity * (
            1.0 + gross_path_return - total_cost_fraction + funding_cumulative
        )
        equity_end = float(equity_path[-1])
        interval_pnl = equity_end - equity
        gross_component = equity * float(decision.weights @ (asset_path_returns[-1]))
        funding_component = equity * float(funding_cumulative[-1])
        interval_records.append(
            {
                "timestamp": pd.Timestamp(entry_time, unit="ms", tz="UTC"),
                "exit_timestamp": pd.Timestamp(exit_time, unit="ms", tz="UTC"),
                "gross_return": float(decision.weights @ (asset_path_returns[-1])),
                "expected_return": decision.expected_return,
                "expected_net_return": decision.expected_net_return,
                "fee": fee_fraction,
                "spread": spread_fraction,
                "impact": impact_fraction,
                "funding": float(funding_cumulative[-1]),
                "turnover": turnover,
                "gross_exposure": float(np.abs(decision.weights).sum()),
                "net_exposure": float(decision.weights.sum()),
                "traded": decision.traded,
                "carried": decision.carried,
                "equity": equity_end,
                "pnl": interval_pnl,
                "cashflow_check": gross_component - equity * total_cost_fraction + funding_component - interval_pnl,
                "funding_events": interval_funding_events,
            }
        )
        for timestamp, value in zip(path_times, equity_path):
            equity_records.append(
                {
                    "timestamp": pd.Timestamp(int(timestamp), unit="ms", tz="UTC"),
                    "equity": float(value),
                    "gross_exposure": float(np.abs(decision.weights).sum()),
                    "net_exposure": float(decision.weights.sum()),
                }
            )
        if decision.traded:
            carry_age = 0
        elif decision.carried:
            carry_age += 1
        previous = decision.weights
        equity = equity_end

    equity_frame = pd.DataFrame(equity_records).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    interval_frame = pd.DataFrame(interval_records)
    equity_frame.to_parquet(output_dir / f"{split_name}_equity_5m.parquet", index=False)
    interval_frame.drop(columns=["funding_events"]).to_parquet(
        output_dir / f"{split_name}_intervals.parquet",
        index=False,
    )
    funding_events = [
        event
        for record in interval_records
        for event in record["funding_events"]
    ]
    metrics = performance_metrics(
        equity_frame,
        interval_frame["gross_return"].to_numpy()
        - interval_frame[["fee", "spread", "impact"]].sum(axis=1).to_numpy()
        + interval_frame["funding"].to_numpy(),
        interval_seconds=int(config["data"]["horizon_bars"]) * int(config["data"]["bar_minutes"]) * 60,
        initial_equity=float(portfolio_config["initial_equity"]),
    )
    max_cashflow_error = float(interval_frame["cashflow_check"].abs().max())
    metrics.update(
        {
            "split": split_name,
            "trade_coverage": float(interval_frame["traded"].mean()),
            "traded_intervals": int(interval_frame["traded"].sum()),
            "carried_intervals": int(interval_frame["carried"].sum()),
            "average_gross_exposure": float(interval_frame["gross_exposure"].mean()),
            "average_net_exposure": float(interval_frame["net_exposure"].mean()),
            "maximum_gross_exposure": float(interval_frame["gross_exposure"].max()),
            "total_turnover": float(interval_frame["turnover"].sum()),
            "total_fee": float((interval_frame["fee"] * (
                interval_frame["equity"] - interval_frame["pnl"]
            )).sum()),
            "total_spread": float((interval_frame["spread"] * (
                interval_frame["equity"] - interval_frame["pnl"]
            )).sum()),
            "total_impact": float((interval_frame["impact"] * (
                interval_frame["equity"] - interval_frame["pnl"]
            )).sum()),
            "total_funding": float((interval_frame["funding"] * (
                interval_frame["equity"] - interval_frame["pnl"]
            )).sum()),
            "funding_event_count": len(funding_events),
            "funding_mark_fallback_count": funding_mark_fallback,
            "cashflow_reconciliation_max_error": max_cashflow_error,
            "inference_seconds": inference_seconds,
            "cases_per_second": len(split.y) / max(inference_seconds, 1e-12),
            "model_sha256": sha256_file(final_dir / "model.pt"),
            "operator_sha256": program.sha256,
            "prediction_rmse_bp": float(np.sqrt(np.mean((prediction["mu"] - prediction["y"]) ** 2)) * 1e4),
            "mean_interval_ic": float(
                np.mean([
                    np.corrcoef(
                        prediction["relative"][i],
                        prediction["y"][i] - prediction["y"][i].mean(),
                    )[0, 1]
                    for i in range(len(prediction["y"]))
                    if prediction["relative"][i].std() > 0
                    and (prediction["y"][i] - prediction["y"][i].mean()).std() > 0
                ])
            ),
        }
    )
    monthly_returns(equity_frame).to_csv(output_dir / f"{split_name}_monthly_returns.csv", index=False)
    write_json(output_dir / f"{split_name}_funding_events.json", funding_events)
    write_json(output_dir / f"{split_name}_metrics.json", metrics)
    with (output_dir / f"{split_name}_ledger.jsonl").open("w", encoding="utf-8") as handle:
        for record in interval_records:
            clean = {key: value for key, value in record.items() if key != "funding_events"}
            handle.write(json.dumps(clean, default=str) + "\n")
    if split_name == "test":
        frozen["test_predictions_run"] = True
        frozen["test_run_at"] = utc_now()
        frozen["test_metrics_sha256"] = sha256_file(output_dir / "test_metrics.json")
        write_json(frozen_path, frozen)
    return metrics

