from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fingot.llm_ops import load_program
from fingot.metrics import performance_metrics
from fingot.r2_model import R2GraphOperatorTransformer
from fingot.r2_training import R2Dataset, predict
from fingot.utils import load_config, read_json, to_local_path, utc_now, write_json


def _mark_prices(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=float)
    with np.load(path, allow_pickle=False) as value:
        bars = value["bars"]
    return bars[:, 0].astype(np.int64), bars[:, 3].astype(float)


def _funding_events(
    symbol: str,
    risk_dir: Path,
    increment_dir: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(risk_dir / f"{symbol}_funding.csv")
    time_col = next(c for c in frame.columns if c.lower() in {"fundingtime", "timestamp", "time"})
    rate_col = next(
        c
        for c in frame.columns
        if c.lower().replace("_", "") in {"realizedrate", "fundingrate", "rate"}
    )
    times = frame[time_col].to_numpy().astype(np.int64)
    rates = frame[rate_col].to_numpy().astype(float)
    if increment_dir is not None:
        event_path = increment_dir / symbol / "funding.npz"
        if event_path.exists():
            with np.load(event_path, allow_pickle=False) as value:
                new_events = value["events"].astype(float)
            new_events = new_events[new_events[:, 0].astype(np.int64) > int(times[-1])]
            times = np.concatenate([times, new_events[:, 0].astype(np.int64)])
            rates = np.concatenate([rates, new_events[:, 1]])
            order = np.argsort(times)
            times = times[order]
            rates = rates[order]
            unique = np.concatenate(([True], np.diff(times) > 0))
            times = times[unique]
            rates = rates[unique]
    return times, rates


def _simulate(
    score: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray,
    indices: np.ndarray,
    processed: Path,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    primary = int(config["data"]["primary_horizon_index"])
    horizon_bars = int(config["data"]["horizons_hours"][primary]) * 12
    symbols = read_json(processed / "stats.json")["symbols"]
    timestamps = np.load(processed / "timestamps.npy", mmap_mode="r")
    bars = np.load(processed / "bars.npy", mmap_mode="r")
    liquidity = np.load(processed / "liquidity_5d.npy", mmap_mode="r")[indices]
    funding_cumulative = np.load(processed / "funding_cumulative.npy", mmap_mode="r")
    anchor_time = np.load(processed / "anchor_time.npy", mmap_mode="r")[indices]
    anchor_bar = np.load(processed / "anchor_bar.npy", mmap_mode="r")[indices]
    source = to_local_path(config["source"]["root"])
    risk_dir = source / config["source"]["risk_dir"]
    processed_marks_path = processed / "marks.npy"
    processed_marks = (
        np.load(processed_marks_path, mmap_mode="r")
        if processed_marks_path.exists()
        else None
    )
    mark_data = {
        symbol: _mark_prices(risk_dir / f"{symbol}_mark-price_1m.npz")
        for symbol in symbols
    }
    increment_dir_value = config["source"].get("increment_dir")
    increment_dir = to_local_path(increment_dir_value) if increment_dir_value else None
    funding_times = {}
    for symbol in symbols:
        funding_times[symbol] = _funding_events(symbol, risk_dir, increment_dir)
    index_by_time = {int(ts): i for i, ts in enumerate(timestamps)}
    portfolio = config["portfolio"]
    fee_bps = float(portfolio["fee_bps"])
    spread_bps = float(portfolio["half_spread_bps"])
    impact_bps = float(portfolio["impact_bps"])
    total_cost = (fee_bps + spread_bps + impact_bps) / 1e4
    previous = np.zeros(score.shape[1])
    equity = float(portfolio["initial_equity"])
    equity_rows = []
    ledger_rows = []
    asset_gross = np.zeros(score.shape[1])
    asset_funding = np.zeros(score.shape[1])
    asset_cost = np.zeros(score.shape[1])
    mark_fallback = 0
    mark_events = 0
    for i, anchor in enumerate(indices):
        valid = target_mask[i, :, primary] & np.isfinite(score[i])
        valid_ids = np.flatnonzero(valid)
        if len(valid_ids) < 10:
            continue
        universe_size = min(int(portfolio["universe_size"]), len(valid_ids))
        universe = valid_ids[np.argsort(liquidity[i, valid_ids])[-universe_size:]]
        k = max(2, int(np.floor(len(universe) * float(portfolio["long_short_quantile"]))))
        order = universe[np.argsort(score[i, universe])]
        short = order[:k]
        long = order[-k:]
        target_weights = np.zeros(score.shape[1])
        half = float(portfolio["target_gross"]) / 2.0
        target_weights[long] = half / k
        target_weights[short] = -half / k
        delta = target_weights - previous
        same_side = np.sign(target_weights) == np.sign(previous)
        held = same_side & (np.abs(delta) < float(portfolio["turnover_buffer"]))
        target_weights[held] = previous[held]
        target_weights = np.clip(
            target_weights,
            -float(portfolio["max_asset_weight"]),
            float(portfolio["max_asset_weight"]),
        )
        turnover = float(np.abs(target_weights - previous).sum())
        entry = int(anchor_bar[i]) + 1
        exit_ = entry + horizon_bars
        entry_price = bars[entry, :, 0].astype(np.float64)
        exit_price = bars[exit_, :, 0].astype(np.float64)
        asset_return = np.nan_to_num(exit_price / entry_price - 1.0)
        gross = float(target_weights @ asset_return)
        entry_ms = int(timestamps[entry])
        exit_ms = int(timestamps[exit_])
        funding_fraction = 0.0
        for j in np.flatnonzero(np.abs(target_weights) > 1e-12):
            symbol = symbols[j]
            ftime, frate = funding_times[symbol]
            left = np.searchsorted(ftime, entry_ms, side="right")
            right = np.searchsorted(ftime, exit_ms, side="right")
            for event in range(left, right):
                event_time = int(ftime[event])
                if processed_marks is not None:
                    mark_index = np.searchsorted(timestamps, event_time, side="right") - 1
                    fresh = (
                        mark_index >= 0
                        and event_time - int(timestamps[mark_index]) <= 300_000
                        and np.isfinite(processed_marks[mark_index, j, 3])
                    )
                    mark = float(processed_marks[mark_index, j, 3]) if fresh else np.nan
                    if not fresh:
                        mark_time, mark_value = mark_data[symbol]
                        fallback_index = np.searchsorted(mark_time, event_time, side="right") - 1
                        fallback_fresh = fallback_index >= 0 and event_time - int(mark_time[fallback_index]) <= 300_000
                        mark = float(mark_value[fallback_index]) if fallback_fresh else np.nan
                        fresh = fallback_fresh
                else:
                    mark_time, mark_value = mark_data[symbol]
                    mark_index = np.searchsorted(mark_time, event_time, side="right") - 1
                    fresh = mark_index >= 0 and event_time - int(mark_time[mark_index]) <= 300_000
                    mark = float(mark_value[mark_index]) if fresh else np.nan
                if fresh:
                    mark_events += 1
                else:
                    event_bar = index_by_time.get(event_time)
                    if event_bar is None:
                        event_bar = min(index_by_time.get(int(timestamps[anchor]), entry), exit_)
                    mark = float(bars[event_bar, j, 3])
                    mark_fallback += 1
                contribution = -float(
                    target_weights[j] * frate[event] * mark / entry_price[j]
                )
                funding_fraction += contribution
                asset_funding[j] += contribution
        fee_fraction = turnover * fee_bps / 1e4
        spread_fraction = turnover * spread_bps / 1e4
        impact_fraction = turnover * impact_bps / 1e4
        cost_fraction = total_cost * turnover
        net = gross + funding_fraction - cost_fraction
        previous_equity = equity
        equity *= 1.0 + net
        asset_gross += target_weights * asset_return
        if turnover > 0:
            asset_cost -= np.abs(target_weights - previous) / turnover * cost_fraction
        ledger_rows.append(
            {
                "timestamp": pd.Timestamp(entry_ms, unit="ms", tz="UTC"),
                "exit_timestamp": pd.Timestamp(exit_ms, unit="ms", tz="UTC"),
                "equity": equity,
                "previous_equity": previous_equity,
                "gross_return": gross,
                "funding_return": funding_fraction,
                "fee": fee_fraction,
                "spread": spread_fraction,
                "impact": impact_fraction,
                "net_return": net,
                "turnover": turnover,
                "gross_exposure": float(np.abs(target_weights).sum()),
                "net_exposure": float(target_weights.sum()),
                "traded": turnover > 0,
                "long_count": int(k),
                "short_count": int(k),
            }
        )
        equity_rows.append(
            {
                "timestamp": pd.Timestamp(exit_ms, unit="ms", tz="UTC"),
                "equity": equity,
                "gross_exposure": float(np.abs(target_weights).sum()),
                "net_exposure": float(target_weights.sum()),
            }
        )
        previous = target_weights
    ledger = pd.DataFrame(ledger_rows)
    equity_frame = pd.DataFrame(equity_rows)
    if not len(ledger):
        return equity_frame, ledger, {"error": "no tradable intervals"}
    metrics = performance_metrics(
        equity_frame,
        ledger["net_return"].to_numpy(),
        interval_seconds=86400,
        initial_equity=float(portfolio["initial_equity"]),
    )
    metrics.update(
        {
            "trade_coverage": float(ledger["traded"].mean()),
            "traded_intervals": int(ledger["traded"].sum()),
            "average_turnover": float(ledger["turnover"].mean()),
            "average_gross_exposure": float(ledger["gross_exposure"].mean()),
            "average_net_exposure": float(ledger["net_exposure"].mean()),
            "total_fee": float(ledger["fee"].mul(ledger["previous_equity"]).sum()),
            "total_spread": float(ledger["spread"].mul(ledger["previous_equity"]).sum()),
            "total_impact": float(ledger["impact"].mul(ledger["previous_equity"]).sum()),
            "total_funding": float(ledger["funding_return"].mul(ledger["previous_equity"]).sum()),
            "funding_mark_events": int(mark_events),
            "funding_trade_close_fallback_events": int(mark_fallback),
            "asset_gross_contribution": {
                symbol: float(value)
                for symbol, value in sorted(
                    zip(symbols, asset_gross),
                    key=lambda item: abs(item[1]),
                    reverse=True,
                )[:15]
            },
            "asset_funding_contribution": {
                symbol: float(value)
                for symbol, value in sorted(
                    zip(symbols, asset_funding),
                    key=lambda item: abs(item[1]),
                    reverse=True,
                )[:15]
            },
            "largest_asset_abs_share": float(
                np.max(np.abs(asset_gross + asset_funding + asset_cost))
                / max(np.abs(asset_gross + asset_funding + asset_cost).sum(), 1e-12)
            ),
        }
    )
    return equity_frame, ledger, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2.yaml")
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", choices=["validation", "holdout"], default="holdout")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--selected-score",
        choices=["full", "prior_only", "got_only"],
        default="full",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    processed = Path(config["paths"]["processed_dir"])
    run_dir = Path(args.run)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Backtest output already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    stats = read_json(processed / "stats.json")
    tokenizer = read_json(processed / "tokenizer.json")
    program = load_program(run_dir / "operator_program.json")
    indices = np.load(processed / f"{args.split}_indices.npy")
    dataset = R2Dataset(
        processed,
        indices,
        int(config["data"]["primary_horizon_index"]),
        training=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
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
        state_width=int(config["model"].get("state_width", 16)),
        dynamic_iterations=int(config["model"].get("dynamic_iterations", 1)),
        predict_funding=bool(config["model"].get("predict_funding", False)),
    )
    device = torch.device(config["project"]["device"] if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    prediction = predict(model, loader, device)
    primary = int(config["data"]["primary_horizon_index"])
    results = {}
    for name, score in [
        ("full", prediction["mu"][:, :, primary]),
        ("prior_only", prediction["prior"][:, :, primary]),
        ("got_only", prediction["got"][:, :, primary]),
    ]:
        equity, ledger, metrics = _simulate(
            score,
            prediction["target"],
            prediction["target_mask"],
            indices,
            processed,
            config,
        )
        if len(equity):
            equity.to_parquet(output / f"{name}_equity.parquet", index=False)
        if len(ledger):
            ledger.to_parquet(output / f"{name}_daily_ledger.parquet", index=False)
            monthly = ledger.copy()
            monthly["month"] = pd.to_datetime(monthly["timestamp"], utc=True).dt.strftime("%Y-%m")
            monthly_returns = monthly.groupby("month").net_return.apply(lambda x: (1.0 + x).prod() - 1.0)
            monthly_returns.rename("return").to_csv(output / f"{name}_monthly_returns.csv")
        results[name] = metrics
    np.savez_compressed(
        output / f"{args.split}_predictions.npz",
        indices=indices,
        **prediction,
    )
    write_json(
        output / f"{args.split}_metrics.json",
        {
            "created_at": utc_now(),
            "split": args.split,
            "run": str(run_dir),
            "primary_horizon_hours": int(config["data"]["horizons_hours"][primary]),
            "selected_score": args.selected_score,
            "results": results,
            "selected_result": results[args.selected_score],
            "note": "R2 temporal holdout/development; not a newly acquired independent test",
        },
    )
    print(json.dumps({key: value for key, value in results.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()

