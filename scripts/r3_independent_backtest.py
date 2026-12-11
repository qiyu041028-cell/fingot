from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from fingot.metrics import performance_metrics
from fingot.r3_model import R3JointOperatorTransformer
from fingot.r3_operators import DiscreteContinuousOperator
from fingot.utils import load_config, read_json, sha256_file, utc_now, write_json


def _predict(
    model: R3JointOperatorTransformer,
    data: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    result = {
        "score": [],
        "operator_score": [],
        "transformer_residual": [],
    }
    with torch.inference_mode():
        for start in range(0, len(data["target"]), batch_size):
            stop = min(start + batch_size, len(data["target"]))
            output = model(
                torch.from_numpy(data["state_raw"][start:stop]).to(device),
                torch.from_numpy(data["local_seq"][start:stop]).to(device),
                torch.from_numpy(data["code1"][start:stop]).to(device),
                torch.from_numpy(data["code2"][start:stop]).to(device),
                torch.from_numpy(data["target_mask"][start:stop]).to(device),
            )
            for key in result:
                result[key].append(output[key].cpu().numpy())
    return {key: np.concatenate(value, axis=0) for key, value in result.items()}


def _simulate(
    score: np.ndarray,
    data: dict[str, np.ndarray],
    market: dict[str, np.ndarray],
    funding_events: dict[str, tuple[np.ndarray, np.ndarray]],
    symbols: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    portfolio = config["portfolio"]
    gross_target = float(portfolio["target_gross"])
    cap = float(portfolio["max_asset_weight"])
    quantile = float(portfolio["long_short_quantile"])
    universe_size = min(int(portfolio["universe_size"]), score.shape[1])
    buffer = float(portfolio["turnover_buffer"])
    fee_bps = float(portfolio["fee_bps"])
    spread_bps = float(portfolio["half_spread_bps"])
    impact_bps = float(portfolio["impact_bps"])
    total_cost = (fee_bps + spread_bps + impact_bps) / 1e4
    timestamps = market["timestamps"]
    bars = market["bars"]
    marks = market["marks"]
    time_index = {int(ts): i for i, ts in enumerate(timestamps)}
    previous = np.zeros(score.shape[1], dtype=np.float64)
    equity = float(portfolio["initial_equity"])
    ledger = []
    equity_rows = []
    mark_fallbacks = 0
    mark_events = 0
    asset_gross = np.zeros(score.shape[1], dtype=np.float64)
    asset_funding = np.zeros(score.shape[1], dtype=np.float64)
    asset_cost = np.zeros(score.shape[1], dtype=np.float64)
    for i in range(len(score)):
        mask = data["target_mask"][i] & np.isfinite(score[i])
        ids = np.flatnonzero(mask)
        if len(ids) < 10:
            continue
        universe = ids[
            np.argsort(data["liquidity"][i, ids])[-universe_size:]
        ]
        k = max(2, int(np.floor(len(universe) * quantile)))
        ordered = universe[np.argsort(score[i, universe])]
        short = ordered[:k]
        long = ordered[-k:]
        weights = np.zeros(score.shape[1], dtype=np.float64)
        weights[long] = (gross_target / 2.0) / k
        weights[short] = -(gross_target / 2.0) / k
        delta = weights - previous
        held = (np.sign(weights) == np.sign(previous)) & (np.abs(delta) < buffer)
        weights[held] = previous[held]
        weights = np.clip(weights, -cap, cap)
        turnover = float(np.abs(weights - previous).sum())
        entry_bar = int(data["entry_bar"][i])
        exit_bar = int(data["exit_bar"][i])
        entry_time = int(timestamps[entry_bar])
        exit_time = int(timestamps[exit_bar])
        entry_price = bars[entry_bar, :, 0].astype(np.float64)
        gross = float(weights @ data["target"][i])
        funding = 0.0
        for j in np.flatnonzero(np.abs(weights) > 1e-12):
            symbol = symbols[j]
            ftime, frate = funding_events[symbol]
            left = np.searchsorted(ftime, entry_time, side="right")
            right = np.searchsorted(ftime, exit_time, side="right")
            for event in range(left, right):
                event_time = int(ftime[event])
                row = time_index.get(event_time)
                mark = np.nan
                if row is not None:
                    mark = float(marks[row, j, 3])
                if np.isfinite(mark):
                    mark_events += 1
                else:
                    fallback_row = row if row is not None else entry_bar
                    mark = float(bars[min(fallback_row, exit_bar), j, 3])
                    mark_fallbacks += 1
                contribution = -float(
                    weights[j] * frate[event] * mark / entry_price[j]
                )
                funding += contribution
                asset_funding[j] += contribution
        fee = turnover * fee_bps / 1e4
        spread = turnover * spread_bps / 1e4
        impact = turnover * impact_bps / 1e4
        cost = fee + spread + impact
        net = gross + funding - cost
        previous_equity = equity
        equity *= 1.0 + net
        asset_gross += weights * data["target"][i]
        asset_cost -= np.abs(weights - previous) / max(turnover, 1e-12) * cost
        ledger.append(
            {
                "timestamp": pd.Timestamp(entry_time, unit="ms", tz="UTC"),
                "exit_timestamp": pd.Timestamp(exit_time, unit="ms", tz="UTC"),
                "previous_equity": previous_equity,
                "equity": equity,
                "gross_return": gross,
                "funding_return": funding,
                "fee": fee,
                "spread": spread,
                "impact": impact,
                "net_return": net,
                "turnover": turnover,
                "gross_exposure": float(np.abs(weights).sum()),
                "net_exposure": float(weights.sum()),
                "traded": turnover > 0,
            }
        )
        equity_rows.append(
            {
                "timestamp": pd.Timestamp(exit_time, unit="ms", tz="UTC"),
                "equity": equity,
                "gross_exposure": float(np.abs(weights).sum()),
                "net_exposure": float(weights.sum()),
            }
        )
        previous = weights
    ledger_frame = pd.DataFrame(ledger)
    equity_frame = pd.DataFrame(equity_rows)
    if not len(ledger_frame):
        return equity_frame, ledger_frame, {"intervals": 0}
    metrics = performance_metrics(
        equity_frame,
        ledger_frame["net_return"].to_numpy(),
        interval_seconds=86400,
        initial_equity=float(portfolio["initial_equity"]),
    )
    metrics.update(
        {
            "mean_net_bp": float(ledger_frame["net_return"].mean() * 1e4),
            "mean_gross_bp": float(ledger_frame["gross_return"].mean() * 1e4),
            "mean_funding_bp": float(
                ledger_frame["funding_return"].mean() * 1e4
            ),
            "mean_cost_bp": float(
                (
                    ledger_frame[["fee", "spread", "impact"]].sum(axis=1)
                ).mean()
                * 1e4
            ),
            "mean_turnover": float(ledger_frame["turnover"].mean()),
            "trade_coverage": float(ledger_frame["traded"].mean()),
            "mark_funding_events": mark_events,
            "mark_trade_close_fallbacks": mark_fallbacks,
            "largest_asset_contribution_share": float(
                np.max(np.abs(asset_gross + asset_funding + asset_cost))
                / max(
                    np.abs(asset_gross + asset_funding + asset_cost).sum(),
                    1e-12,
                )
            ),
            "asset_gross_contribution": {
                symbol: float(value)
                for symbol, value in sorted(
                    zip(symbols, asset_gross),
                    key=lambda item: abs(item[1]),
                    reverse=True,
                )[:15]
            },
        }
    )
    return equity_frame, ledger_frame, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2.yaml")
    parser.add_argument("--final", default="artifacts/r3/final")
    parser.add_argument("--data", default="artifacts/r3/independent")
    parser.add_argument("--increment", default="data/okx_r3_increment")
    parser.add_argument("--output", default="artifacts/r3/final/independent_backtest")
    args = parser.parse_args()
    config = load_config(args.config)
    final = Path(args.final)
    frozen = read_json(final / "FROZEN.json")
    if frozen.get("independent_test_executed"):
        raise RuntimeError("Independent R3 test was already executed")
    data_path = Path(args.data)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with np.load(data_path / "test_daily.npz", allow_pickle=False) as value:
        data = {key: value[key] for key in value.files}
    with np.load(data_path / "market_test.npz", allow_pickle=False) as value:
        market = {key: value[key] for key in value.files}
    stats = read_json(final / "train_stats.json")
    tokenizer = read_json(final / "tokenizer.json")
    program = DiscreteContinuousOperator.from_dict(
        read_json(final / "operator_program.json")["program"]
    )
    model = R3JointOperatorTransformer(
        program=program,
        state_mean=torch.tensor(stats["state_mean"]),
        state_scale=torch.tensor(stats["state_scale"]),
        codebook_1=int(tokenizer["codebook_1"]),
        codebook_2=int(tokenizer["codebook_2"]),
        code_1_dim=5,
        code_2_dim=3,
        local_dim=len(stats["local_features"]),
        hidden_dim=int(config["model"].get("r3_hidden_dim", 64)),
        heads=int(config["model"]["attention_heads"]),
        temporal_layers=1,
        global_layers=int(config["model"].get("r3_global_layers", 2)),
        dropout=0.0,
        residual_gate_init=0.05,
        residual_gate_min=0.02,
        residual_gate_max=0.25,
    )
    device = torch.device(config["project"]["device"] if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(final / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    prediction = _predict(
        model,
        data,
        int(config["training"].get("r3_batch_size", 32)),
        device,
    )
    symbols = list(stats["symbols"])
    funding_events = {}
    for symbol in symbols:
        with np.load(
            Path(args.increment) / symbol / "funding.npz",
            allow_pickle=False,
        ) as value:
            events = value["events"]
        funding_events[symbol] = (
            events[:, 0].astype(np.int64),
            events[:, 1].astype(float),
        )
    results = {}
    frames = {}
    for name, score in [
        ("full", prediction["score"]),
        ("operator_only", prediction["operator_score"]),
        ("transformer_residual_only", prediction["transformer_residual"]),
    ]:
        equity, ledger, metrics = _simulate(
            score,
            data,
            market,
            funding_events,
            symbols,
            config,
        )
        results[name] = metrics
        frames[name] = (equity, ledger)
        if len(equity):
            equity.to_parquet(output / f"{name}_equity.parquet", index=False)
        if len(ledger):
            ledger.to_parquet(output / f"{name}_daily_ledger.parquet", index=False)
            ledger["month"] = pd.to_datetime(
                ledger["timestamp"], utc=True
            ).dt.strftime("%Y-%m")
            ledger.groupby("month").net_return.apply(
                lambda x: (1.0 + x).prod() - 1.0
            ).rename("return").to_csv(output / f"{name}_monthly_returns.csv")
    np.savez_compressed(output / "independent_predictions.npz", **prediction)
    write_json(
        output / "INDEPENDENT_METRICS.json",
        {
            "created_at": utc_now(),
            "period": ["2026-10-01", "2026-12-08"],
            "model_sha256": sha256_file(final / "model.pt"),
            "operator_sha256": program.sha256,
            "residual_scale": float(model.residual_log_scale.exp().detach().cpu()),
            "results": results,
            "selected": "full",
            "operator_token_transformer_used": True,
        },
    )
    frozen["independent_test_executed"] = True
    frozen["independent_test_at"] = utc_now()
    frozen["independent_metrics_sha256"] = sha256_file(
        output / "INDEPENDENT_METRICS.json"
    )
    write_json(final / "FROZEN.json", frozen)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

