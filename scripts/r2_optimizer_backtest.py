from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fingot.metrics import performance_metrics
from fingot.portfolio_optimizer import optimize_portfolio
from fingot.utils import load_config, read_json, write_json


def _metrics(ledger: pd.DataFrame, initial_equity: float) -> dict:
    equity = pd.DataFrame(
        {
            "timestamp": ledger["exit_timestamp"],
            "equity": initial_equity * np.cumprod(1.0 + ledger["net_return"].to_numpy()),
        }
    )
    result = performance_metrics(
        equity,
        ledger["net_return"].to_numpy(),
        interval_seconds=86400,
        initial_equity=initial_equity,
    )
    result.update(
        {
            "intervals": int(len(ledger)),
            "trade_coverage": float(ledger["traded"].mean()),
            "average_turnover": float(ledger["turnover"].mean()),
            "average_gross": float(ledger["gross_exposure"].mean()),
            "average_net": float(ledger["net_exposure"].mean()),
            "total_funding": float((ledger["funding_return"] * ledger["previous_equity"]).sum()),
            "total_fee": float((ledger["fee"] * ledger["previous_equity"]).sum()),
            "total_spread": float((ledger["spread"] * ledger["previous_equity"]).sum()),
            "total_impact": float((ledger["impact"] * ledger["previous_equity"]).sum()),
        }
    )
    return result


def _simulate(
    prediction: dict[str, np.ndarray],
    indices: np.ndarray,
    processed: Path,
    config: dict,
    mode: str,
) -> tuple[pd.DataFrame, dict]:
    stats = read_json(processed / "stats.json")
    primary = int(config["data"]["primary_horizon_index"])
    target_scale = np.asarray(stats["target_scale"], dtype=float)[primary]
    price_prediction = prediction["mu"][:, :, primary] * target_scale
    target = prediction["target"][:, :, primary]
    mask = prediction["target_mask"][:, :, primary]
    realized_funding = np.nan_to_num(prediction["funding"], nan=0.0)
    liquidity = np.load(processed / "liquidity_5d.npy", mmap_mode="r")[indices]
    funding_cumulative = np.load(processed / "funding_cumulative.npy", mmap_mode="r")
    anchor_bar = np.load(processed / "anchor_bar.npy", mmap_mode="r")[indices]
    timestamps = np.load(processed / "timestamps.npy", mmap_mode="r")
    portfolio = config["portfolio"]
    total_cost = (
        float(portfolio["fee_bps"])
        + float(portfolio["half_spread_bps"])
        + float(portfolio["impact_bps"])
    ) / 1e4
    n_assets = len(stats["symbols"])
    previous = np.zeros(n_assets)
    last_realized_returns = np.zeros(n_assets)
    rows = []
    for row, anchor in enumerate(indices):
        valid = mask[row] & np.isfinite(price_prediction[row])
        ids = np.flatnonzero(valid)
        if len(ids) < 10:
            continue
        universe_size = min(int(portfolio["universe_size"]), len(ids))
        universe = ids[np.argsort(liquidity[row, ids])[-universe_size:]]
        selected_mask = np.zeros(n_assets, dtype=bool)
        selected_mask[universe] = True
        historical_position = max(0, int(anchor_bar[row]) - 288)
        historical_funding = (
            funding_cumulative[int(anchor_bar[row])] - funding_cumulative[historical_position]
        )
        if "funding_prediction" in prediction:
            funding_prediction = np.nan_to_num(prediction["funding_prediction"][row])
            expected_net = price_prediction[row].copy() - funding_prediction
        else:
            expected_net = price_prediction[row].copy() - historical_funding
        drift = 1.0 + np.nan_to_num(last_realized_returns)
        drifted = previous * drift
        scale = np.abs(drifted).sum()
        if scale > 1e-12:
            drifted = drifted / scale
        decision = optimize_portfolio(
            expected_net[universe],
            drifted[universe],
            selected_mask[universe],
            asset_cap=float(portfolio["max_asset_weight"]),
            max_gross=float(portfolio["max_gross"]),
            net_exposure=0.0,
            turnover_cost=total_cost,
            max_turnover=float(config["optimizer"]["max_turnover"]),
        )
        full_weights = np.zeros(n_assets)
        full_weights[universe] = decision.weights
        turnover = float(np.abs(full_weights - drifted).sum())
        gross_return = float(full_weights @ np.nan_to_num(target[row]))
        funding_return = -float(full_weights @ realized_funding[row])
        fee = turnover * float(portfolio["fee_bps"]) / 1e4
        spread = turnover * float(portfolio["half_spread_bps"]) / 1e4
        impact = turnover * float(portfolio["impact_bps"]) / 1e4
        entry = int(anchor_bar[row]) + 1
        exit_bar = entry + int(config["data"]["horizons_hours"][primary]) * 12
        rows.append(
            {
                "timestamp": pd.Timestamp(int(timestamps[entry]), unit="ms", tz="UTC"),
                "exit_timestamp": pd.Timestamp(int(timestamps[exit_bar]), unit="ms", tz="UTC"),
                "gross_return": gross_return,
                "funding_return": funding_return,
                "fee": fee,
                "spread": spread,
                "impact": impact,
                "net_return": gross_return + funding_return - fee - spread - impact,
                "turnover": turnover,
                "gross_exposure": float(np.abs(full_weights).sum()),
                "net_exposure": float(full_weights.sum()),
                "previous_equity": 0.0,
                "traded": turnover > 1e-10,
                "lp_solved": decision.solved,
            }
        )
        previous = full_weights
        # The previous decision's 24h return matures by the next decision time.
        last_realized_returns = np.nan_to_num(target[row])
    ledger = pd.DataFrame(rows)
    if not len(ledger):
        raise RuntimeError("No tradable optimizer intervals")
    ledger["previous_equity"] = float(config["portfolio"]["initial_equity"]) * np.concatenate(
        [[1.0], np.cumprod(1.0 + ledger["net_return"].to_numpy()[:-1])]
    )
    return ledger, _metrics(ledger, float(config["portfolio"]["initial_equity"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2.yaml")
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    processed = Path(config["paths"]["processed_dir"])
    with np.load(args.prediction, allow_pickle=False) as value:
        prediction = {key: value[key] for key in value.files}
    indices = np.load(processed / f"{args.split}_indices.npy")
    ledger, metrics = _simulate(prediction, indices, processed, config, "lp")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    ledger.to_parquet(output / f"{args.split}_lp_ledger.parquet")
    equity = float(config["portfolio"]["initial_equity"]) * np.cumprod(1.0 + ledger["net_return"].to_numpy())
    pd.DataFrame({"timestamp": ledger["exit_timestamp"], "equity": equity}).to_parquet(
        output / f"{args.split}_lp_equity.parquet"
    )
    write_json(
        output / f"{args.split}_lp_metrics.json",
        {
            "created_at": "UTC runtime",
            "split": args.split,
            "prediction": args.prediction,
            "optimizer": config.get("optimizer", {}),
            "metrics": metrics,
            "note": "Development replay using causal historical funding proxy; not an independent test.",
        },
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
