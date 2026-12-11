from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fingot.portfolio_optimizer import optimize_portfolio
from fingot.utils import load_config, read_json, write_json


def _calibration(predicted: np.ndarray, actual: np.ndarray, valid: np.ndarray) -> dict:
    values = []
    for row in range(predicted.shape[0]):
        ids = np.flatnonzero(valid[row] & np.isfinite(predicted[row]) & np.isfinite(actual[row]))
        if len(ids) < 8:
            continue
        order = ids[np.argsort(predicted[row, ids])]
        groups = np.array_split(order, 5)
        for bin_id, group in enumerate(groups):
            values.append(
                {
                    "bin": bin_id,
                    "predicted": float(np.mean(predicted[row, group])),
                    "actual": float(np.mean(actual[row, group])),
                }
            )
    frame = pd.DataFrame(values)
    result = {}
    for bin_id, group in frame.groupby("bin"):
        result[f"q{int(bin_id) + 1}"] = {
            "mean_predicted_bp": float(group["predicted"].mean() * 1e4),
            "mean_actual_bp": float(group["actual"].mean() * 1e4),
            "mean_absolute_error_bp": float(np.mean(np.abs(group["predicted"] - group["actual"])) * 1e4),
            "bias_bp": float((group["predicted"] - group["actual"]).mean() * 1e4),
        }
    pooled = frame.groupby("bin").mean(numeric_only=True)
    correlation = np.corrcoef(pooled["predicted"], pooled["actual"])[0, 1]
    result["pooled_pearson_ic"] = float(correlation) if np.isfinite(correlation) else 0.0
    return result


def _portfolio(
    predicted_net: np.ndarray,
    realized_net: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray,
    liquidity: np.ndarray,
    config: dict,
    oracle: bool,
) -> tuple[pd.DataFrame, dict]:
    portfolio = config["portfolio"]
    total_cost = (portfolio["fee_bps"] + portfolio["half_spread_bps"] + portfolio["impact_bps"]) / 1e4
    n_assets = target.shape[1]
    previous = np.zeros(n_assets)
    last_realized_returns = np.zeros(n_assets)
    rows = []
    statuses = []
    for row in range(target.shape[0]):
        valid = target_mask[row] & np.isfinite(predicted_net[row]) & np.isfinite(realized_net[row])
        ids = np.flatnonzero(valid)
        if len(ids) < 10:
            continue
        top_ids = ids[np.argsort(liquidity[row, ids])[-int(portfolio["universe_size"]):]]
        drifted = previous * (1.0 + np.nan_to_num(last_realized_returns))
        scale = np.abs(drifted).sum()
        drifted = drifted / scale if scale > 1e-12 else drifted
        prior_nonzero = np.abs(drifted) > 1e-10
        tradable = np.zeros(n_assets, dtype=bool)
        tradable[top_ids] = True
        tradable |= prior_nonzero
        forced_zero = prior_nonzero & ~tradable[top_ids] if False else prior_nonzero & ~np.isin(np.arange(n_assets), top_ids)
        score = realized_net[row] if oracle else predicted_net[row]
        decision = optimize_portfolio(
            score,
            drifted,
            tradable,
            portfolio["max_asset_weight"],
            portfolio["max_gross"],
            0.0,
            total_cost,
            config["optimizer"]["max_turnover"],
            forced_zero,
        )
        statuses.append(decision.status)
        actual_cost = total_cost * np.abs(decision.weights - drifted).sum()
        objective = float(score @ decision.weights - actual_cost)
        realized_objective = float(realized_net[row] @ decision.weights - actual_cost)
        rows.append(
            {
                "objective": objective,
                "realized_objective": realized_objective,
                "decision_regret": objective - realized_objective,
                "turnover": decision.turnover,
                "gross": decision.gross,
                "net": decision.net,
                "solved": decision.solved,
                "status": decision.status,
                "price_return": float(target[row] @ decision.weights),
                "funding_return": -float(realized_net[row] @ decision.weights) + float(target[row] @ decision.weights),
            }
        )
        previous = decision.weights
        last_realized_returns = np.nan_to_num(target[row])
    frame = pd.DataFrame(rows)
    result = {
        "intervals": int(len(frame)),
        "lp_solved_fraction": float(frame["solved"].mean()),
        "mean_predicted_objective_bp": float(frame["objective"].mean() * 1e4),
        "mean_realized_objective_bp": float(frame["realized_objective"].mean() * 1e4),
        "total_realized_objective_bp": float(frame["realized_objective"].sum() * 1e4),
        "mean_decision_regret_bp": float(frame["decision_regret"].mean() * 1e4),
        "mean_turnover": float(frame["turnover"].mean()),
        "mean_gross": float(frame["gross"].mean()),
        "mean_net": float(frame["net"].mean()),
        "zero_traded_fraction": float((frame["turnover"] <= 1e-10).mean()),
        "oracle_only_is_not_backtest": True,
    }
    return frame, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--processed", default="artifacts/r2/processed_extended")
    parser.add_argument("--config", default="configs/r2_round9_dynamic.yaml")
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config("configs/r2_round9_dynamic.yaml")
    processed = Path(args.processed)
    stats = read_json(processed / "stats.json")
    with np.load(args.prediction, allow_pickle=False) as value:
        prediction = {key: value[key] for key in value.files}
    primary = int(config["data"]["primary_horizon_index"])
    target_scale = float(stats["target_scale"][primary])
    price_prediction = prediction["mu"][:, :, primary] * target_scale
    actual_price = prediction["target"][:, :, primary]
    funding_prediction = prediction.get("funding_prediction", np.zeros_like(price_prediction))
    realized_funding = np.nan_to_num(prediction["funding"])
    predicted_net = price_prediction - funding_prediction
    realized_net = np.nan_to_num(actual_price - realized_funding)
    valid = prediction["target_mask"][:, :, primary]
    liquidity = np.load(processed / "liquidity_5d.npy", mmap_mode="r")[prediction["index"]]
    payload = {
        "created_at": "UTC runtime",
        "label": args.label,
        "prediction": args.prediction,
        "price_calibration": _calibration(price_prediction, actual_price, valid),
        "funding_calibration": _calibration(funding_prediction, realized_funding, valid),
        "net_calibration": _calibration(predicted_net, realized_net, valid),
    }
    long_returns = []
    short_returns = []
    spreads = []
    for row in range(actual_price.shape[0]):
        ids = np.flatnonzero(valid[row])
        if len(ids) < 10:
            continue
        top_ids = ids[np.argsort(liquidity[row, ids])[-int(config["portfolio"]["universe_size"]):]]
        order = top_ids[np.argsort(price_prediction[row, top_ids])]
        k = max(2, len(order) // 5)
        long_returns.append(float(np.mean(actual_price[row, order[-k:]])))
        short_returns.append(float(np.mean(actual_price[row, order[:k]])))
        spreads.append(long_returns[-1] - short_returns[-1])
    payload["long_short_price"] = {
        "long_mean_bp": float(np.mean(long_returns) * 1e4),
        "short_mean_bp": float(np.mean(short_returns) * 1e4),
        "long_minus_short_bp": float(np.mean(spreads) * 1e4),
        "long_hit_rate": float(np.mean(np.asarray(long_returns) > 0)),
    }
    predicted_ledger, predicted_result = _portfolio(
        predicted_net, realized_net, actual_price, valid, liquidity, config, False
    )
    oracle_ledger, oracle_result = _portfolio(
        realized_net, realized_net, actual_price, valid, liquidity, config, True
    )
    predicted_ledger.to_parquet(Path(args.output).with_suffix(".predicted_ledger.parquet"))
    oracle_ledger.to_parquet(Path(args.output).with_suffix(".oracle_ledger.parquet"))
    payload["predicted_lp"] = predicted_result
    payload["true_oracle_upper_bound"] = oracle_result
    payload["note"] = "Oracle is diagnostic only and is not used as an actual trading decision."
    write_json(Path(args.output), payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
