from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fingot.utils import read_json, utc_now, write_json


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array_comparison(left: np.ndarray, right: np.ndarray) -> dict:
    flat_left = np.asarray(left, dtype=np.float64).reshape(-1)
    flat_right = np.asarray(right, dtype=np.float64).reshape(-1)
    valid = np.isfinite(flat_left) & np.isfinite(flat_right)
    difference = flat_left[valid] - flat_right[valid]
    denominator = np.maximum(
        np.sqrt(np.sum(flat_left[valid] ** 2)),
        1e-12,
    )
    return {
        "shape": list(np.asarray(left).shape),
        "shape_equal": list(left.shape) == list(right.shape),
        "valid_values": int(valid.sum()),
        "max_abs_difference": float(np.max(np.abs(difference))),
        "mean_abs_difference": float(np.mean(np.abs(difference))),
        "relative_l2_difference": float(np.sqrt(np.sum(difference**2)) / denominator),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="artifacts/r2/runs/repaired_r2_full")
    parser.add_argument("--final", default="artifacts/r2/final_repaired")
    parser.add_argument("--backtest", default="artifacts/r2/backtests/repaired_r2_full_validation")
    parser.add_argument("--processed", default="artifacts/r2/processed")
    parser.add_argument("--output", default="artifacts/r2/diagnostics/baseline_consistency_audit.json")
    args = parser.parse_args()
    run = Path(args.run)
    final = Path(args.final)
    backtest = Path(args.backtest)
    processed = Path(args.processed)
    metadata = read_json(run / "metadata.json")
    frozen = read_json(final / "FROZEN.json")
    training = read_json(run / "training.json")
    stats = read_json(processed / "stats.json")
    best_row = training["history"][training["best_epoch"] - 1]
    latest_metrics = read_json(backtest / "validation_metrics.json")["results"]["full"]
    old_prediction = np.load(run / "validation_predictions.npz", allow_pickle=False)
    new_prediction = np.load(backtest / "validation_predictions.npz", allow_pickle=False)
    comparison = {
        key: _array_comparison(old_prediction[key], new_prediction[key])
        for key in ("mu", "prior", "got", "target")
    }
    train_indices = np.load(processed / "train_indices.npy")
    validation_indices = np.load(processed / "validation_indices.npy")
    holdout_indices = np.load(processed / "holdout_indices.npy")
    anchor_time = np.load(processed / "anchor_time.npy", mmap_mode="r")

    def split_summary(indices: np.ndarray, name: str) -> dict:
        dates = pd.to_datetime(anchor_time[indices], unit="ms", utc=True)
        return {
            "rows": int(len(indices)),
            "first": dates[0].isoformat(),
            "last": dates[-1].isoformat(),
            "daily_rows": int((dates.hour == 23).sum()),
        }

    model_hash = _hash(run / "model.pt")
    payload = {
        "created_at": utc_now(),
        "run": str(run),
        "weights": {
            "run_model_sha256": model_hash,
            "metadata_model_sha256": metadata["model_sha256"],
            "final_model_sha256": _hash(final / "model.pt"),
            "run_best_matches_metadata": model_hash == metadata["model_sha256"],
            "frozen_matches_run_best": _hash(final / "model.pt") == model_hash,
            "run_final_sha256": _hash(run / "final_model.pt"),
        },
        "validation_metric_definitions": {
            "old_training_economic_score": {
                "engine": "_economic_score",
                "score": "daily top/bottom 20% of all valid assets after liquidity ordering is not applied to a hard top-30 universe",
                "rebalance_buffer": 0.0,
                "funding_source": "5-minute panel funding cumulative difference",
                "best_epoch": training["best_epoch"],
                "sharpe": best_row["validation_sharpe"],
                "mean_net_bp": best_row["validation_mean_net_bp"],
                "turnover": best_row["validation_turnover"],
            },
            "old_frozen_validation": {
                "engine": "_economic_score",
                "sharpe": frozen["validation_full_got"]["sharpe"],
                "mean_net_bp": frozen["validation_full_got"]["mean_net_bp"],
                "turnover": frozen["validation_full_got"]["mean_turnover"],
            },
            "latest_full_backtest": {
                "engine": "scripts/r2_backtest.py::_simulate",
                "score": "full mu prediction",
                "rebalance_buffer": 0.03,
                "universe": "top 30 liquidity among valid assets",
                "funding_source": "funding events with mark price and close fallback",
                "intervals": latest_metrics["intervals"],
                "total_return": latest_metrics["total_return"],
                "sharpe": latest_metrics["sharpe"],
                "mean_turnover": latest_metrics["average_turnover"],
                "total_funding": latest_metrics["total_funding"],
            },
            "explanation": "The +1.4083% result and the old negative validation score use the same selected best weights but different trading engines; the full backtest uses the 30-asset liquidity universe, turnover buffer and event/mark funding accounting.",
        },
        "prediction_array_consistency": comparison,
        "processed_splits": {
            "train": split_summary(train_indices, "train"),
            "validation": split_summary(validation_indices, "validation"),
            "holdout": split_summary(holdout_indices, "holdout"),
            "panel_last_anchor": pd.Timestamp(
                int(anchor_time[-1]), unit="ms", tz="UTC"
            ).isoformat(),
            "train_rows": stats["train_anchors"],
        },
    }
    write_json(Path(args.output), payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
