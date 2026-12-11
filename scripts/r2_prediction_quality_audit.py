from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fingot.utils import read_json, utc_now, write_json


def _rank_ic(score: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    values = []
    for row in range(len(score)):
        ids = np.flatnonzero(mask[row] & np.isfinite(score[row]) & np.isfinite(target[row]))
        if len(ids) < 8:
            continue
        ranks = pd.Series(score[row, ids]).rank().to_numpy()
        target_ranks = pd.Series(target[row, ids]).rank().to_numpy()
        if ranks.std() < 1e-12 or target_ranks.std() < 1e-12:
            continue
        values.append(float(np.corrcoef(ranks, target_ranks)[0, 1]))
    return float(np.mean(values)) if values else 0.0


def _pearson_ic(score: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(score) & np.isfinite(target)
    if valid.sum() < 100:
        return 0.0
    return float(np.corrcoef(score[valid], target[valid])[0, 1])


def _portfolio_diagnostics(
    score: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    liquidity: np.ndarray,
    universe_size: int,
) -> dict:
    daily_ics = []
    long_returns = []
    short_returns = []
    spreads = []
    sign_stabilities = []
    previous_signs = None
    for row in range(len(score)):
        valid = mask[row] & np.isfinite(score[row]) & np.isfinite(target[row])
        ids = np.flatnonzero(valid)
        if len(ids) < 8:
            previous_signs = None
            continue
        top_ids = ids[np.argsort(liquidity[row, ids])[-universe_size:]]
        if len(top_ids) < 8:
            previous_signs = None
            continue
        ranks = pd.Series(score[row, top_ids]).rank().to_numpy()
        target_ranks = pd.Series(target[row, top_ids]).rank().to_numpy()
        if ranks.std() > 1e-12 and target_ranks.std() > 1e-12:
            daily_ics.append(float(np.corrcoef(ranks, target_ranks)[0, 1]))
        k = max(2, len(top_ids) // 5)
        order = top_ids[np.argsort(score[row, top_ids])]
        long = order[-k:]
        short = order[:k]
        long_return = float(np.mean(target[row, long]))
        short_return = float(np.mean(target[row, short]))
        long_returns.append(long_return)
        short_returns.append(short_return)
        spreads.append(long_return - short_return)
        signs = np.sign(score[row, top_ids] - np.median(score[row, top_ids]))
        if previous_signs is not None:
            common = np.isfinite(signs) & np.isfinite(previous_signs)
            sign_stabilities.append(float(np.mean(signs[common] == previous_signs[common])))
        previous_signs = signs
    return {
        "days": len(daily_ics),
        "daily_rank_ic": float(np.mean(daily_ics)) if daily_ics else 0.0,
        "daily_rank_ic_ir": float(np.mean(daily_ics) / max(np.std(daily_ics), 1e-12)) if daily_ics else 0.0,
        "long_mean_return_bp": float(np.mean(long_returns) * 1e4) if long_returns else 0.0,
        "short_mean_return_bp": float(np.mean(short_returns) * 1e4) if short_returns else 0.0,
        "long_minus_short_bp": float(np.mean(spreads) * 1e4) if spreads else 0.0,
        "long_minus_short_hit_rate": float(np.mean(np.asarray(spreads) > 0)) if spreads else 0.0,
        "next_day_signal_sign_stability": float(np.mean(sign_stabilities)) if sign_stabilities else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--processed", default="artifacts/r2/processed_extended")
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    processed = Path(args.processed)
    stats = read_json(processed / "stats.json")
    with np.load(args.prediction, allow_pickle=False) as value:
        prediction = {key: value[key] for key in value.files}
    indices = prediction["index"]
    liquidity = np.load(processed / "liquidity_5d.npy", mmap_mode="r")[indices]
    universe_size = min(30, len(stats["symbols"]))
    payload = {"created_at": utc_now(), "prediction": args.prediction, "label": args.label, "scores": {}}
    for score_name in ("mu", "prior", "got"):
        score_rows = {}
        for horizon in range(prediction["target"].shape[-1]):
            score = prediction[score_name][:, :, horizon]
            target = prediction["target"][:, :, horizon]
            mask = prediction["target_mask"][:, :, horizon]
            score_rows[str(horizon)] = {
                "all_pearson_ic": _pearson_ic(score, target, mask),
                "all_daily_rank_ic": _rank_ic(score, target, mask),
                **_portfolio_diagnostics(score, target, mask, liquidity, universe_size),
            }
        primary = score_rows["2"]
        payload["scores"][score_name] = {
            "horizons": score_rows,
            "primary": primary,
        }
    write_json(Path(args.output), payload)
    print(json.dumps(payload["scores"], indent=2))


if __name__ == "__main__":
    main()
