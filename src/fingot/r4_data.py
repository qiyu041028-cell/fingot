from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .r3_eval import FastEconomicEvaluator
from .utils import load_config, read_json, utc_now, write_json


CHANNEL_NAMES = (
    "funding_3d_adaptive",
    "funding_7d_reversal",
    "low_vol_20d",
    "low_beta_liquidity",
)

FEEDBACK_FEATURES = (
    "global_ic_20d",
    "global_ic_5d",
    "global_net_bp_20d",
    "global_net_bp_5d",
    "asset_hit_20d",
    "asset_signed_relative_20d",
    "proxy_std_20d",
    "proxy_persistence_20d",
)


def _centered(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    count = mask.sum(axis=1, keepdims=True)
    mean = np.where(mask, values, 0.0).sum(axis=1, keepdims=True) / np.maximum(
        count,
        1,
    )
    return np.where(mask, values - mean, 0.0)


def _rank(values: np.ndarray) -> np.ndarray:
    result = np.zeros_like(values, dtype=np.float64)
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return result
    result[valid] = (
        pd.Series(values[valid]).rank(method="average").to_numpy()
        / (valid.sum() - 1)
        * 2.0
        - 1.0
    )
    return result


def _daily_from_r2(
    processed: Path,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    evaluator = FastEconomicEvaluator(processed, config)
    ids = evaluator.daily
    dates = evaluator.dates
    keep = dates < pd.Timestamp("2026-09-01", tz="UTC")
    ids = ids[keep]
    panel = evaluator.panel(ids)
    anchor_bar = np.load(processed / "anchor_bar.npy", mmap_mode="r")[ids]
    entry = anchor_bar + 1
    exit_ = entry + 24 * 12
    funding = np.asarray(
        evaluator.funding_cumulative[exit_],
        dtype=np.float64,
    ) - np.asarray(
        evaluator.funding_cumulative[entry],
        dtype=np.float64,
    )
    return {
        "anchor_time": panel.dates.asi8.astype(np.int64) // 1_000_000,
        "state": panel.state.astype(np.float32),
        "local": np.load(processed / "local_seq.npy", mmap_mode="r")[ids].astype(
            np.float32
        ),
        "code1": panel.code1.astype(np.int64),
        "code2": panel.code2.astype(np.int64),
        "residual": np.load(processed / "residual.npy", mmap_mode="r")[ids].astype(
            np.float32
        ),
        "target": panel.target.astype(np.float32),
        "target_mask": panel.target_mask.astype(bool),
        "liquidity": panel.liquidity.astype(np.float32),
        "asset_return": panel.asset_return.astype(np.float32),
        "funding": funding.astype(np.float32),
        "anchor_bar": anchor_bar.astype(np.int64),
        "entry_bar": entry.astype(np.int64),
        "exit_bar": exit_.astype(np.int64),
    }


def _daily_from_independent(
    independent: Path,
    stats: dict[str, Any],
) -> dict[str, np.ndarray]:
    with np.load(independent / "test_daily.npz", allow_pickle=False) as value:
        data = {key: value[key] for key in value.files}
    with np.load(independent / "market_test.npz", allow_pickle=False) as value:
        market = {key: value[key] for key in value.files}
    entry = data["entry_bar"]
    exit_ = data["exit_bar"]
    funding = (
        market["funding_cumulative"][exit_].astype(np.float64)
        - market["funding_cumulative"][entry].astype(np.float64)
    )
    asset_return = (
        market["bars"][exit_, :, 0].astype(np.float64)
        / market["bars"][entry, :, 0].astype(np.float64)
        - 1.0
    )
    return {
        "anchor_time": data["anchor_time"].astype(np.int64),
        "state": data["state_raw"].astype(np.float32),
        "local": data["local_seq"].astype(np.float32),
        "code1": data["code1"].astype(np.int64),
        "code2": data["code2"].astype(np.int64),
        "residual": data["residual"].astype(np.float32),
        "target": asset_return.astype(np.float32),
        "target_mask": data["target_mask"].astype(bool),
        "liquidity": data["liquidity"].astype(np.float32),
        "asset_return": asset_return.astype(np.float32),
        "funding": funding.astype(np.float32),
        "anchor_bar": data["anchor_bar"].astype(np.int64),
        "entry_bar": data["entry_bar"].astype(np.int64),
        "exit_bar": data["exit_bar"].astype(np.int64),
    }


def _proxy_channels(
    state: np.ndarray,
    state_mean: np.ndarray,
    state_scale: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    normalized = np.nan_to_num(
        (state - state_mean) / state_scale,
        nan=0.0,
        posinf=8.0,
        neginf=-8.0,
    ).clip(-8.0, 8.0)
    funding_3d = normalized[..., 14]
    funding_7d = normalized[..., 15]
    vol_20d = normalized[..., 9]
    beta = normalized[..., 16]
    liquidity = _rank(np.where(mask, state[..., 21], np.nan))
    proxies = np.stack(
        [
            _centered(funding_3d, mask),
            _centered(-funding_7d, mask),
            _centered(-vol_20d, mask),
            _centered(-0.65 * beta + 0.35 * liquidity, mask),
        ],
        axis=-1,
    )
    return proxies.astype(np.float32)


def _long_short_return(
    proxy: np.ndarray,
    target: np.ndarray,
    funding: np.ndarray,
    mask: np.ndarray,
    quantile: float,
    cost: float,
) -> float:
    ids = np.flatnonzero(mask & np.isfinite(proxy))
    if len(ids) < 10:
        return 0.0
    k = max(2, int(np.floor(len(ids) * quantile)))
    order = ids[np.argsort(proxy[ids])]
    short = order[:k]
    long = order[-k:]
    weights = np.zeros(proxy.shape[0], dtype=np.float64)
    weights[long] = 0.5 / k
    weights[short] = -0.5 / k
    return float(weights @ target - weights @ funding - cost)


def _feedback(
    proxies: np.ndarray,
    target: np.ndarray,
    funding: np.ndarray,
    mask: np.ndarray,
    quantile: float,
    cost: float,
    lookback: int = 20,
) -> np.ndarray:
    n_days, n_assets, n_channels = proxies.shape
    features = np.zeros(
        (n_days, n_assets, n_channels, len(FEEDBACK_FEATURES)),
        dtype=np.float32,
    )
    ic_series = np.zeros((n_days, n_channels), dtype=np.float64)
    net_series = np.zeros((n_days, n_channels), dtype=np.float64)
    hit_series = np.zeros((n_days, n_channels), dtype=np.float64)
    signed_series = np.zeros_like(proxies, dtype=np.float64)
    for day in range(n_days):
        valid = mask[day] & np.isfinite(target[day])
        if valid.sum() < 10:
            continue
        centered_target = target[day] - target[day, valid].mean()
        for channel in range(n_channels):
            proxy = proxies[day, :, channel]
            values = proxy[valid]
            target_values = centered_target[valid]
            if values.std() > 1e-12 and target_values.std() > 1e-12:
                ic_series[day, channel] = np.corrcoef(
                    values,
                    target_values,
                )[0, 1]
            net_series[day, channel] = _long_short_return(
                proxy,
                target[day],
                funding[day],
                valid,
                quantile,
                cost,
            )
            signs = np.sign(proxy) * np.sign(centered_target)
            hit_series[day, channel] = float(
                np.mean(signs[valid] > 0)
            )
            signed_series[day, :, channel] = np.where(
                valid,
                np.sign(proxy) * centered_target,
                0.0,
            )
    for day in range(n_days):
        start = max(0, day - lookback)
        start5 = max(0, day - 5)
        history = slice(start, day)
        history5 = slice(start5, day)
        if day == 0:
            continue
        for channel in range(n_channels):
            features[day, :, channel, 0] = (
                ic_series[history, channel].mean()
            )
            features[day, :, channel, 1] = (
                ic_series[history5, channel].mean()
            )
            features[day, :, channel, 2] = (
                net_series[history, channel].mean() * 1e4
            )
            features[day, :, channel, 3] = (
                net_series[history5, channel].mean() * 1e4
            )
            signs = np.sign(proxies[history, :, channel])
            valid_signs = mask[history] & (signs != 0)
            for asset in range(n_assets):
                local_sign = valid_signs[:, asset]
                if local_sign.sum():
                    features[day, asset, channel, 4] = (
                        hit_series[history, channel][local_sign].mean()
                    )
                    features[day, asset, channel, 5] = signed_series[
                        history,
                        asset,
                        channel,
                    ][local_sign].mean()
            features[day, :, channel, 6] = proxies[
                history,
                :,
                channel,
            ].std(axis=0).mean()
            signs_hist = np.sign(proxies[history, :, channel])
            features[day, :, channel, 7] = (
                signs_hist.mean(axis=0).__abs__().mean()
            )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def main() -> None:
    config = load_config("configs/r2.yaml")
    processed = Path("artifacts/r2/processed")
    independent = Path("artifacts/r3/independent")
    output = Path("artifacts/r4")
    output.mkdir(parents=True, exist_ok=True)
    stats = read_json(processed / "stats.json")
    r2 = _daily_from_r2(processed, config)
    r3 = _daily_from_independent(independent, stats)
    keys = tuple(r2)
    combined = {}
    for key in keys:
        combined[key] = np.concatenate([r2[key], r3[key]], axis=0)
    order = np.argsort(combined["anchor_time"])
    combined = {key: value[order] for key, value in combined.items()}
    proxy = _proxy_channels(
        combined["state"],
        np.asarray(stats["state_mean"]),
        np.asarray(stats["state_scale"]),
        combined["target_mask"],
    )
    feedback = _feedback(
        proxy,
        combined["target"],
        combined["funding"],
        combined["target_mask"],
        float(config["portfolio"]["long_short_quantile"]),
        float(
            config["portfolio"]["fee_bps"]
            + config["portfolio"]["half_spread_bps"]
            + config["portfolio"]["impact_bps"]
        )
        / 1e4,
    )
    combined["proxy"] = proxy
    combined["feedback"] = feedback
    np.savez_compressed(output / "daily.npz", **combined)
    write_json(
        output / "DATA_AUDIT.json",
        {
            "created_at": utc_now(),
            "days": int(len(combined["anchor_time"])),
            "start": pd.Timestamp(
                int(combined["anchor_time"][0]),
                unit="ms",
                tz="UTC",
            ).isoformat(),
            "end": pd.Timestamp(
                int(combined["anchor_time"][-1]),
                unit="ms",
                tz="UTC",
            ).isoformat(),
            "assets": int(combined["state"].shape[1]),
            "channels": list(CHANNEL_NAMES),
            "feedback_features": list(FEEDBACK_FEATURES),
            "feedback_lookback_days": 20,
            "feedback_uses_only_matured_previous_days": True,
            "synthetic_rows": 0,
        },
    )
    print(
        {
            "days": len(combined["anchor_time"]),
            "start": pd.Timestamp(
                int(combined["anchor_time"][0]),
                unit="ms",
                tz="UTC",
            ),
            "end": pd.Timestamp(
                int(combined["anchor_time"][-1]),
                unit="ms",
                tz="UTC",
            ),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()

