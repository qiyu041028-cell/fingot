from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import load_bars, load_funding
from .utils import sha256_file, to_local_path, utc_now, write_json


STATE_FEATURES = [
    "ret_1h",
    "ret_4h",
    "ret_12h",
    "ret_24h",
    "ret_72h",
    "ret_168h",
    "ret_720h",
    "vol_1d",
    "vol_5d",
    "vol_20d",
    "range_1d",
    "amount_z_5d",
    "amount_z_20d",
    "funding_1d",
    "funding_3d",
    "funding_7d",
    "beta_5d",
    "rel_strength_7d",
    "rel_strength_20d",
    "rank_lowvol_20d",
    "rank_lowfunding_7d",
    "rank_liquidity_5d",
    "rank_momentum_7d",
    "rank_lowbeta_5d",
    "market_dispersion_24h",
    "market_vol_5d",
    "market_funding_7d",
    "hour_sin",
    "hour_cos",
]

EDGE_FEATURES = [
    "corr_24h",
    "corr_7d",
    "leadlag_24h",
    "residual_corr_7d",
    "momentum_rank_diff",
    "log_vol_ratio",
    "funding_diff",
    "liquidity_diff",
]

LOCAL_FEATURES = [
    "log_return",
    "range",
    "intrabar_return",
    "amount_z_24",
    "volume_change",
    "market_residual",
]


def _rolling(series: np.ndarray, window: int, method: str) -> np.ndarray:
    frame = pd.DataFrame(series)
    rolling = getattr(frame.rolling(window, min_periods=window), method)()
    return rolling.to_numpy(dtype=np.float64)


def _rank(values: np.ndarray) -> np.ndarray:
    result = np.full(values.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return result
    ranks = pd.Series(values[valid]).rank(method="average").to_numpy()
    result[valid] = (ranks - 1.0) / (len(ranks) - 1.0) * 2.0 - 1.0
    return result


def _funding_cumulative(
    times: np.ndarray,
    rates: np.ndarray,
    target_ms: np.ndarray,
) -> np.ndarray:
    cumulative = np.concatenate([[0.0], np.cumsum(rates)])
    positions = np.searchsorted(times, target_ms, side="right")
    return cumulative[positions]


def load_panel(config: dict[str, Any]) -> dict[str, Any]:
    source = to_local_path(config["source"]["root"])
    price_dir = source / config["source"]["price_dir"]
    risk_dir = source / config["source"]["risk_dir"]
    symbols = list(config["source"]["symbols"])
    bars_by_symbol = {}
    funding_by_symbol = {}
    marks_by_symbol = {}
    source_rows = {}
    for symbol in symbols:
        bars_path = price_dir / f"{symbol}.npz"
        funding_path = risk_dir / f"{symbol}_funding.csv"
        bars = load_bars(bars_path)
        bars_by_symbol[symbol] = bars
        funding_by_symbol[symbol] = load_funding(funding_path)
        source_rows[symbol] = {
            "bars": str(bars_path),
            "bars_sha256": sha256_file(bars_path),
            "rows": int(len(bars)),
            "first": pd.Timestamp(int(bars[0, 0]), unit="ms", tz="UTC").isoformat(),
            "last": pd.Timestamp(int(bars[-1, 0]), unit="ms", tz="UTC").isoformat(),
            "funding": str(funding_path),
            "funding_sha256": sha256_file(funding_path),
            "funding_records": int(len(funding_by_symbol[symbol][0])),
        }
        mark_path = risk_dir / f"{symbol}_mark-price_1m.npz"
        if mark_path.exists():
            with np.load(mark_path, allow_pickle=False) as value:
                marks_by_symbol[symbol] = value["bars"].astype(np.float64)
        else:
            marks_by_symbol[symbol] = np.empty((0, 5), dtype=np.float64)
    full = [symbol for symbol, bars in bars_by_symbol.items() if len(bars) == 210240]
    if len(full) < 20:
        raise ValueError("Too few full-history assets for the R2 panel")
    timestamps = bars_by_symbol[full[0]][:, 0].astype(np.int64)
    for symbol in full[1:]:
        if not np.array_equal(bars_by_symbol[symbol][:, 0].astype(np.int64), timestamps):
            raise ValueError(f"Full-history timestamp mismatch: {symbol}")
    increment_rows = 0
    increment_dir_value = config["source"].get("increment_dir")
    if increment_dir_value:
        increment_dir = to_local_path(increment_dir_value)
        old_last = int(timestamps[-1])
        for symbol in symbols:
            folder = increment_dir / symbol
            with np.load(folder / "trade_5m.npz", allow_pickle=False) as value:
                new_bars = value["bars"].astype(np.float64)
            new_bars = new_bars[new_bars[:, 0].astype(np.int64) > old_last]
            bars_by_symbol[symbol] = np.concatenate([bars_by_symbol[symbol], new_bars], axis=0)
            old_time, old_rate = funding_by_symbol[symbol]
            with np.load(folder / "funding.npz", allow_pickle=False) as value:
                new_funding = value["events"].astype(np.float64)
            new_funding = new_funding[new_funding[:, 0].astype(np.int64) > old_time[-1]]
            all_time = np.concatenate([old_time, new_funding[:, 0].astype(np.int64)])
            all_rate = np.concatenate([old_rate, new_funding[:, 1]])
            order = np.argsort(all_time)
            all_time = all_time[order]
            all_rate = all_rate[order]
            unique = np.concatenate(([True], np.diff(all_time) > 0))
            funding_by_symbol[symbol] = (all_time[unique], all_rate[unique])
            with np.load(folder / "mark_5m.npz", allow_pickle=False) as value:
                new_marks = value["bars"].astype(np.float64)
            new_marks = new_marks[new_marks[:, 0].astype(np.int64) > old_last]
            marks_by_symbol[symbol] = np.concatenate([marks_by_symbol[symbol], new_marks], axis=0)
            increment_rows = max(increment_rows, len(new_bars))
        timestamps = np.concatenate(
            [timestamps, bars_by_symbol[full[0]][-increment_rows:, 0].astype(np.int64)]
        )
        for symbol in full[1:]:
            if not np.array_equal(bars_by_symbol[symbol][-increment_rows:, 0].astype(np.int64), timestamps[-increment_rows:]):
                raise ValueError(f"Increment timestamp mismatch: {symbol}")
    n_assets = len(symbols)
    bars = np.full((len(timestamps), n_assets, 6), np.nan, dtype=np.float32)
    present = np.zeros((len(timestamps), n_assets), dtype=bool)
    funding_cumulative = np.zeros((len(timestamps), n_assets), dtype=np.float32)
    funding_last = np.zeros((len(timestamps), n_assets), dtype=np.float32)
    marks = np.full((len(timestamps), n_assets, 4), np.nan, dtype=np.float32)
    for j, symbol in enumerate(symbols):
        raw = bars_by_symbol[symbol]
        positions = np.searchsorted(timestamps, raw[:, 0].astype(np.int64))
        valid = (positions < len(timestamps)) & (timestamps[np.minimum(positions, len(timestamps) - 1)] == raw[:, 0].astype(np.int64))
        selected = positions[valid]
        bars[selected, j] = raw[valid, 1:].astype(np.float32)
        present[selected, j] = True
        ftime, frate = funding_by_symbol[symbol]
        cumulative = _funding_cumulative(ftime, frate, timestamps)
        funding_cumulative[:, j] = cumulative.astype(np.float32)
        last_positions = np.searchsorted(ftime, timestamps, side="right") - 1
        funding_last[:, j] = np.where(
            last_positions >= 0,
            frate[np.maximum(last_positions, 0)],
            0.0,
        )
        mark_raw = marks_by_symbol[symbol]
        mark_positions = np.searchsorted(timestamps, mark_raw[:, 0].astype(np.int64), side="right") - 1
        mark_valid = mark_positions >= 0
        mark_positions = mark_positions[mark_valid]
        mark_raw_valid = mark_raw[mark_valid]
        fresh = (
            mark_raw_valid[:, 0].astype(np.int64) - timestamps[mark_positions] <= 300_000
        )
        marks[mark_positions[fresh], j] = mark_raw_valid[fresh, 1:].astype(np.float32)
    audit = {
        "created_at": utc_now(),
        "symbols": symbols,
        "assets": n_assets,
        "full_history_assets": len(full),
        "lagged_assets": [symbol for symbol in symbols if symbol not in full],
        "rows_per_full_asset": int(len(timestamps)),
        "common_first": pd.Timestamp(int(timestamps[0]), unit="ms", tz="UTC").isoformat(),
        "common_last": pd.Timestamp(int(timestamps[-1]), unit="ms", tz="UTC").isoformat(),
        "synthetic_price_rows": 0,
        "increment_dir": str(to_local_path(increment_dir_value)) if increment_dir_value else None,
        "increment_new_rows_per_full_asset": int(increment_rows),
        "source": source_rows,
    }
    return {
        "timestamps": timestamps,
        "symbols": symbols,
        "bars": bars,
        "present": present,
        "funding_cumulative": funding_cumulative,
        "funding_last": funding_last,
        "marks": marks,
        "audit": audit,
    }


def build_local_features(panel: dict[str, Any]) -> np.ndarray:
    bars = panel["bars"]
    open_ = bars[..., 0].astype(np.float64)
    high = bars[..., 1].astype(np.float64)
    low = bars[..., 2].astype(np.float64)
    close = bars[..., 3].astype(np.float64)
    volume = bars[..., 4].astype(np.float64)
    amount = bars[..., 5].astype(np.float64)
    log_ret = np.zeros_like(close)
    log_ret[1:] = np.log(close[1:] / close[:-1])
    log_ret[~np.isfinite(log_ret)] = 0.0
    market = np.nanmean(log_ret, axis=1, keepdims=True)
    log_amount = np.log1p(np.maximum(amount, 0.0))
    amount_mean = _rolling(log_amount, 24, "mean")
    amount_std = _rolling(log_amount, 24, "std")
    features = np.stack(
        [
            log_ret,
            (high - low) / np.maximum(close, 1e-12),
            close / np.maximum(open_, 1e-12) - 1.0,
            (log_amount - amount_mean) / np.maximum(amount_std, 1e-8),
            np.log1p(np.maximum(volume, 0.0))
            - np.log1p(pd.DataFrame(volume).shift(1).to_numpy()),
            log_ret - market,
        ],
        axis=-1,
    )
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features.astype(np.float32)


def build_anchor_features(
    panel: dict[str, Any],
    config: dict[str, Any],
    anchor_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bars = panel["bars"]
    present = panel["present"]
    open_ = bars[..., 0].astype(np.float64)
    close = bars[..., 3].astype(np.float64)
    high = bars[..., 1].astype(np.float64)
    low = bars[..., 2].astype(np.float64)
    amount = bars[..., 5].astype(np.float64)
    log_ret = np.zeros_like(close)
    log_ret[1:] = np.log(close[1:] / close[:-1])
    market = np.nanmean(log_ret, axis=1, keepdims=True)

    def trailing_return(hours: int) -> np.ndarray:
        lag = hours * 12
        values = np.full_like(close, np.nan, dtype=np.float64)
        values[lag:] = np.log(close[lag:] / close[:-lag])
        return values

    returns = {hours: trailing_return(hours) for hours in (1, 4, 12, 24, 72, 168, 720)}
    vol_1d = _rolling(log_ret, 288, "std")
    vol_5d = _rolling(log_ret, 5 * 288, "std")
    vol_20d = _rolling(log_ret, 20 * 288, "std")
    range_1d = _rolling((high - low) / np.maximum(close, 1e-12), 288, "mean")
    log_amount = np.log1p(np.maximum(amount, 0.0))
    amount_mean_5d = _rolling(log_amount, 5 * 288, "mean")
    amount_std_5d = _rolling(log_amount, 5 * 288, "std")
    amount_z_5d = (log_amount - amount_mean_5d) / np.maximum(amount_std_5d, 1e-8)
    amount_mean_20d = _rolling(log_amount, 20 * 288, "mean")
    amount_std_20d = _rolling(log_amount, 20 * 288, "std")
    amount_z_20d = (log_amount - amount_mean_20d) / np.maximum(amount_std_20d, 1e-8)
    dollar_volume_5d = _rolling(amount, 5 * 288, "mean")

    market_series = pd.Series(market[:, 0])
    returns_df = pd.DataFrame(log_ret)
    covariance = returns_df.rolling(5 * 288, min_periods=5 * 288).cov(market_series).to_numpy()
    market_var = market_series.rolling(5 * 288, min_periods=5 * 288).var().to_numpy()
    beta_5d = covariance / np.maximum(market_var[:, None], 1e-12)
    market_return_7d = np.nanmean(returns[168], axis=1)
    market_return_20d = np.nanmean(returns[720], axis=1)
    rel_strength_7d = returns[168] - market_return_7d[:, None]
    rel_strength_20d = returns[720] - market_return_20d[:, None]

    cumulative = panel["funding_cumulative"]
    funding_1d = np.zeros_like(close)
    funding_3d = np.zeros_like(close)
    funding_7d = np.zeros_like(close)
    funding_1d[288:] = cumulative[288:] - cumulative[:-288]
    funding_3d[3 * 288 :] = cumulative[3 * 288 :] - cumulative[:-3 * 288]
    funding_7d[7 * 288 :] = cumulative[7 * 288 :] - cumulative[:-7 * 288]

    n_anchor = len(anchor_index)
    n_assets = len(panel["symbols"])
    state = np.full((n_anchor, n_assets, len(STATE_FEATURES)), np.nan, dtype=np.float64)
    for h, index in enumerate(anchor_index):
        x = np.stack(
            [
                returns[1][index],
                returns[4][index],
                returns[12][index],
                returns[24][index],
                returns[72][index],
                returns[168][index],
                returns[720][index],
                vol_1d[index],
                vol_5d[index],
                vol_20d[index],
                range_1d[index],
                amount_z_5d[index],
                amount_z_20d[index],
                funding_1d[index],
                funding_3d[index],
                funding_7d[index],
                beta_5d[index],
                rel_strength_7d[index],
                rel_strength_20d[index],
                _rank(-vol_20d[index]),
                _rank(-funding_7d[index]),
                _rank(dollar_volume_5d[index]),
                _rank(returns[168][index]),
                _rank(-beta_5d[index]),
            ],
            axis=-1,
        )
        valid = np.isfinite(returns[24][index]) & present[index]
        dispersion = np.nanstd(returns[24][index][valid])
        market_vol = np.nanmean(vol_5d[index][valid])
        market_funding = np.nanmean(funding_7d[index][valid])
        hour = pd.Timestamp(int(panel["timestamps"][index]), unit="ms", tz="UTC").hour
        state[h] = np.column_stack(
            [
                x,
                np.full(n_assets, dispersion),
                np.full(n_assets, market_vol),
                np.full(n_assets, market_funding),
                np.full(n_assets, np.sin(2.0 * np.pi * hour / 24.0)),
                np.full(n_assets, np.cos(2.0 * np.pi * hour / 24.0)),
            ]
        )
    anchor_time = panel["timestamps"][anchor_index]
    return state.astype(np.float32), funding_7d[anchor_index].astype(np.float32), dollar_volume_5d[anchor_index].astype(np.float32), anchor_time


def build_targets(
    panel: dict[str, Any],
    anchor_index: np.ndarray,
    horizons_hours: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    bars = panel["bars"]
    present = panel["present"]
    open_ = bars[..., 0].astype(np.float64)
    n_anchor = len(anchor_index)
    n_assets = len(panel["symbols"])
    targets = np.full((n_anchor, n_assets, len(horizons_hours)), np.nan, dtype=np.float32)
    masks = np.zeros((n_anchor, n_assets, len(horizons_hours)), dtype=bool)
    for j, hours in enumerate(horizons_hours):
        entry = anchor_index + 1
        exit_ = entry + hours * 12
        valid = exit_ < len(panel["timestamps"])
        safe_entry = np.minimum(entry, len(open_) - 1)
        safe_exit = np.minimum(exit_, len(open_) - 1)
        values = open_[safe_exit, :] / open_[safe_entry, :] - 1.0
        asset_valid = (
            present[anchor_index, :]
            & present[safe_entry, :]
            & present[safe_exit, :]
        )
        targets[:, :, j] = np.where(valid[:, None] & asset_valid, values, np.nan)
        masks[:, :, j] = valid[:, None] & asset_valid & np.isfinite(targets[:, :, j])
    return targets, masks


def correlation_from_returns(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0, keepdims=True)
    norms = np.sqrt((centered * centered).sum(axis=0))
    denominator = np.maximum(norms[:, None] * norms[None, :], 1e-12)
    result = (centered.T @ centered) / denominator
    result[norms <= 1e-12, :] = 0.0
    result[:, norms <= 1e-12] = 0.0
    return np.clip(result, -1.0, 1.0)


def build_graphs(
    panel: dict[str, Any],
    anchor_index: np.ndarray,
    state: np.ndarray,
    output_path: Path,
    graph_hours: int,
) -> None:
    timestamps = panel["timestamps"]
    close = panel["bars"][..., 3].astype(np.float64)
    hourly_returns = np.full((len(anchor_index), close.shape[1]), np.nan, dtype=np.float64)
    for h, index in enumerate(anchor_index):
        if index >= 12:
            hourly_returns[h] = np.log(close[index] / close[index - 12])
    shape = (len(anchor_index), close.shape[1], close.shape[1], len(EDGE_FEATURES))
    graph = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float16, shape=shape)
    momentum_index = STATE_FEATURES.index("rank_momentum_7d")
    volatility_index = STATE_FEATURES.index("vol_5d")
    funding_index = STATE_FEATURES.index("funding_7d")
    liquidity_index = STATE_FEATURES.index("rank_liquidity_5d")
    for h in range(len(anchor_index)):
        start = max(0, h - graph_hours + 1)
        recent = np.nan_to_num(hourly_returns[start : h + 1], nan=0.0)
        if len(recent) < 24:
            continue
        corr_7d = correlation_from_returns(recent)
        recent_24 = recent[-24:]
        corr_24 = correlation_from_returns(recent_24)
        if len(recent) >= 2:
            source = recent[:-1]
            target = recent[1:]
            source_centered = source - source.mean(axis=0, keepdims=True)
            target_centered = target - target.mean(axis=0, keepdims=True)
            source_norm = np.sqrt((source_centered * source_centered).sum(axis=0))
            target_norm = np.sqrt((target_centered * target_centered).sum(axis=0))
            leadlag = (source_centered.T @ target_centered) / np.maximum(
                source_norm[:, None] * target_norm[None, :],
                1e-12,
            )
        else:
            leadlag = np.zeros_like(corr_7d)
        market = recent.mean(axis=1, keepdims=True)
        residual = recent - market
        residual_corr = correlation_from_returns(residual)
        momentum = state[h, :, momentum_index]
        volatility = state[h, :, volatility_index]
        funding = state[h, :, funding_index]
        liquidity = state[h, :, liquidity_index]
        graph[h, :, :, 0] = corr_24
        graph[h, :, :, 1] = corr_7d
        graph[h, :, :, 2] = np.clip(leadlag, -1.0, 1.0)
        graph[h, :, :, 3] = residual_corr
        graph[h, :, :, 4] = momentum[None, :] - momentum[:, None]
        graph[h, :, :, 5] = np.log(np.maximum(volatility[None, :], 1e-8) / np.maximum(volatility[:, None], 1e-8))
        graph[h, :, :, 6] = funding[None, :] - funding[:, None]
        graph[h, :, :, 7] = liquidity[None, :] - liquidity[:, None]
    graph.flush()


@dataclass
class SplitIndex:
    name: str
    indices: np.ndarray
    start: str
    end: str


def make_split_indices(
    anchor_time_ms: np.ndarray,
    config: dict[str, Any],
) -> dict[str, SplitIndex]:
    anchor_time = pd.to_datetime(anchor_time_ms, unit="ms", utc=True)
    result = {}
    for name, (start, end) in config["data"]["splits"].items():
        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts = pd.Timestamp(end, tz="UTC")
        mask = (anchor_time >= start_ts) & (anchor_time < end_ts)
        indices = np.flatnonzero(mask)
        if name == "train":
            stride = max(1, int(config["data"]["train_stride_hours"]))
            regular = indices[::stride]
            # Keep dense prediction anchors while adding the daily decision
            # rows used by the economic objective.  The latter must be drawn
            # from the same causal training interval, not appended from a
            # later split.
            rebalance = indices[anchor_time[indices].hour == 23]
            indices = np.unique(np.concatenate([regular, rebalance]))
            indices.sort()
        else:
            stride = max(1, int(config["data"]["evaluation_stride_hours"]))
            if stride == 24:
                indices = indices[anchor_time[indices].hour == 23]
            else:
                indices = indices[::stride]
        result[name] = SplitIndex(
            name=name,
            indices=indices,
            start=start,
            end=end,
        )
    return result

