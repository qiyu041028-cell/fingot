from __future__ import annotations

from dataclasses import dataclass

import numpy as np


NODE_FEATURES = [
    "bar_return",
    "realized_vol_24",
    "realized_vol_96",
    "range",
    "amount_z_96",
    "momentum_24",
    "market_beta_96",
    "relative_strength_24",
    "funding_bp",
]

EDGE_FEATURES = [
    "return_correlation_96",
    "lead_lag_correlation",
    "lead_lag_scaled",
    "residual_correlation_96",
    "momentum_difference",
    "log_volatility_ratio",
    "liquidity_ratio",
]


@dataclass(frozen=True)
class PreparedSplit:
    x_seq: np.ndarray
    graph: np.ndarray
    y: np.ndarray
    timestamps: np.ndarray
    anchor_index: np.ndarray
    entry_index: np.ndarray
    exit_index: np.ndarray
    state_features: np.ndarray


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(values, np.nan, dtype=np.float64)
    if len(values) < window:
        return out
    cumulative = np.cumsum(values, axis=0, dtype=np.float64)
    out[window - 1] = cumulative[window - 1] / window
    out[window:] = (cumulative[window:] - cumulative[:-window]) / window
    return out


def _rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    mean = _rolling_mean(values, window)
    mean_sq = _rolling_mean(values * values, window)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))


def build_node_features(panel: np.ndarray, funding_bp: np.ndarray) -> dict[str, np.ndarray]:
    open_price = panel[..., 0]
    high = panel[..., 1]
    low = panel[..., 2]
    close = panel[..., 3]
    amount = panel[..., 5]
    returns = np.zeros_like(close, dtype=np.float64)
    returns[1:] = np.log(close[1:] / close[:-1])
    market = returns.mean(axis=1, keepdims=True)
    vol24 = _rolling_std(returns, 24)
    vol96 = _rolling_std(returns, 96)
    ret_mean_24 = _rolling_mean(returns, 24)
    market_mean_24 = ret_mean_24.mean(axis=1, keepdims=True)
    range_feature = (high - low) / np.maximum(close, 1e-12)
    log_amount = np.log1p(np.maximum(amount, 0.0))
    amount_mean = _rolling_mean(log_amount, 96)
    amount_std = _rolling_std(log_amount, 96)
    amount_z = (log_amount - amount_mean) / np.maximum(amount_std, 1e-8)
    momentum = np.log(close / np.roll(close, 24, axis=0))
    momentum[:24] = 0.0
    market_momentum = momentum.mean(axis=1, keepdims=True)

    cov = _rolling_mean(returns * market, 96) - _rolling_mean(returns, 96) * _rolling_mean(market, 96)
    var = _rolling_mean(market * market, 96) - _rolling_mean(market, 96) ** 2
    beta = cov / np.maximum(var, 1e-12)
    residual = returns - beta * market

    features = np.stack(
        [
            returns,
            vol24,
            vol96,
            range_feature,
            amount_z,
            momentum,
            beta,
            momentum - market_momentum,
            funding_bp,
        ],
        axis=-1,
    )
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return {
        "features": features,
        "returns": returns.astype(np.float32),
        "residual_returns": residual.astype(np.float32),
        "open": open_price.astype(np.float64),
        "close": close.astype(np.float64),
    }


def _correlation_matrix(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0, keepdims=True)
    norm = np.sqrt((centered * centered).sum(axis=0))
    denominator = np.maximum(norm[:, None] * norm[None, :], 1e-12)
    return np.clip((centered.T @ centered) / denominator, -1.0, 1.0)


def _lead_lag(returns: np.ndarray, lags: tuple[int, ...] = (1, 3, 6)) -> tuple[np.ndarray, np.ndarray]:
    candidates = []
    for lag in lags:
        source = returns[:-lag]
        target = returns[lag:]
        src = source - source.mean(axis=0, keepdims=True)
        dst = target - target.mean(axis=0, keepdims=True)
        src_norm = np.maximum(np.sqrt((src * src).sum(axis=0)), 1e-12)
        dst_norm = np.maximum(np.sqrt((dst * dst).sum(axis=0)), 1e-12)
        corr = (src.T @ dst) / (src_norm[:, None] * dst_norm[None, :])
        candidates.append(np.clip(corr, -1.0, 1.0))
    stack = np.stack(candidates, axis=0)
    which = np.argmax(np.abs(stack), axis=0)
    selected = np.take_along_axis(stack, which[None], axis=0)[0]
    return selected, (which + 1) / (max(lags) + 1)


def build_graph(context: np.ndarray, returns: np.ndarray, residual_returns: np.ndarray) -> np.ndarray:
    corr = _correlation_matrix(returns)
    residual_corr = _correlation_matrix(residual_returns)
    lead_lag, scaled_lag = _lead_lag(returns)
    momentum = context[-1, :, 5]
    log_vol = np.log(np.maximum(context[-1, :, 2], 1e-6))
    liquidity = context[-1, :, 4]
    diag = np.eye(len(context[-1]), dtype=bool)
    graph = np.stack(
        [
            corr,
            lead_lag,
            scaled_lag,
            residual_corr,
            momentum[None, :] - momentum[:, None],
            log_vol[None, :] - log_vol[:, None],
            liquidity[None, :] - liquidity[:, None],
        ],
        axis=-1,
    ).astype(np.float32)
    graph[diag, 1:] = 0.0
    graph[diag, 0] = 1.0
    return np.nan_to_num(graph, nan=0.0, posinf=0.0, neginf=0.0)


def create_split(
    features: np.ndarray,
    returns: np.ndarray,
    residual_returns: np.ndarray,
    open_price: np.ndarray,
    timestamps: np.ndarray,
    anchor_indices: np.ndarray,
    context_bars: int,
    horizon_bars: int,
) -> PreparedSplit:
    if not len(anchor_indices):
        raise ValueError("No anchors available for split")
    offsets = np.arange(-context_bars + 1, 1, dtype=np.int64)
    windows = anchor_indices[:, None] + offsets[None, :]
    x_seq = features[windows].transpose(0, 2, 1, 3).copy()
    graphs = []
    for anchor in anchor_indices:
        start = int(anchor) - context_bars + 1
        stop = int(anchor) + 1
        graphs.append(build_graph(features[start:stop], returns[start:stop], residual_returns[start:stop]))
    graph = np.stack(graphs).astype(np.float32)
    entry = anchor_indices + 1
    exit_ = entry + horizon_bars
    y = (open_price[exit_] / open_price[entry] - 1.0).astype(np.float32)
    rolling_mean = x_seq[..., 0].mean(axis=2)
    rolling_std = x_seq[..., 0].std(axis=2)
    vol_mean = x_seq[..., 2].mean(axis=2)
    vol_std = x_seq[..., 2].std(axis=2)
    state = np.concatenate(
        [
            x_seq[:, :, -1, :],
            rolling_mean[..., None],
            rolling_std[..., None],
            vol_mean[..., None],
            vol_std[..., None],
        ],
        axis=-1,
    ).astype(np.float32)
    return PreparedSplit(
        x_seq=x_seq.astype(np.float32),
        graph=graph,
        y=y,
        timestamps=timestamps[anchor_indices].astype(np.int64),
        anchor_index=anchor_indices.astype(np.int64),
        entry_index=entry.astype(np.int64),
        exit_index=exit_.astype(np.int64),
        state_features=state,
    )

