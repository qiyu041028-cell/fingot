from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PortfolioDecision:
    weights: np.ndarray
    turnover: float
    expected_return: float
    expected_net_return: float
    traded: bool
    carried: bool


def _normalize_gross(weights: np.ndarray, gross: float, cap: float, max_net: float) -> np.ndarray:
    if not np.isfinite(weights).all():
        raise ValueError("Portfolio signal contains nonfinite values")
    weights = np.clip(weights, -cap, cap)
    long_sum = weights[weights > 0].sum()
    short_sum = -weights[weights < 0].sum()
    if long_sum > 0:
        weights[weights > 0] *= (gross / 2.0) / long_sum
    if short_sum > 0:
        weights[weights < 0] *= (gross / 2.0) / short_sum
    weights = np.clip(weights, -cap, cap)
    net = float(weights.sum())
    if net > max_net and (weights > 0).any():
        weights[weights > 0] -= (net - max_net) / int((weights > 0).sum())
    elif net < -max_net and (weights < 0).any():
        weights[weights < 0] -= (net + max_net) / int((weights < 0).sum())
    return np.clip(weights, -cap, cap)


def construct_target(
    mu: np.ndarray,
    sigma: np.ndarray,
    context_returns: np.ndarray,
    previous: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, float, float, float]:
    n_assets = len(mu)
    relative = mu - mu.mean()
    uncertainty = np.maximum(sigma, float(config["min_sigma_bp"]) / 1e4)
    score = relative / uncertainty
    k = max(1, int(np.floor(n_assets * float(config["long_short_quantile"]))))
    order = np.argsort(score)
    short = order[:k]
    long = order[-k:]
    weights = np.zeros(n_assets, dtype=np.float64)
    weights[long] = np.maximum(score[long], 0.0)
    weights[short] = np.minimum(score[short], 0.0)
    weights = _normalize_gross(
        weights,
        float(config["target_gross"]),
        float(config["max_asset_weight"]),
        float(config["max_net_weight"]),
    )

    covariance = np.cov(context_returns)
    interval_covariance = covariance * int(config["horizon_bars"])
    model_volatility = float(
        np.sqrt(max(weights @ interval_covariance @ weights, 0.0))
    )
    desired_volatility = float(config["target_interval_vol"])
    if model_volatility > desired_volatility > 0:
        weights *= desired_volatility / model_volatility
        model_volatility = desired_volatility

    delta = weights - previous
    same_side = np.sign(weights) == np.sign(previous)
    buffer = float(config["turnover_buffer"])
    held = same_side & (np.abs(delta) < buffer)
    weights[held] = previous[held]
    weights = np.clip(weights, -float(config["max_asset_weight"]), float(config["max_asset_weight"]))
    turnover = float(np.abs(weights - previous).sum())
    expected_return = float(weights @ mu)
    expected_net = expected_return - float(config["total_one_way_cost"]) * turnover
    return weights, turnover, expected_return, expected_net


def decide(
    mu: np.ndarray,
    sigma: np.ndarray,
    context_returns: np.ndarray,
    previous: np.ndarray,
    carry_age: int,
    config: dict[str, Any],
) -> PortfolioDecision:
    target, turnover, expected_return, expected_net = construct_target(
        mu,
        sigma,
        context_returns,
        previous,
        config,
    )
    if target.any() and expected_net >= float(config["min_net_edge"]):
        return PortfolioDecision(target, turnover, expected_return, expected_net, turnover > 1e-8, False)
    if previous.any() and carry_age < int(config["max_carry_intervals"]):
        return PortfolioDecision(previous.copy(), 0.0, float(previous @ mu), float(previous @ mu), False, True)
    flat = np.zeros_like(previous)
    turnover = float(np.abs(flat - previous).sum())
    return PortfolioDecision(flat, turnover, 0.0, -float(config["total_one_way_cost"]) * turnover, turnover > 1e-8, False)

