from __future__ import annotations

import numpy as np
import torch

from .portfolio_optimizer import optimize_portfolio


class SPOPlusSurrogate(torch.autograd.Function):
    """Apply an SPO+ oracle value with its fixed LP subgradient.

    ``value`` is the complete SPO+ loss, including known turnover costs in both
    oracle objectives. ``gradient`` is ``2 * (z_shift - z_true)``.
    """

    @staticmethod
    def forward(
        ctx,
        predicted: torch.Tensor,
        value: torch.Tensor,
        gradient: torch.Tensor,
    ) -> torch.Tensor:
        if value.shape != (predicted.shape[0],):
            raise ValueError(f"SPO+ value shape {value.shape} must be ({predicted.shape[0]},)")
        if gradient.shape != predicted.shape:
            raise ValueError(f"SPO+ gradient shape {gradient.shape} must match predictions {predicted.shape}")
        ctx.save_for_backward(gradient)
        return value

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (gradient,) = ctx.saved_tensors
        return grad_output.unsqueeze(1) * gradient, None, None


def _solve_pair(
    predicted: np.ndarray,
    realized: np.ndarray,
    previous: np.ndarray,
    valid: np.ndarray,
    asset_cap: float,
    max_gross: float,
    turnover_cost: float,
    max_turnover: float,
    forced_zero_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    shifted = 2.0 * predicted - realized
    true_decision = optimize_portfolio(
        realized,
        previous,
        valid,
        asset_cap,
        max_gross,
        0.0,
        turnover_cost,
        max_turnover,
        forced_zero_mask,
    )
    shifted_decision = optimize_portfolio(
        shifted,
        previous,
        valid,
        asset_cap,
        max_gross,
        0.0,
        turnover_cost,
        max_turnover,
        forced_zero_mask,
    )
    return true_decision.weights, shifted_decision.weights


def spo_plus_loss(
    predicted: torch.Tensor,
    realized: torch.Tensor,
    previous: torch.Tensor,
    valid: torch.Tensor,
    asset_cap: float,
    max_gross: float,
    turnover_cost: float,
    max_turnover: float,
    forced_zero_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    value, gradient = spo_plus_value_and_gradient(
        predicted,
        realized,
        previous,
        valid,
        asset_cap,
        max_gross,
        turnover_cost,
        max_turnover,
        forced_zero_mask,
    )
    return SPOPlusSurrogate.apply(predicted, value, gradient).mean()


def spo_plus_value_and_gradient(
    predicted: torch.Tensor,
    realized: torch.Tensor,
    previous: torch.Tensor,
    valid: torch.Tensor,
    asset_cap: float,
    max_gross: float,
    turnover_cost: float,
    max_turnover: float,
    forced_zero_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    predicted_np = predicted.detach().cpu().numpy()
    realized_np = realized.detach().cpu().numpy()
    previous_np = previous.detach().cpu().numpy()
    valid_np = valid.detach().cpu().numpy()
    forced_zero_np = (
        forced_zero_mask.detach().cpu().numpy()
        if forced_zero_mask is not None
        else None
    )
    true_weights = []
    shifted_weights = []
    values = []
    gradients = []
    for row in range(predicted_np.shape[0]):
        shifted = 2.0 * predicted_np[row] - realized_np[row]
        true_decision = optimize_portfolio(
            realized_np[row],
            previous_np[row],
            valid_np[row],
            asset_cap,
            max_gross,
            0.0,
            turnover_cost,
            max_turnover,
            forced_zero_np[row] if forced_zero_np is not None else None,
        )
        shifted_decision = optimize_portfolio(
            shifted,
            previous_np[row],
            valid_np[row],
            asset_cap,
            max_gross,
            0.0,
            turnover_cost,
            max_turnover,
            forced_zero_np[row] if forced_zero_np is not None else None,
        )
        if not true_decision.solved:
            raise RuntimeError(f"SPO+ true oracle failed at row {row}: {true_decision.status}")
        if not shifted_decision.solved:
            raise RuntimeError(f"SPO+ shifted oracle failed at row {row}: {shifted_decision.status}")
        true_z = true_decision.weights
        shifted_z = shifted_decision.weights
        true_weights.append(true_z)
        shifted_weights.append(shifted_z)
        true_known_cost = turnover_cost * true_decision.turnover
        shifted_known_cost = turnover_cost * shifted_decision.turnover
        true_cross_objective = (
            2.0 * float(predicted_np[row] @ true_z)
            - float(realized_np[row] @ true_z)
            - true_known_cost
        )
        shifted_objective = (
            float(shifted @ shifted_z) - shifted_known_cost
        )
        values.append(float(shifted_objective - true_cross_objective))
        gradients.append(2.0 * (shifted_z - true_z))
    gradient = np.stack(gradients)
    return (
        torch.from_numpy(np.asarray(values, dtype=np.float32)).to(predicted.device),
        torch.from_numpy(gradient.astype(np.float32)).to(predicted.device),
    )
