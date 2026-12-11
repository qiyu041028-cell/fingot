from __future__ import annotations

import numpy as np
import torch

from .portfolio_optimizer import optimize_portfolio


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
    class SPOPlusGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, predicted_input: torch.Tensor) -> torch.Tensor:
            predicted_np = predicted_input.detach().cpu().numpy()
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
            for row in range(predicted_np.shape[0]):
                true_z, shifted_z = _solve_pair(
                    predicted_np[row],
                    realized_np[row],
                    previous_np[row],
                    valid_np[row],
                    asset_cap,
                    max_gross,
                    turnover_cost,
                    max_turnover,
                    forced_zero_np[row] if forced_zero_np is not None else None,
                )
                true_weights.append(true_z)
                shifted_weights.append(shifted_z)
            gradient = 2.0 * (np.stack(true_weights) - np.stack(shifted_weights))
            ctx.gradient = torch.from_numpy(gradient).to(predicted_input.device)
            loss = np.sum(
                realized_np
                * (np.stack(true_weights) - np.stack(shifted_weights)),
                axis=1,
            )
            return torch.from_numpy(loss.astype(np.float32)).to(predicted_input.device)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            return grad_output.unsqueeze(1) * ctx.gradient.detach()

    surrogate = SPOPlusGradient.apply(predicted)
    return surrogate.mean()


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
        true_z = true_decision.weights
        shifted_z = shifted_decision.weights
        true_weights.append(true_z)
        shifted_weights.append(shifted_z)
        values.append(float(realized_np[row] @ (true_z - shifted_z)))
    gradient = 2.0 * (np.stack(true_weights) - np.stack(shifted_weights))
    return (
        torch.from_numpy(np.asarray(values, dtype=np.float32)).to(predicted.device),
        torch.from_numpy(gradient.astype(np.float32)).to(predicted.device),
    )
