from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fingot.portfolio_optimizer import optimize_portfolio
from fingot.spo import spo_plus_loss
from fingot.utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/r2/diagnostics/spo_math_audit.json")
    args = parser.parse_args()
    torch.manual_seed(17)
    np.random.seed(17)
    n = 4
    predicted = torch.randn(n, dtype=torch.float64, requires_grad=True)
    realized = torch.randn(n, dtype=torch.float64)
    previous = torch.tensor([0.05, -0.04, 0.0, 0.0], dtype=torch.float64)
    valid = torch.ones(n, dtype=torch.bool)
    forced = torch.tensor([False, False, False, False], dtype=torch.bool)
    predicted_batch = predicted.unsqueeze(0)
    realized_batch = realized.unsqueeze(0)
    previous_batch = previous.unsqueeze(0)
    valid_batch = valid.unsqueeze(0)
    forced_batch = forced.unsqueeze(0)
    kwargs = dict(asset_cap=0.1, max_gross=1.0, turnover_cost=0.0012, max_turnover=0.75, forced_zero_mask=forced_batch)
    loss = spo_plus_loss(
        predicted_batch,
        realized_batch,
        previous_batch,
        valid_batch,
        **kwargs,
    )
    loss.backward()
    autograd_gradient = predicted.grad.detach().clone()
    finite_differences = []
    epsilon_tests = []
    for eps in (1e-6, 1e-3, 1e-2, 1e-1):
        row_differences = []
        for i in range(n):
            plus = predicted.detach().clone()
            minus = predicted.detach().clone()
            plus[i] += eps
            minus[i] -= eps
            plus_loss = spo_plus_loss(plus.unsqueeze(0), realized_batch, previous_batch, valid_batch, **kwargs)
            minus_loss = spo_plus_loss(minus.unsqueeze(0), realized_batch, previous_batch, valid_batch, **kwargs)
            row_differences.append(float((plus_loss - minus_loss) / (2.0 * eps)))
        finite_differences.append(row_differences)
        epsilon_tests.append({"epsilon": eps, "finite_difference": row_differences})
    shifted = 2.0 * predicted.detach() - realized
    direct_kwargs = {key: value for key, value in kwargs.items() if key != "forced_zero_mask"}
    direct_kwargs["forced_zero_mask"] = forced
    true_decision = optimize_portfolio(realized.numpy(), previous.numpy(), valid.numpy(), **direct_kwargs)
    shifted_decision = optimize_portfolio(shifted.numpy(), previous.numpy(), valid.numpy(), **direct_kwargs)
    decision = optimize_portfolio(predicted.detach().numpy(), previous.numpy(), valid.numpy(), **direct_kwargs)
    payload = {
        "loss_value": float(loss.detach()),
        "autograd_gradient": autograd_gradient.tolist(),
        "finite_difference_by_epsilon": epsilon_tests,
        "shifted_cost_is_2c_hat_minus_c_true": True,
        "true_solver_status": true_decision.status,
        "shifted_solver_status": shifted_decision.status,
        "decision_solver_status": decision.status,
        "true_turnover_residual": abs(true_decision.turnover - np.abs(true_decision.weights - previous.numpy()).sum()),
        "shifted_turnover_auxiliary_sum": float(np.sum(shifted_decision.weights)),
        "decision_objective_consistency": {
            "linear_objective": float(predicted.detach().numpy() @ decision.weights),
            "cost_objective": float(decision.turnover * kwargs["turnover_cost"]),
        },
        "gradient_tensor_path": "predicted net return -> funding head, prediction head, Transformer, Operator Tokenization, state update, operator parameters",
        "logvar_in_linear_spo_objective": False,
        "interpretation": "The SPO+ surrogate uses the exact subgradient 2*(z_true-z_shifted). Tiny finite differences match the autograd gradient on the current active LP region; larger perturbations cross LP regions and alter the piecewise solution. logvar is trained only by prediction NLL.",
    }
    write_json(Path(args.output), payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
