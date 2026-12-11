from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class OptimizerDecision:
    weights: np.ndarray
    turnover: float
    gross: float
    net: float
    solved: bool
    status: str = "not_attempted"


def optimize_portfolio(
    expected_return: np.ndarray,
    previous_weights: np.ndarray,
    valid_mask: np.ndarray | None = None,
    asset_cap: float = 0.10,
    max_gross: float = 1.0,
    net_exposure: float = 0.0,
    turnover_cost: float = 0.0012,
    max_turnover: float = 0.75,
    forced_zero_mask: np.ndarray | None = None,
    beta: np.ndarray | None = None,
    beta_min: float = -0.25,
    beta_max: float = 0.25,
) -> OptimizerDecision:
    expected = np.nan_to_num(np.asarray(expected_return, dtype=float), nan=-1.0)
    previous = np.asarray(previous_weights, dtype=float)
    if valid_mask is None:
        valid = np.isfinite(expected)
    else:
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(expected)
    ids = np.flatnonzero(valid)
    if len(ids) < 4:
        return OptimizerDecision(
            np.zeros(len(expected)), 0.0, 0.0, 0.0, False, "insufficient_assets"
        )
    n = len(ids)
    forced_zero = (
        np.zeros(n, dtype=bool)
        if forced_zero_mask is None
        else np.asarray(forced_zero_mask, dtype=bool)[ids]
    )
    if forced_zero.shape[0] != n:
        forced_zero = np.zeros(n, dtype=bool)
    # Variables: w[0:n], q_turnover[n], q_gross[n].
    variable_count = 3 * n
    objective = np.zeros(variable_count)
    objective[:n] = -expected[ids]
    objective[n : 2 * n] = turnover_cost
    equalities = []
    equality_rhs = []
    net_row = np.zeros(variable_count)
    net_row[:n] = 1.0
    equalities.append(net_row)
    equality_rhs.append(float(net_exposure))
    inequalities = []
    inequality_rhs = []
    for i in range(n):
        upper_turnover = np.zeros(variable_count)
        upper_turnover[i] = 1.0
        upper_turnover[n + i] = -1.0
        inequalities.append(upper_turnover)
        inequality_rhs.append(float(previous[ids[i]]))
        lower_turnover = np.zeros(variable_count)
        lower_turnover[i] = -1.0
        lower_turnover[n + i] = -1.0
        inequalities.append(lower_turnover)
        inequality_rhs.append(-float(previous[ids[i]]))
        upper_gross = np.zeros(variable_count)
        upper_gross[i] = 1.0
        upper_gross[2 * n + i] = -1.0
        inequalities.append(upper_gross)
        inequality_rhs.append(0.0)
        lower_gross = np.zeros(variable_count)
        lower_gross[i] = -1.0
        lower_gross[2 * n + i] = -1.0
        inequalities.append(lower_gross)
        inequality_rhs.append(0.0)
    gross_row = np.zeros(variable_count)
    gross_row[2 * n :] = 1.0
    inequalities.append(gross_row)
    inequality_rhs.append(float(max_gross))
    turnover_row = np.zeros(variable_count)
    turnover_row[n : 2 * n] = 1.0
    inequalities.append(turnover_row)
    # Forced exits are mandatory, not discretionary rebalancing. Exempt their
    # unavoidable turnover from the cap so the LP can always close an asset
    # removed from the tradable universe; all post-trade weights remain valid.
    mandatory_forced_turnover = float(
        np.abs(previous[ids][forced_zero]).sum()
    ) if len(ids) else 0.0
    inequality_rhs.append(float(max_turnover) + mandatory_forced_turnover)
    if beta is not None:
        beta_upper = np.zeros(variable_count)
        beta_upper[:n] = np.asarray(beta, dtype=float)[ids]
        inequalities.append(beta_upper)
        inequality_rhs.append(float(beta_max))
        beta_lower = np.zeros(variable_count)
        beta_lower[:n] = -np.asarray(beta, dtype=float)[ids]
        inequalities.append(beta_lower)
        inequality_rhs.append(-float(beta_min))
    bounds = []
    bounds.extend(
        [
            (0.0, 0.0) if forced_zero[i] else (-float(asset_cap), float(asset_cap))
            for i in range(n)
        ]
    )
    bounds.extend([(0.0, None) for _ in range(n)])
    bounds.extend([(0.0, None) for _ in range(n)])
    result = linprog(
        objective,
        A_ub=np.asarray(inequalities),
        b_ub=np.asarray(inequality_rhs),
        A_eq=np.asarray(equalities),
        b_eq=np.asarray(equality_rhs),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        return OptimizerDecision(
            np.zeros(len(expected)),
            0.0,
            0.0,
            0.0,
            False,
            f"{result.status}:{result.message}",
        )
    weights = np.zeros(len(expected))
    weights[ids] = result.x[:n]
    turnover = float(np.abs(weights[ids] - previous[ids]).sum())
    gross = float(np.abs(weights[ids]).sum())
    net = float(weights[ids].sum())
    return OptimizerDecision(weights, turnover, gross, net, True, f"{result.status}:{result.message}")
