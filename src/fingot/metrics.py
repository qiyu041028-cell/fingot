from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def performance_metrics(
    equity: pd.DataFrame,
    interval_returns: np.ndarray,
    interval_seconds: int,
    initial_equity: float,
) -> dict[str, Any]:
    values = equity["equity"].to_numpy(dtype=float)
    timestamps = pd.to_datetime(equity["timestamp"], utc=True)
    elapsed_years = max((timestamps.iloc[-1] - timestamps.iloc[0]).total_seconds() / (365.25 * 86400), 1e-12)
    total_return = values[-1] / initial_equity - 1.0
    annual_return = (values[-1] / initial_equity) ** (1.0 / elapsed_years) - 1.0
    intervals_per_year = 365.25 * 86400 / interval_seconds
    interval_returns = np.asarray(interval_returns, dtype=float)
    volatility = float(interval_returns.std() * np.sqrt(intervals_per_year))
    sharpe = float(interval_returns.mean() / max(interval_returns.std(), 1e-12) * np.sqrt(intervals_per_year))
    downside = interval_returns[interval_returns < 0]
    sortino = float(
        interval_returns.mean()
        / max(downside.std() if len(downside) > 1 else 0.0, 1e-12)
        * np.sqrt(intervals_per_year)
    )
    drawdown = values / np.maximum.accumulate(values) - 1.0
    max_drawdown = float(drawdown.min())
    calmar = float(annual_return / max(abs(max_drawdown), 1e-12))
    daily = equity.set_index(timestamps).equity.resample("1D").last().dropna()
    daily_returns = daily.pct_change().dropna()
    return {
        "start": timestamps.iloc[0].isoformat(),
        "end": timestamps.iloc[-1].isoformat(),
        "initial_equity": float(initial_equity),
        "final_equity": float(values[-1]),
        "total_return": float(total_return),
        "annualized_return": float(annual_return),
        "annualized_volatility": volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
        "intervals": int(len(interval_returns)),
        "positive_interval_fraction": float((interval_returns > 0).mean()),
        "daily_loss_5pct_quantile": float(daily_returns.quantile(0.05)) if len(daily_returns) else 0.0,
    }


def monthly_returns(equity: pd.DataFrame) -> pd.DataFrame:
    frame = equity.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    monthly = frame.set_index("timestamp").equity.resample("ME").last().pct_change().dropna()
    return pd.DataFrame({"month": monthly.index.strftime("%Y-%m"), "return": monthly.to_numpy()})

