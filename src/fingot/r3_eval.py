from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class DailyPanel:
    indices: np.ndarray
    dates: pd.DatetimeIndex
    state: np.ndarray
    code1: np.ndarray
    code2: np.ndarray
    target: np.ndarray
    target_mask: np.ndarray
    liquidity: np.ndarray
    funding: np.ndarray
    asset_return: np.ndarray
    bars_open: np.ndarray


class FastEconomicEvaluator:
    def __init__(
        self,
        processed_dir: Path,
        config: dict[str, Any],
        horizon_index: int | None = None,
    ) -> None:
        self.processed = Path(processed_dir)
        self.config = config
        self.horizon = int(
            config["data"]["primary_horizon_index"]
            if horizon_index is None
            else horizon_index
        )
        self.timestamps = np.load(self.processed / "timestamps.npy", mmap_mode="r")
        self.anchor_time = np.load(self.processed / "anchor_time.npy", mmap_mode="r")
        self.anchor_bar = np.load(self.processed / "anchor_bar.npy", mmap_mode="r")
        self.state = np.load(self.processed / "state_raw.npy", mmap_mode="r")
        self.code1 = np.load(self.processed / "code1.npy", mmap_mode="r")
        self.code2 = np.load(self.processed / "code2.npy", mmap_mode="r")
        self.target = np.load(self.processed / "targets.npy", mmap_mode="r")
        self.target_mask = np.load(self.processed / "target_masks.npy", mmap_mode="r")
        self.liquidity = np.load(self.processed / "liquidity_5d.npy", mmap_mode="r")
        self.funding_cumulative = np.load(
            self.processed / "funding_cumulative.npy",
            mmap_mode="r",
        )
        self.bars = np.load(self.processed / "bars.npy", mmap_mode="r")
        all_daily = np.flatnonzero(
            pd.to_datetime(self.anchor_time, unit="ms", utc=True).hour == 23
        )
        horizon_bars = int(self.config["data"]["horizons_hours"][self.horizon]) * 12
        self.daily = all_daily[
            self.anchor_bar[all_daily] + 1 + horizon_bars < len(self.timestamps)
        ]
        self.dates = pd.to_datetime(self.anchor_time[self.daily], unit="ms", utc=True)

    def panel(self, indices: np.ndarray | None = None) -> DailyPanel:
        ids = self.daily if indices is None else np.asarray(indices, dtype=np.int64)
        anchor_bar = self.anchor_bar[ids]
        entry = anchor_bar + 1
        exit_ = entry + int(self.config["data"]["horizons_hours"][self.horizon]) * 12
        entry_open = self.bars[entry, :, 0].astype(np.float64)
        exit_open = self.bars[exit_, :, 0].astype(np.float64)
        return DailyPanel(
            indices=ids,
            dates=pd.to_datetime(self.anchor_time[ids], unit="ms", utc=True),
            state=np.asarray(self.state[ids], dtype=np.float64),
            code1=np.asarray(self.code1[ids], dtype=np.int64),
            code2=np.asarray(self.code2[ids], dtype=np.int64),
            target=np.asarray(self.target[ids, :, self.horizon], dtype=np.float64),
            target_mask=np.asarray(self.target_mask[ids, :, self.horizon], dtype=bool),
            liquidity=np.asarray(self.liquidity[ids], dtype=np.float64),
            funding=np.nan_to_num(
                np.asarray(self.funding_cumulative[exit_], dtype=np.float64)
                - np.asarray(self.funding_cumulative[entry], dtype=np.float64),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            asset_return=np.nan_to_num(
                np.asarray(exit_open / entry_open - 1.0, dtype=np.float64),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            bars_open=entry_open,
        )

    def select(
        self,
        panel: DailyPanel,
        start: str | None = None,
        end: str | None = None,
    ) -> np.ndarray:
        mask = np.ones(len(panel.dates), dtype=bool)
        if start:
            mask &= panel.dates >= pd.Timestamp(start, tz="UTC")
        if end:
            mask &= panel.dates < pd.Timestamp(end, tz="UTC")
        return np.flatnonzero(mask)

    def evaluate(
        self,
        score: np.ndarray,
        panel: DailyPanel | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Any]:
        if panel is None:
            panel = self.panel()
        score = np.asarray(score, dtype=np.float64)
        rows = self.select(panel, start, end)
        portfolio = self.config["portfolio"]
        universe_size = min(int(portfolio["universe_size"]), score.shape[1])
        quantile = float(portfolio["long_short_quantile"])
        target_gross = float(portfolio["target_gross"])
        cap = float(portfolio["max_asset_weight"])
        buffer = float(portfolio["turnover_buffer"])
        cost = (
            float(portfolio["fee_bps"])
            + float(portfolio["half_spread_bps"])
            + float(portfolio["impact_bps"])
        ) / 1e4
        previous = np.zeros(score.shape[1], dtype=np.float64)
        gross_returns = []
        funding_returns = []
        turnovers = []
        net_returns = []
        dates = []
        asset_contribution = np.zeros(score.shape[1], dtype=np.float64)
        for row in rows:
            valid = panel.target_mask[row] & np.isfinite(score[row])
            valid_ids = np.flatnonzero(valid)
            if len(valid_ids) < 10:
                continue
            universe = valid_ids[
                np.argsort(panel.liquidity[row, valid_ids])[-universe_size:]
            ]
            k = max(2, int(np.floor(len(universe) * quantile)))
            sorted_ids = universe[np.argsort(score[row, universe])]
            short = sorted_ids[:k]
            long = sorted_ids[-k:]
            weights = np.zeros(score.shape[1], dtype=np.float64)
            weights[long] = (target_gross / 2.0) / k
            weights[short] = -(target_gross / 2.0) / k
            delta = weights - previous
            held = (np.sign(weights) == np.sign(previous)) & (np.abs(delta) < buffer)
            weights[held] = previous[held]
            weights = np.clip(weights, -cap, cap)
            turnover = float(np.abs(weights - previous).sum())
            gross = float(weights @ panel.asset_return[row])
            funding = -float(weights @ panel.funding[row])
            net = gross + funding - cost * turnover
            gross_returns.append(gross)
            funding_returns.append(funding)
            turnovers.append(turnover)
            net_returns.append(net)
            dates.append(panel.dates[row])
            asset_contribution += weights * panel.asset_return[row]
            asset_contribution -= weights * panel.funding[row]
            if turnover > 0:
                asset_contribution -= (
                    np.abs(weights - previous) / turnover * cost * turnover
                )
            previous = weights
        gross_returns = np.asarray(gross_returns)
        funding_returns = np.asarray(funding_returns)
        turnovers = np.asarray(turnovers)
        net_returns = np.asarray(net_returns)
        if len(net_returns) < 2:
            return {
                "intervals": len(net_returns),
                "sharpe": 0.0,
                "mean_net_bp": 0.0,
            }
        equity = np.cumprod(1.0 + net_returns)
        drawdown = equity / np.maximum.accumulate(equity) - 1.0
        date_index = pd.DatetimeIndex(dates)
        monthly = pd.Series(net_returns, index=date_index).resample("ME").apply(
            lambda x: (1.0 + x).prod() - 1.0
        )
        return {
            "start": date_index[0].isoformat(),
            "end": date_index[-1].isoformat(),
            "intervals": int(len(net_returns)),
            "total_return": float(equity[-1] - 1.0),
            "annualized_return": float((1.0 + equity[-1] - 1.0) ** (365.0 / len(net_returns)) - 1.0),
            "annualized_volatility": float(net_returns.std(ddof=0) * np.sqrt(365.0)),
            "sharpe": float(
                net_returns.mean()
                / max(net_returns.std(ddof=0), 1e-12)
                * np.sqrt(365.0)
            ),
            "sortino": float(
                net_returns.mean()
                / max(net_returns[net_returns < 0].std(ddof=0), 1e-12)
                * np.sqrt(365.0)
            ),
            "max_drawdown": float(drawdown.min()),
            "mean_net_bp": float(net_returns.mean() * 1e4),
            "mean_gross_bp": float(gross_returns.mean() * 1e4),
            "mean_funding_bp": float(funding_returns.mean() * 1e4),
            "mean_cost_bp": float(cost * turnovers.mean() * 1e4),
            "mean_turnover": float(turnovers.mean()),
            "positive_interval_fraction": float((net_returns > 0).mean()),
            "trade_coverage": float((turnovers > 0).mean()),
            "monthly": {str(k.date()): float(v) for k, v in monthly.items()},
            "positive_month_fraction": float((monthly > 0).mean()),
            "worst_month": float(monthly.min()),
            "largest_asset_abs_share": float(
                np.max(np.abs(asset_contribution))
                / max(np.abs(asset_contribution).sum(), 1e-12)
            ),
            "net_returns": net_returns.tolist(),
        }

