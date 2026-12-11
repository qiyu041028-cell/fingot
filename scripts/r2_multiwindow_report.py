from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fingot.utils import utc_now, write_json


CANDIDATES = {
    "repaired_r2_full": {
        "validation": "artifacts/r2/backtests/repaired_r2_full_validation",
        "holdout": "artifacts/r2/backtests/repaired_r2_full",
    },
    "round6_joint": {
        "validation": "artifacts/r2/backtests/operator6_repaired_validation",
        "holdout": "artifacts/r2/backtests/operator6_repaired_holdout",
    },
    "staged_round6_v8": {
        "validation": "artifacts/r2/backtests/staged_round6_v8_validation",
        "holdout": "artifacts/r2/backtests/staged_round6_v8_holdout",
    },
    "staged_round6_v8_stage1": {
        "validation": "artifacts/r2/backtests/staged_round6_v8_stage1_validation",
        "holdout": "artifacts/r2/backtests/staged_round6_v8_stage1_holdout",
    },
    "staged_round7_v1": {
        "holdout": "artifacts/r2/backtests/staged_round7_v1_holdout",
    },
    "staged_round7_v1_stage1": {
        "validation": "artifacts/r2/backtests/staged_round7_v1_stage1_validation",
        "holdout": "artifacts/r2/backtests/staged_round7_v1_stage1_holdout",
    },
}


def _window_result(path: Path, window: str) -> dict:
    payload = json.loads((path / f"{window}_metrics.json").read_text(encoding="utf-8"))
    result = payload["selected_result"]
    ledger = pd.read_parquet(path / "full_daily_ledger.parquet")
    frame = ledger.copy()
    frame["month"] = pd.to_datetime(frame["timestamp"], utc=True).dt.strftime("%Y-%m")
    monthly = frame.groupby("month").net_return.apply(lambda values: (1.0 + values).prod() - 1.0)
    quarterly = frame.copy()
    quarterly["quarter"] = pd.to_datetime(quarterly["timestamp"], utc=True).dt.to_period("Q").astype(str)
    quarter_returns = quarterly.groupby("quarter").net_return.apply(lambda values: (1.0 + values).prod() - 1.0)
    return {
        "intervals": int(result["intervals"]),
        "total_return": float(result["total_return"]),
        "sharpe": float(result["sharpe"]),
        "max_drawdown": float(result["max_drawdown"]),
        "average_turnover": float(result["average_turnover"]),
        "total_fee": float(result["total_fee"]),
        "total_spread": float(result["total_spread"]),
        "total_impact": float(result["total_impact"]),
        "total_funding": float(result["total_funding"]),
        "trade_coverage": float(result["trade_coverage"]),
        "monthly_returns": {key: float(value) for key, value in monthly.items()},
        "quarterly_returns": {key: float(value) for key, value in quarter_returns.items()},
    }


def main() -> None:
    output = {}
    rows = []
    for candidate, windows in CANDIDATES.items():
        output[candidate] = {}
        for window, path in windows.items():
            result = _window_result(Path(path), window)
            output[candidate][window] = result
            rows.append({"candidate": candidate, "window": window, **{key: value for key, value in result.items() if key not in {"monthly_returns", "quarterly_returns"}}})
    frame = pd.DataFrame(rows)
    summary = []
    for candidate, windows in output.items():
        values = [window["total_return"] for window in windows.values()]
        sharpes = [window["sharpe"] for window in windows.values()]
        turnovers = [window["average_turnover"] for window in windows.values()]
        summary.append(
            {
                "candidate": candidate,
                "windows": len(values),
                "mean_total_return": float(pd.Series(values).mean()),
                "min_total_return": float(pd.Series(values).min()),
                "max_total_return": float(pd.Series(values).max()),
                "mean_sharpe": float(pd.Series(sharpes).mean()),
                "mean_turnover": float(pd.Series(turnovers).mean()),
            }
        )
    destination = Path("artifacts/r2/diagnostics/multiwindow_selection.json")
    write_json(
        destination,
        {
            "created_at": utc_now(),
            "selection_rule": "mean validation+holdout return, mean Sharpe, stability as min return, turnover as diagnostic",
            "data_boundary": "existing processed panel ends 2026-09-30; no 2026-10 to 2026-12 rows",
            "summary": summary,
            "results": output,
        },
    )
    frame.to_csv(destination.with_suffix(".csv"), index=False)
    print(frame[["candidate", "window", "total_return", "sharpe", "max_drawdown", "average_turnover"]].to_string(index=False))


if __name__ == "__main__":
    main()
