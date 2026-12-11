from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    lines: list[str],
    facecolor: str,
):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        linewidth=1.0,
        edgecolor="#22384f",
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(x + 0.018, y + height - 0.055, title, fontsize=10, weight="bold", color="#132436")
    ax.text(
        x + 0.018,
        y + height - 0.115,
        "\n".join(lines),
        fontsize=7.6,
        color="#2e4359",
        linespacing=1.35,
    )


def _arrow(ax, start: tuple[float, float], end: tuple[float, float], label: str = ""):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=1.0,
        color="#4a7396",
        shrinkA=3,
        shrinkB=3,
    )
    ax.add_patch(arrow)
    if label:
        ax.text(
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2,
            label,
            fontsize=6.8,
            color="#33607f",
            ha="center",
            va="bottom",
        )


def architecture_figure() -> Path:
    """Render the committed SVG/PNG overview from scripts/draw_architecture.py."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "draw_architecture.py")],
        check=True,
        capture_output=True,
        text=True,
    )
    print(result.stdout, end="")
    return FIGURES / "architecture.png"


def _annualized_sharpe(values: pd.Series) -> pd.Series:
    roll = values.rolling(30)
    return (roll.mean() / roll.std().clip(lower=1e-12) * np.sqrt(365)).dropna()


def rolling_dashboard(summary_path: Path, ledger_path: Path) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = _read_json(summary_path)
    ledger = pd.read_parquet(ledger_path)
    dates = pd.to_datetime(ledger["anchor_timestamp"], utc=True)
    equity = ledger["equity"]
    drawdown = equity / equity.cummax() - 1
    rolling_sharpe = _annualized_sharpe(ledger["net_return"])
    previous_equity = ledger["previous_equity"]
    attribution = pd.DataFrame(
        {
            "date": dates,
            "funding": ledger["funding_return"] * previous_equity,
            "fee": ledger["fee"] * previous_equity,
            "spread": ledger["spread"] * previous_equity,
            "impact": ledger["impact"] * previous_equity,
        }
    ).set_index("date").cumsum()
    updates = pd.DataFrame(summary["updates"])
    updates["cutoff"] = pd.to_datetime(updates["cutoff"], utc=True)
    monthly = pd.DataFrame(
        [
            {"month": month, **values}
            for month, values in summary["monthly"].items()
        ]
    )

    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    fig.suptitle(
        "FinGOT v1.0.1 — Round10 Weekly Rolling v10 corrected (retrospective walk-forward research backtest)",
        fontsize=17,
        weight="bold",
        color="#132436",
        y=0.985,
    )

    ax = axes[0, 0]
    ax.plot(dates, equity, color="#17324d", linewidth=2.0, label="continuous equity")
    ax.axhline(summary["initial_equity"], color="#7f8c9b", linewidth=0.9, linestyle="--")
    ax.fill_between(dates, summary["initial_equity"], equity, where=equity >= summary["initial_equity"], color="#3b7d4f", alpha=0.15)
    ax.fill_between(dates, summary["initial_equity"], equity, where=equity < summary["initial_equity"], color="#b53a46", alpha=0.15)
    ax.set_title("Continuous account equity")
    ax.set_ylabel("USDT")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.plot(dates, 100 * drawdown, color="#b53a46", linewidth=1.5)
    ax.fill_between(dates, 100 * drawdown, 0, color="#b53a46", alpha=0.18)
    ax.set_title("Drawdown")
    ax.set_ylabel("%")
    ax.grid(True, alpha=0.2)

    ax = axes[1, 0]
    colors = ["#3b7d4f" if value >= 0 else "#b53a46" for value in monthly["net"]]
    ax.bar(pd.to_datetime(monthly["month"] + "-01"), 100 * monthly["net"], color=colors, width=22)
    ax.axhline(0, color="#7f8c9b", linewidth=0.8)
    ax.set_title("Monthly compounded net return")
    ax.set_ylabel("%")
    ax.grid(True, axis="y", alpha=0.2)

    ax = axes[1, 1]
    ax.plot(rolling_sharpe.index, rolling_sharpe, color="#33607f", linewidth=1.7)
    ax.fill_between(rolling_sharpe.index, rolling_sharpe, 0, where=rolling_sharpe >= 0, color="#3b7d4f", alpha=0.15)
    ax.fill_between(rolling_sharpe.index, rolling_sharpe, 0, where=rolling_sharpe < 0, color="#b53a46", alpha=0.15)
    ax.axhline(0, color="#7f8c9b", linewidth=0.8)
    ax.set_title("30-day rolling Sharpe (√365 annualization)")
    ax.grid(True, alpha=0.2)

    ax = axes[2, 0]
    ax.scatter(updates["cutoff"], updates["training_wall_seconds"], s=45 + updates["train_rows"] / 70, color="#33607f", alpha=0.82)
    ax.set_title("Weekly model-update timeline")
    ax.set_ylabel("GPU seconds")
    ax.grid(True, alpha=0.2)

    ax = axes[2, 1]
    for column, color in [
        ("fee", "#d47a2a"),
        ("spread", "#e2b33c"),
        ("impact", "#b53a46"),
        ("funding", "#33607f"),
    ]:
        ax.plot(attribution.index, attribution[column], label=column, color=color, linewidth=1.5)
    ax.axhline(0, color="#7f8c9b", linewidth=0.8)
    ax.set_title("Cumulative P&L attribution")
    ax.set_ylabel("USDT")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False, ncols=4)

    for ax in axes.flat:
        ax.tick_params(axis="x", rotation=20)
    fig.text(
        0.5,
        0.012,
        f"Net {summary['total_return']:.4%} · Sharpe {summary['sharpe']:.4f} · max drawdown {summary['max_drawdown']:.4%} · "
        f"{len(ledger)} decisions · updates {sum(row['success'] for row in summary['updates'])}/{len(summary['updates'])}",
        ha="center",
        fontsize=11,
        color="#334155",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    path = FIGURES / "rolling_dashboard.png"
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)
    return path


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest() -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    release_paths = [
        "configs/r2_round10_spo.yaml",
        "artifacts/r2/llm/program_round8_insession.json",
        "artifacts/r2/rolling/round10_weekly_causal_v17/initial_model/model.pt",
        "artifacts/r2/rolling/round10_weekly_causal_v17/initial_model/stats.json",
        "artifacts/r2/rolling/round10_weekly_causal_v17/initial_model/tokenizer.json",
        "artifacts/r2/rolling/round10_weekly_causal_v17/initial_model/training_history.csv",
        "artifacts/r2/rolling/round10_weekly_causal_walk_v10/rolling_summary.json",
        "artifacts/r2/rolling/round10_weekly_causal_walk_v10/continuous_ledger.parquet",
        "scripts/r10_rolling_walkforward.py",
        "scripts/make_release_assets.py",
        "results/figures/architecture.png",
        "results/figures/architecture.svg",
        "results/figures/rolling_dashboard.png",
    ]
    release_paths.extend(str(path.relative_to(ROOT)) for path in sorted((ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v10").glob("update_*/model.pt")))
    release_paths.extend(str(path.relative_to(ROOT)) for path in sorted((ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v10").glob("update_*/rolling_metadata.json")))
    release_paths.extend(str(path.relative_to(ROOT)) for path in sorted((ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v10").glob("update_*/training_history.csv")))
    payload = {
        "release": "v1.0.1",
        "variant": "round10_weekly_causal_walk_v10",
        "files": [
            {
                "path": relative,
                "bytes": (ROOT / relative).stat().st_size,
                "sha256": _hash(ROOT / relative),
            }
            for relative in release_paths
        ],
    }
    path = RESULTS / "MANIFEST.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def verify(summary_path: Path, ledger_path: Path) -> None:
    summary = _read_json(summary_path)
    ledger = pd.read_parquet(ledger_path)
    updates = summary["updates"]
    assert len(updates) == 23 and all(row["success"] for row in updates)
    assert len(ledger) == summary["ledger_rows"] == 159
    assert bool(ledger["lp_solved"].all())
    expected_equity = ledger["previous_equity"] * (1 + ledger["net_return"])
    assert np.allclose(expected_equity, ledger["equity"], rtol=1e-12, atol=1e-8)
    dollar_cost = (
        ledger["fee"] * ledger["previous_equity"]
        + ledger["spread"] * ledger["previous_equity"]
        + ledger["impact"] * ledger["previous_equity"]
    ).sum()
    reported_cost = summary["total_fee"] + summary["total_spread"] + summary["total_impact"]
    assert np.isclose(dollar_cost, reported_cost, rtol=1e-10)
    assert np.isclose(ledger["equity"].iloc[-1], summary["final_equity"], rtol=1e-12)
    program = _read_json(ROOT / "artifacts/r2/llm/program_round8_insession.json")
    assert program["program"]["parameter_count"] == 4756
    assert program["program"]["provenance"]["constructor"] == "Codex in-session LLM construction"
    assert program["program"]["provenance"]["deterministic_fallback"] is False
    print(
        json.dumps(
            {
                "status": "ok",
                "net_return": summary["total_return"],
                "sharpe": summary["sharpe"],
                "max_drawdown": summary["max_drawdown"],
                "updates": len(updates),
                "ledger_rows": len(ledger),
                "dollar_cost": reported_cost,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    summary_path = ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v10/rolling_summary.json"
    ledger_path = ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v10/continuous_ledger.parquet"
    verify(summary_path, ledger_path)
    if not args.verify_only:
        architecture_path = architecture_figure()
        dashboard_path = rolling_dashboard(summary_path, ledger_path)
        manifest_path = manifest()
        print(architecture_path)
        print(dashboard_path)
        print(manifest_path)


if __name__ == "__main__":
    main()
