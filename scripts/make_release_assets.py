from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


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
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 9.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5,
        0.97,
        "FinGOT v1.0 — LLM-guided Operator Tokenization and Decision-Focused Learning",
        ha="center",
        fontsize=16,
        weight="bold",
        color="#132436",
    )

    _box(ax, 0.03, 0.80, 0.30, 0.13, "1. OKX market data plane", [
        "50 USDT perpetuals · 5m OHLCVA",
        "mark price, realized funding, liquidity",
        "timestamp alignment and quality audit",
        "causal train/valid/decision boundaries",
    ], "#e8f2f8")
    _box(ax, 0.36, 0.80, 0.30, 0.13, "2. Discrete-continuous state", [
        "multi-horizon returns, risk, beta, ranks",
        "local 24-bar sequences and causal edges",
        "two-level RVQ behavior codes",
        "continuous residual vector retained",
    ], "#e8f2f8")
    _box(ax, 0.69, 0.80, 0.28, 0.13, "3. LLM operator program", [
        "offline Codex in-session construction",
        "restricted PyTorch AST contract",
        "shape / finite / autograd checks",
        "no external API needed at inference",
    ], "#eaf4ea")

    _box(ax, 0.05, 0.60, 0.44, 0.14, "4. Joint operator mathematics", [
        "U(c)=cU_c; A(c)=W_A+W_U U(c)",
        "h=A(c)x; B(h_s,h_d)=W₂(h_s ⊙ h_d)",
        "16 channels · 4,756 learnable parameters",
        "state-conditioned node and relation paths",
    ], "#eaf4ea")
    _box(ax, 0.56, 0.60, 0.41, 0.14, "5. Dynamic iteration, k=0,1", [
        "Oᵏ=Operator(c,x,sᵏ)",
        "Tᵏ=OperatorTokenize(c,x,Oᵏ)",
        "Hᵏ⁺¹=OperatorTransformer(Tᵏ)",
        "sᵏ⁺¹=StateUpdate(sᵏ,Hᵏ⁺¹)",
    ], "#fdeeee")

    _box(ax, 0.03, 0.39, 0.31, 0.14, "6. Multi-horizon prediction", [
        "4 / 12 / 24 / 72h price return",
        "future funding cost prediction",
        "Gaussian uncertainty head",
        "operator prior + learned residual",
    ], "#eef2fb")
    _box(ax, 0.38, 0.39, 0.28, 0.14, "7. SPO+ decision loss", [
        "c_hat = predicted net return",
        "c_true = realized net return",
        "shifted cost = 2c_hat - c_true",
        "LP subgradient reaches full network",
    ], "#eef2fb")
    _box(ax, 0.70, 0.39, 0.27, 0.14, "8. Cost-aware LP", [
        "max E[net return] - turnover cost",
        "net=0; gross≤100%; |w|≤10%",
        "turnover≤75%; forced exit supported",
        "uses drifted previous portfolio",
    ], "#eef2fb")

    _box(ax, 0.05, 0.18, 0.42, 0.13, "9. Continuous account backtest", [
        "real funding events and full fees/spread/impact",
        "cash equity, positions, drift and turnover",
        "unified LP is the primary evaluation lens",
        "fixed quantile portfolios retained as diagnostics",
    ], "#f4eee6")
    _box(ax, 0.54, 0.18, 0.42, 0.13, "10. Weekly rolling learning", [
        "Friday cutoff; 72h labels fully mature",
        "~365d train + 40d causal validation",
        "warm-start continuous model parameters",
        "RVQ and normalization frozen at initial cutoff",
    ], "#f4eee6")

    for x0, x1, label in [
        ((0.51, 0.80), (0.27, 0.740), "tokens + residual"),
        ((0.83, 0.80), (0.76, 0.740), "safe program"),
        ((0.27, 0.600), (0.27, 0.530), "Oᵏ"),
        ((0.70, 0.600), (0.70, 0.530), "Hᵏ"),
        ((0.34, 0.390), (0.52, 0.390), "y_hat"),
        ((0.66, 0.390), (0.75, 0.390), "z_true / z_shifted"),
        ((0.84, 0.390), (0.40, 0.310), "w*"),
        ((0.26, 0.180), (0.75, 0.180), "causal feedback"),
    ]:
        _arrow(ax, x0, x1, label)

    ax.text(
        0.5,
        0.08,
        "Retrospective walk-forward research backtest · historical OKX data · not an independent blind test or investment advice",
        ha="center",
        fontsize=9,
        color="#64748b",
    )
    path = FIGURES / "architecture.png"
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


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
        "FinGOT v1.0 — Round10 Weekly Rolling v9 (retrospective walk-forward research backtest)",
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
        "artifacts/r2/rolling/round10_weekly_causal_v16/initial_model/model.pt",
        "artifacts/r2/rolling/round10_weekly_causal_v16/initial_model/stats.json",
        "artifacts/r2/rolling/round10_weekly_causal_v16/initial_model/tokenizer.json",
        "artifacts/r2/rolling/round10_weekly_causal_v16/initial_model/training_history.csv",
        "artifacts/r2/rolling/round10_weekly_causal_walk_v9/rolling_summary.json",
        "artifacts/r2/rolling/round10_weekly_causal_walk_v9/continuous_ledger.parquet",
        "scripts/r10_rolling_walkforward.py",
        "scripts/make_release_assets.py",
        "results/figures/architecture.png",
        "results/figures/rolling_dashboard.png",
    ]
    release_paths.extend(str(path.relative_to(ROOT)) for path in sorted((ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v9").glob("update_*/model.pt")))
    release_paths.extend(str(path.relative_to(ROOT)) for path in sorted((ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v9").glob("update_*/rolling_metadata.json")))
    release_paths.extend(str(path.relative_to(ROOT)) for path in sorted((ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v9").glob("update_*/training_history.csv")))
    payload = {
        "release": "v1.0.0",
        "variant": "round10_weekly_causal_walk_v9",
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
    assert len(ledger) == summary["ledger_rows"] == 161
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
    summary_path = ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v9/rolling_summary.json"
    ledger_path = ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v9/continuous_ledger.parquet"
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
