from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]


def notebook() -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    }
    cells = []

    def md(source: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))

    def code(source: str) -> None:
        cells.append(nbf.v4.new_code_cell(dedent(source).strip()))

    md(r"""
    # FinGOT v1.0 walkthrough

    This notebook inspects the corrected **Round10 Weekly Rolling v10** artifacts.

    There are two clearly separated kinds of computation:

    1. **Frozen result reconstruction**: read `rolling_summary.json` and the real `continuous_ledger.parquet`, then recompute headline metrics and dollar accounting.
    2. **Offline model/LP smoke example**: load the released operator and weights, then run a small deterministic synthetic tensor through the model and LP. This is not a market-data forecast and does not call an LLM API.

    This notebook does not retrain, refit RVQ, re-download data, or perform a new backtest.
    """)

    md("## 1. Paths and frozen result loading")
    code(r"""
    from pathlib import Path
    import json
    import sys

    import numpy as np
    import pandas as pd
    import torch

    ROOT = Path.cwd()
    while not (ROOT / "pyproject.toml").exists():
        ROOT = ROOT.parent
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))

    RESULT_DIR = ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v10"
    INITIAL_DIR = ROOT / "artifacts/r2/rolling/round10_weekly_causal_v17/initial_model"
    PROGRAM_PATH = ROOT / "artifacts/r2/llm/program_round8_insession.json"

    summary = json.loads((RESULT_DIR / "rolling_summary.json").read_text())
    ledger = pd.read_parquet(RESULT_DIR / "continuous_ledger.parquet")
    ledger["anchor_timestamp"] = pd.to_datetime(ledger["anchor_timestamp"], utc=True)
    summary, ledger.shape
    """)

    md("## 2. Recompute the frozen rolling metrics")
    md(r"""
    The key integrity condition is that each period compounds from actual prior equity:

    `equity[t] = previous_equity[t] * (1 + net_return[t])`.
    """)
    code(r"""
    recomputed = {
        "ledger_rows": int(len(ledger)),
        "final_equity": float(ledger["equity"].iloc[-1]),
        "net_return": float(ledger["equity"].iloc[-1] / summary["initial_equity"] - 1),
        "daily_mean_bp": float(ledger["net_return"].mean() * 1e4),
        "sharpe": float(ledger["net_return"].mean() / ledger["net_return"].std() * np.sqrt(365)),
        "max_drawdown": float((ledger["equity"] / ledger["equity"].cummax() - 1).min()),
        "average_turnover": float(ledger["turnover"].mean()),
        "trade_coverage": float((ledger["turnover"] > 1e-10).mean()),
        "lp_solved_fraction": float(ledger["lp_solved"].mean()),
    }

    compounding_ok = np.allclose(
        ledger["previous_equity"] * (1 + ledger["net_return"]),
        ledger["equity"],
        rtol=1e-12,
        atol=1e-8,
    )
    updates = pd.DataFrame(summary["updates"])
    metrics = pd.DataFrame([recomputed])
    assert compounding_ok
    assert len(updates) == 23 and updates["success"].all()
    assert recomputed["lp_solved_fraction"] == 1.0
    metrics
    """)

    md("## 3. Recompute real dollar attribution")
    md("Fee, spread, impact, and funding fractions are converted with the account equity at the start of each period.")
    code(r"""
    attribution = pd.DataFrame({
        "funding": ledger["funding_return"] * ledger["previous_equity"],
        "fee": ledger["fee"] * ledger["previous_equity"],
        "spread": ledger["spread"] * ledger["previous_equity"],
        "impact": ledger["impact"] * ledger["previous_equity"],
    }).sum().rename("USDT")

    total_cost = attribution[["fee", "spread", "impact"]].sum()
    reported_cost = summary["total_fee"] + summary["total_spread"] + summary["total_impact"]
    assert np.isclose(total_cost, reported_cost)
    pd.concat([attribution.to_frame(), pd.Series({"total_cost": total_cost}, name="USDT")])
    """)

    md("## 4. Real monthly result")
    code(r"""
    ledger["month"] = ledger["anchor_timestamp"].dt.strftime("%Y-%m")
    monthly = ledger.groupby("month")["net_return"].apply(
        lambda values: float(np.prod(1 + values) - 1)
    ).rename("net_return")
    pd.concat([monthly.to_frame(), ledger.groupby("month")["turnover"].mean()], axis=1)
    """)

    md("## 5. Real charts from the release")
    code(r"""
    from IPython.display import Image, display

    display(Image(filename=str(ROOT / "results/figures/rolling_dashboard.png")))
    display(Image(filename=str(ROOT / "results/figures/architecture.png")))
    """)

    md("## 6. Released LLM operator provenance")
    md(r"""
    The operator was constructed by a Codex in-session LLM. The external provider
    returned 401, so this is neither a successful external API call nor a
    deterministic fallback. The released JSON is executable offline.
    """)
    code(r"""
    program_payload = json.loads(PROGRAM_PATH.read_text())
    program = program_payload["program"]
    provenance = program["provenance"]
    contract = program_payload["contract"]
    assert program["parameter_count"] == 4756
    assert provenance["constructor"] == "Codex in-session LLM construction"
    assert provenance["deterministic_fallback"] is False

    pd.Series({
        "description": program["description"],
        "parameter_count": program["parameter_count"],
        "constructor": provenance["constructor"],
        "external_provider_status": provenance["external_provider_status"],
        "deterministic_fallback": provenance["deterministic_fallback"],
        "contract_status": contract["status"],
        "relation_shape": str(contract["relation_shape"]),
        "node_shape": str(contract["node_shape"]),
    })
    """)

    md("## 7. Frozen tokenizer inspection")
    md("We reconstruct the released RVQ tokenizer and transform a deterministic synthetic state. No OKX market observation is used here.")
    code(r"""
    from fingot.tokenizer import ResidualBehaviorTokenizer

    tokenizer_payload = json.loads((INITIAL_DIR / "tokenizer.json").read_text())
    tokenizer = ResidualBehaviorTokenizer.from_dict(tokenizer_payload)

    rng = np.random.default_rng(42)
    state_features = json.loads((INITIAL_DIR / "stats.json").read_text())["state_features"]
    demo_state = rng.normal(0, 1, size=(8, len(state_features))) * 0.01
    tokenized = tokenizer.transform(demo_state)
    pd.DataFrame({
        "asset": np.arange(len(tokenized.code1)),
        "rvq_level_1": tokenized.code1,
        "rvq_level_2": tokenized.code2,
        "continuous_residual_rms": np.sqrt(np.mean(tokenized.residual ** 2, axis=1)),
    })
    """)

    md("## 8. Frozen model and dynamic forward")
    md("This is a real weight load and forward pass, but the input is deterministic synthetic smoke-test data, not a market forecast.")
    code(r"""
    from fingot.utils import load_config
    from r10_rolling_walkforward import build_model

    config = load_config(ROOT / "configs/r2_round10_spo.yaml")
    model = build_model(config, INITIAL_DIR, str(PROGRAM_PATH), torch.device("cpu"))
    checkpoint = torch.load(INITIAL_DIR / "model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    nodes = 8
    steps = 24
    stats = json.loads((INITIAL_DIR / "stats.json").read_text())
    torch.manual_seed(42)
    local_seq = torch.randn(1, nodes, steps, len(stats["local_features"]))
    state_raw = torch.from_numpy(demo_state[None].astype(np.float32))
    graph_raw = torch.rand(1, nodes, nodes, len(stats["edge_features"]))
    code1 = torch.from_numpy(tokenized.code1[None])
    code2 = torch.from_numpy(tokenized.code2[None])
    residual = torch.from_numpy(tokenized.residual[None])
    mask = torch.ones(1, nodes, dtype=torch.bool)

    with torch.no_grad():
        output = model(local_seq, state_raw, graph_raw, code1, code2, residual, mask)

    architecture = model.architecture_summary()
    pd.DataFrame(
        {
            "value": [
                architecture["parameters"],
                architecture["hidden_dim"],
                architecture["global_layers"],
                model.dynamic_iterations,
                str(tuple(output["mu_scaled"].shape)),
                str(tuple(output["funding_prediction"].shape)),
                float(output["mu_scaled"].std()),
                len(model.iteration_diagnostics),
            ]
        },
        index=[
            "model_parameters",
            "hidden_dim",
            "global_layers",
            "dynamic_iterations",
            "return_prediction_shape",
            "funding_prediction_shape",
            "return_prediction_std",
            "internal_iterations",
        ],
    )
    """)

    md("## 9. Cost-aware LP smoke example")
    md("The LP uses the model's synthetic primary-horizon scores only to demonstrate constraint handling. It is not a portfolio recommendation.")
    code(r"""
    from fingot.portfolio_optimizer import optimize_portfolio

    previous_weights = np.zeros(nodes)
    decision = optimize_portfolio(
        expected_return=output["mu_scaled"][0, :, 2].numpy(),
        previous_weights=previous_weights,
        valid_mask=np.ones(nodes, dtype=bool),
        asset_cap=0.10,
        max_gross=1.0,
        net_exposure=0.0,
        turnover_cost=0.0012,
        max_turnover=0.75,
    )
    assert decision.solved
    assert abs(decision.net) < 1e-7
    assert decision.gross <= 1.0 + 1e-7
    assert decision.turnover <= 0.75 + 1e-7
    assert np.max(np.abs(decision.weights)) <= 0.10 + 1e-7
    pd.Series(
        {
            "solved": decision.solved,
            "gross_exposure": decision.gross,
            "net_exposure": decision.net,
            "turnover": decision.turnover,
            "active_positions": int(np.count_nonzero(np.abs(decision.weights) > 1e-10)),
            "max_absolute_weight": float(np.max(np.abs(decision.weights))),
        },
        name="LP smoke example",
    )
    """)

    md(r"""
    ## 10. Scope

    The metrics in sections 2-5 are reconstructed from frozen research artifacts.
    The model and LP results in sections 7-9 are smoke tests on deterministic
    synthetic inputs. Neither part is an independent blind test or live-trading
    result.
    """)
    nb["cells"] = cells
    target = ROOT / "notebooks/fingot_walkthrough.ipynb"
    nbf.write(nb, target)
    print(target, len(nb["cells"]))


if __name__ == "__main__":
    notebook()
