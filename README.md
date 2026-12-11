# FinGOT

**FinGOT: LLM-Guided Operator Tokenization and Decision-Focused Learning for Quantitative Finance**

FinGOT is a research engine for OKX USDT-perpetual data: it turns causal market
state into two-level discrete RVQ tokens plus a continuous residual, executes
LLM-authored nonlinear discrete-continuous operators, iterates those operators
inside an Operator Transformer, and learns against a cost-aware portfolio
optimization problem rather than only a ranking metric.

The corrected release variant is **Round10 Weekly Rolling v10**. It is a retrospective
walk-forward research backtest on historical data. It is not an independent
blind test, live trading result, or investment recommendation.

![FinGOT architecture](results/figures/architecture.svg)

## Release result

The primary corrected result is a continuous-account weekly walk-forward using
matured 24-hour labels from 2026-07-01 through 2026-12-06. December 7-8 anchors
are excluded because their 24-hour exits are not mature. Every Friday, the
model is updated after 72-hour labels have fully matured. The same cost-aware
LP used by SPO+ makes the simulated portfolio decisions.

| Metric | Value |
|---|---:|
| Cumulative net return | **-17.6078%** |
| Final equity | **82,392.19 USDT** |
| Sharpe ratio | **-1.5366** |
| Maximum drawdown | **-20.4399%** |
| Decision ledger rows | 159 |
| Average turnover | 45.99% |
| Trade coverage | 100% |
| Successful weekly updates | 23 / 23 |
| LP solve success | 100% |
| Initial training + updates, RTX 5070 GPU | 853.0 seconds |

Monthly compounded net returns: July -5.0519%, August 2.9672%, September
-7.9579%, October -5.1982%, November -0.0157%, and December through December 6
-3.4025%. Cumulative dollar attribution is funding -1,345.96 USDT; fees
3,327.42 USDT; spread 1,330.97 USDT; and market impact 3,327.42 USDT.

![Round10 rolling result](results/figures/rolling_dashboard.png)

Numbers and plots are generated from
[rolling_summary.json](artifacts/r2/rolling/round10_weekly_causal_walk_v10/rolling_summary.json)
and [continuous_ledger.parquet](artifacts/r2/rolling/round10_weekly_causal_walk_v10/continuous_ledger.parquet).
The full Chinese report is [MAIN_REPORT_CN.md](reports/MAIN_REPORT_CN.md).

## Core technical features

- **Market data engineering** — synchronized 5-minute OHLCVA, realized funding,
  mark prices, liquidity, risk, cross-sectional ranks, and causal quality audits.
- **Discrete-continuous representation** — two-level RVQ behavior tokens retain
  market regimes while the continuous residual vector remains available.
- **LLM-guided operator construction** — the release program is a Codex
  in-session LLM construction with an external-provider 401 recorded in
  provenance. It is not a deterministic fallback and no API call is needed to
  run the released model.
- **Safe operator execution** — operator sources pass a restricted PyTorch AST
  contract and shape/finite-output/autograd checks before training.
- **Nonlinear joint operators** — discrete codes condition a 12x12 continuous
  state matrix; source and destination states interact through bilinear
  contraction. The released relation/node program has 4,756 learnable parameters.
- **Dynamic internal iteration** — state updates return to the operator, so new
  operator tokens are recomputed after Transformer feedback; the release uses
  two internal iterations.
- **Decision-focused learning** — SPO+ uses the same LP family as evaluation and
  propagates LP oracle subgradients through prediction, Transformer, tokenizer,
  operators, and state updates.
- **Portfolio optimization** — long/short net exposure is zero, gross exposure is
  capped, individual positions are capped, discretionary turnover is
  constrained, removed assets are forced flat even when mandatory exit turnover
  exceeds that cap, and drifted prior holdings are respected.
- **Continuous-account rolling backtesting** — cash equity, positions, drift,
  funding, fees, spread, impact, and turnover persist across model updates.

## Architecture and causal protocol

The offline pipeline fits RVQ and normalization on the training boundary only.
The initial 2026-06-30 cutoff uses 3,965 high-density training anchors and 58
causal validation anchors with no time overlap. Later Friday cutoffs use roughly
365 days whose longest 72-hour label has matured, then stop before the causal
validation interval. Continuous model parameters warm-start from the prior
week; RVQ codes and normalization stay frozen to avoid silently changing
discrete-token semantics.

The model predicts 4/12/24/72-hour price returns, future holding funding, and
uncertainty. SPO+ uses predicted net return as `c_hat`, realized net return as
`c_true`, and shifted cost `2*c_hat-c_true`. The LP oracle solves true and
shifted decisions from the same drifted prior state, asset universe, and
constraints. `logvar` is trained by Gaussian likelihood and does not enter the
linear LP.

More detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and result
boundaries are in [docs/RESULTS.md](docs/RESULTS.md).

## Repository map

| Path | Role |
|---|---|
| `src/fingot/r2_data.py` | aligned OKX panel, features, graphs, labels, causal splits |
| `src/fingot/tokenizer.py` | two-level RVQ tokens and continuous residual representation |
| `src/fingot/llm_ops.py` | LLM request/parse flow and frozen program loading |
| `src/fingot/operators.py` | restricted operator compiler and runtime |
| `src/fingot/r2_model.py` | dynamic Operator Transformer and prediction heads |
| `src/fingot/spo.py` | SPO+ LP oracle, value, and subgradient |
| `src/fingot/portfolio_optimizer.py` | cost-aware long/short LP |
| `src/fingot/r2_training.py` | staged prediction/economic training and rolling streams |
| `scripts/r10_rolling_walkforward.py` | weekly warm-start and continuous account engine |
| `scripts/draw_architecture.py` | release architecture SVG/PNG generator |
| `notebooks/fingot_walkthrough.ipynb` | released-artifact and metric walkthrough |
| `results/` | release figures and checksummed release manifest |

Historical R1-R10 experiment files remain local research provenance; this
repository intentionally does not upload the 11 GB full artifact tree.

## Installation

Use Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[gpu,data,dev]"
```

For CPU-only inspection, omit the `gpu` extra and install a supported PyTorch
build for your platform.

## Quick checks and walkthrough

```bash
export PYTHONPATH=src
python -m pytest -q
python scripts/make_release_assets.py --verify-only
jupyter execute notebooks/fingot_walkthrough.ipynb
```

The walkthrough loads frozen v1.0 artifacts, recomputes rolling metrics and
accounting from the continuous ledger, inspects the released operator source,
runs a small deterministic model forward, and executes a small LP. It does not
retrain the model or call an LLM API.

## Full data-to-backtest reproduction

OKX raw history is not redistributed. The downloader uses public OKX endpoints
and writes the layout expected by the research loader.

```bash
export PYTHONPATH=src
python scripts/download_okx_panel.py \
  --config configs/r2_round10_spo.yaml \
  --start 2024-11-01 --end 2026-12-09 \
  --mark-bar 1m --workers 2

python scripts/r2_prepare.py --config configs/r2_round10_spo.yaml
python scripts/r10_rolling_walkforward.py \
  --config configs/r2_round10_spo.yaml \
  --program artifacts/r2/llm/program_round8_insession.json \
  --processed artifacts/r2/processed_extended \
  --initial --output artifacts/r2/rolling/v1.0_initial

python scripts/r10_rolling_walkforward.py \
  --config configs/r2_round10_spo.yaml \
  --program artifacts/r2/llm/program_round8_insession.json \
  --processed artifacts/r2/processed_extended \
  --initial-run artifacts/r2/rolling/v1.0_initial/initial_model \
  --output artifacts/r2/rolling/v1.0_walk
```

The 1-minute mark download is large. `--mark-bar 5m` is a lighter engineering
check but does not reproduce the audited research run exactly.

## Release artifacts

The release contains the final configuration, operator program, initial model,
frozen tokenizer/normalization, 23 weekly update weights, per-update metadata
and training histories, rolling summary, continuous ledger, figures, and the
release manifest. Checksums are in
[results/MANIFEST.json](results/MANIFEST.json).

## Scope and limitations

- This is a retrospective walk-forward research backtest, not a fully
  independent blind test and not evidence of live profitability.
- Historical OKX data may include survivorship and listing-period effects.
- Research feedback, including operator iteration and protocol repair, preceded
  the reported 2026-07-12 window; therefore the window is development evidence.
- Costs use 5 bp fee, 2 bp half-spread, and 5 bp impact assumptions plus realized
  funding. Live execution can differ through latency, failures, borrow/shorting
  mechanics, depth, and venue rules.
- Do not deploy without fresh data, execution reconciliation, governance, risk
  limits, and independent out-of-time validation.

## License

Code is released under [MIT](LICENSE). OKX market data, third-party datasets,
and third-party checkpoints are not redistributed. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
