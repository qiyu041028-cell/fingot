# FinGOT · Repaired R2

[简体中文](README.zh-CN.md) · [Reproduction guide](docs/REPRODUCE.md) · [Notebook](notebooks/fingot.ipynb) · [Audit](docs/AUDIT.md)

**v16_r2** combines LLM-guided Operator Tokenization, a dynamic Operator Transformer and decision-focused learning for a market-neutral perpetual swap portfolio. The frozen run returned **+21.66917%** after simulated costs over **159 daily decisions**, with annualized Sharpe **2.110** and maximum drawdown **−8.00%**.

This is a retrospective development evaluation. The same dates informed model selection. A fixed 50-contract universe can introduce selection bias. Short positions generated **92.6%** of gross price P&L. TIA, AVAX and INJ together generated **64.2%**. These results do not establish independent out-of-sample or live profitability.

![Model and account](results/figures/architecture.png)

## From market history to positions

1. The [frozen LLM program](artifacts/r2/final_repaired/operator_program.json) combines discrete RVQ codes and continuous market states. Two codebooks of size 32 and 16 plus the residual feed four-channel node and relation operators. No live LLM call or credentials are needed.
2. A width-112 GRU encodes local history. Two attention layers run in each of two dynamic iterations with a 16-dimensional feedback state. The **453,906-parameter** model combines a gated funding prior with learned corrections over 4, 12, 24 and 72 hours.
3. Training uses prediction losses followed by economic fine-tuning with SPO+. The LP takes the 24-hour price forecast less predicted funding cost. A 60 bp turnover penalty and a 30% discretionary cap govern rebalancing. Execution is charged separately at 12 bp per unit of absolute weight change.
4. The initial fit is followed by 23 weekly warm starts. Capital and positions carry across updates. [Configuration](configs/v16_r2.yaml) · [Weights and ledger](artifacts/r2/rolling/v16_r2/)

## Continuous results

Signals span 1 July through 6 December 2026 UTC. Initial capital of 100,000 USDT grew to **121,669.17 USDT**. Average daily turnover was 26.40%. The final account is marked to market without an additional liquidation charge.

![Daily net return and drawdown](results/figures/account.png)

| Component | USDT |
|---|---:|
| Long price P&L | +2,213.93 |
| Short price P&L | +27,638.69 |
| Funding | −2,538.73 |
| Fees / half-spread / impact | −2,351.96 / −940.79 / −2,351.96 |
| Net P&L | **+21,669.17** |

Components are rounded independently. [Monthly table](results/monthly.csv) uses signal months. December includes six days. Costs assume 5 bp fees, 2 bp half-spread and 5 bp impact with no order queue simulation.

![Monthly results and costs](results/figures/attribution.png)

## Training and verification

![Training history](results/figures/training.png)

The two initial stages have different objectives. The third plot shows the final logged weighted SPO+ loss of each update. Validation determines the checkpoint used for trading.

From a clean environment with Python 3.10+ and a compatible PyTorch installation, run the following at the package root.

```bash
python -m pip install -e ".[dev]"
python scripts/verify.py
python -m pytest -q
jupyter notebook notebooks/fingot.ipynb
```

The offline check validates hashes, model loading, weekly continuity, costs and account metrics. Two tests need the local panel. [Full instructions](docs/REPRODUCE.md) cover licensed input preparation, prediction replay, the independent cash-flow audit and optional retraining into a separate directory. Raw exchange files are excluded.
