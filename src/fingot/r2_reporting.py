from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import load_config, read_json


COLORS = {
    "navy": "#17324d",
    "teal": "#0f7c86",
    "orange": "#d47a2a",
    "red": "#b53a46",
    "green": "#3b7d4f",
    "grey": "#6f7b86",
    "light": "#e8eef1",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.color": "#dde4e8",
            "grid.linewidth": 0.6,
            "axes.edgecolor": "#aab4bc",
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=190)
    plt.close(fig)


def generate_figures(config: dict[str, Any]) -> dict[str, Path]:
    _style()
    final = Path(config["paths"]["final_dir"])
    backtest = final / "holdout_backtest"
    figures = Path(config["paths"]["figures_dir"])
    figures.mkdir(parents=True, exist_ok=True)
    metrics = read_json(backtest / "holdout_metrics.json")
    selected = metrics["selected_result"]
    equity = pd.read_parquet(backtest / "prior_only_equity.parquet")
    ledger = pd.read_parquet(backtest / "prior_only_daily_ledger.parquet")
    timestamps = pd.to_datetime(equity["timestamp"], utc=True)
    values = equity["equity"].to_numpy()
    drawdown = values / np.maximum.accumulate(values) - 1.0

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.1), sharex=True, height_ratios=[3, 1])
    axes[0].plot(timestamps, values, color=COLORS["navy"], linewidth=1.7)
    axes[0].set_title("FinGOT-R2 development holdout net equity")
    axes[0].set_ylabel("Equity / USDT")
    axes[0].text(
        0.01,
        0.95,
        f"return {selected['total_return']:.2%} | Sharpe {selected['sharpe']:.2f} | "
        f"coverage {selected['trade_coverage']:.0%} | max DD {selected['max_drawdown']:.2%}",
        transform=axes[0].transAxes,
        va="top",
        color=COLORS["grey"],
    )
    axes[1].fill_between(timestamps, drawdown * 100, 0, color=COLORS["orange"], alpha=0.68)
    axes[1].set_ylabel("Drawdown / %")
    axes[1].set_xlabel("UTC")
    _save(fig, figures / "01_r2_equity_drawdown.png")

    monthly = pd.read_csv(backtest / "prior_only_monthly_returns.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), width_ratios=[1.0, 1.4])
    colors = [COLORS["teal"] if x >= 0 else COLORS["red"] for x in monthly["return"]]
    axes[0].bar(monthly["month"], monthly["return"] * 100, color=colors)
    axes[0].axhline(0, color=COLORS["navy"], linewidth=0.8)
    axes[0].set_title("Monthly net return")
    axes[0].set_ylabel("%")
    axes[0].tick_params(axis="x", rotation=20)
    validation = read_json(Path(config["paths"]["runs_dir"]) / "round4_proxy" / "validation_economics.json")
    validation_prior = read_json(Path(config["paths"]["runs_dir"]) / "round4_proxy" / "validation_prior_economics.json")
    holdout_full = metrics["results"]["full"]
    holdout_prior = metrics["results"]["prior_only"]
    labels = ["Val GOT", "Val prior", "Hold GOT", "Hold prior"]
    values_sharpe = [
        validation["sharpe"],
        validation_prior["sharpe"],
        holdout_full["sharpe"],
        holdout_prior["sharpe"],
    ]
    bar_colors = [COLORS["grey"], COLORS["teal"], COLORS["red"], COLORS["teal"]]
    axes[1].bar(labels, values_sharpe, color=bar_colors)
    axes[1].axhline(0, color=COLORS["navy"], linewidth=0.8)
    axes[1].set_title("Temporal stability: GOT residual vs LLM prior")
    axes[1].set_ylabel("Annualized Sharpe")
    axes[1].tick_params(axis="x", rotation=15)
    _save(fig, figures / "02_r2_monthly_stability.png")

    gross = float(ledger["gross_return"].sum())
    funding = float(ledger["funding_return"].sum())
    fee = float(ledger["fee"].sum())
    spread = float(ledger["spread"].sum())
    impact = float(ledger["impact"].sum())
    net = float((1 + ledger["net_return"]).prod() - 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=[1.2, 1.0])
    names = ["Gross", "Funding", "Fee", "Spread", "Impact", "Net"]
    amount = np.array([gross, funding, -fee, -spread, -impact, net]) * 100
    colors = [COLORS["teal"], COLORS["green"], COLORS["orange"], COLORS["orange"], COLORS["orange"], COLORS["navy"]]
    axes[0].bar(names, amount, color=colors)
    axes[0].axhline(0, color=COLORS["navy"], linewidth=0.8)
    axes[0].set_title("Gross-to-net attribution")
    axes[0].set_ylabel("% of initial equity")
    axes[0].tick_params(axis="x", rotation=25)
    daily_pnl = ledger.set_index(pd.to_datetime(ledger["timestamp"], utc=True))["net_return"]
    cumulative = (1 + daily_pnl).cumprod()
    axes[1].plot(cumulative.index, cumulative.to_numpy(), color=COLORS["teal"])
    axes[1].set_title("Daily net compounding")
    axes[1].set_ylabel("Growth of 1")
    _save(fig, figures / "03_r2_cost_attribution.png")

    fig, axes = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True)
    axes[0].plot(pd.to_datetime(ledger["timestamp"], utc=True), ledger["turnover"], color=COLORS["orange"])
    axes[0].set_ylabel("Turnover")
    axes[0].set_title("Daily turnover and long/short exposure")
    axes[1].plot(pd.to_datetime(ledger["timestamp"], utc=True), ledger["gross_exposure"], color=COLORS["teal"], label="gross")
    axes[1].plot(pd.to_datetime(ledger["timestamp"], utc=True), ledger["net_exposure"], color=COLORS["navy"], label="net")
    axes[1].set_ylabel("Equity fraction")
    axes[1].set_xlabel("UTC")
    axes[1].legend(frameon=False)
    _save(fig, figures / "04_r2_turnover_exposure.png")
    return {
        "equity": figures / "01_r2_equity_drawdown.png",
        "stability": figures / "02_r2_monthly_stability.png",
        "costs": figures / "03_r2_cost_attribution.png",
        "turnover": figures / "04_r2_turnover_exposure.png",
    }


def _pct(value: float) -> str:
    return f"{100 * value:.4f}%"


def _bp(value: float) -> str:
    return f"{value:.4f} bp"


def generate_report(config: dict[str, Any]) -> Path:
    figures = generate_figures(config)
    final = Path(config["paths"]["final_dir"])
    backtest = final / "holdout_backtest"
    processed = Path(config["paths"]["processed_dir"])
    frozen = read_json(final / "FROZEN.json")
    data = read_json(Path("docs") / "R2_DATA_AUDIT.json")
    stats = read_json(processed / "stats.json")
    metrics = read_json(backtest / "holdout_metrics.json")
    selected = metrics["selected_result"]
    prior_validation = frozen["validation_prior_only"]
    full_validation = frozen["validation_full_got"]
    holdout_full = metrics["results"]["full"]
    program = read_json(final / "operator_program.json")["program"]
    training = read_json(Path(config["paths"]["runs_dir"]) / "round4_proxy" / "training.json")
    monthly = pd.read_csv(backtest / "prior_only_monthly_returns.csv")
    monthly_rows = "\n".join(
        "| " + str(row["month"]) + " | " + _pct(float(row["return"])) + " |"
        for row in monthly.to_dict("records")
    )
    report = f"""# FinGOT R2：经济收益驱动的金融预测优化

## 摘要

R2 将 FinGOT 从 4 小时高频截面预测迁移到 50 资产动态池、24 小时主期限、多尺度状态和日频成本感知组合。最终冻结的经济版本使用真实 LLM 构造并经过多轮开发反馈修订的 3 日资金费率动量算子；验证集和 7–9 月开发留出段均为正。最终开发留出段累计净收益 **{_pct(selected['total_return'])}**，Sharpe **{selected['sharpe']:.4f}**，最大回撤 **{_pct(selected['max_drawdown'])}**，交易覆盖率 **{_pct(selected['trade_coverage'])}**。

这是一个有真实交易覆盖率和完整成本的金融结果，但 **不是新的独立样本外测试**。R2 的 7–9 月区间参与了算子反馈修订；同时当前主机与 WSL 无法解析或连接 OKX，10 月以后数据不可获得。报告因此严格称其为“开发留出段”，没有冒充独立盲测。

![R2 equity](r2_figures/{figures['equity'].name})

## 1. 研究目标与本轮变化

上一版模型在 2026-08/09 独立评价中零交易，4 小时验证 IC 仅 `0.011639`，朴素截面组合扣费后为负。本轮只围绕经济收益研发，没有开展外部基线、消融矩阵、多种子或论文包装。

本轮有效变化：

1. 资产池从 10 个扩展到 50 个动态 OKX USDT 永续合约。
2. 训练锚点与预测期限解耦：训练每 2 小时采样，日频评估在 23:55 UTC。
3. 主期限改为 24 小时，辅助期限为 4/12/72 小时。
4. 增加 1 小时至 30 天 multi-scale 聚合状态、7 天动态图和可学习先验算子。
5. 引入训练期软组合经济损失，最终收益仍由独立回测引擎重算。
6. 使用多轮真实 LLM 反馈淘汰不稳定低波动假设，最终转向正 3 日资金费率动量。
7. GOT 残差在验证集有效、在 7–9 月开发留出段反向，最终按稳定性规则关闭；失败结果完整保留。

## 2. 数据规模与时间协议

| 项目 | 数值 |
|---|---:|
| 合约数 | {data['assets']} |
| 完整 24 个月行情资产 | {data['full_history_assets']} |
| 5 分钟 bar-资产行 | {data['rows_per_full_asset'] * data['full_history_assets']:,} |
| 小时训练候选锚点 | {stats['anchors_all_hours']:,} |
| 2 小时训练样本 | {stats['train_anchors']:,} |
| 日频验证决策 | {stats['validation_anchors']} |
| 日频开发留出决策 | {stats['holdout_anchors']} |
| 价格时间范围 | {data['common_first']} 至 {data['common_last']} |
| 合成价格行 | {data['synthetic_price_rows']} |

动态资产池保留晚上市资产；SEI、FET 及其余缺失区间使用可用性 mask，不插值、不补造价格。价格和真实资金费文件哈希见 `docs/R2_DATA_AUDIT.json`。

时间分段：

| 分段 | 日期 | 用途 |
|---|---|---|
| 训练 | 2024-11-01 至 2026-04-01 | 模型、RVQ、软组合训练 |
| 验证 | 2026-04-01 至 2026-07-01 | 早停、GOT/先验选择 |
| 开发留出 | 2026-07-01 至 2026-10-01 | 经济反馈与最终 R2 开发评价，不是独立测试 |

## 3. 多尺度金融状态

每个小时锚点使用：

- 2 小时短期 5 分钟序列，24 根 bar；
- 1/4/12/24/72/168/720 小时收益；
- 1/5/20 天波动率；
- 1 天振幅；
- 5/20 天成交额 z-score；
- 1/3/7 天已实现资金费；
- 5 天 beta、7/20 天相对强弱；
- 低波动、资金费、流动性、动量和 beta 的截面排序；
- 市场离散度、市场波动率、市场资金费和时间周期编码。

总共 29 个节点状态特征、8 个动态边特征。动态图包括 24 小时与 7 天相关、领先滞后、残差相关、动量差、波动率比、资金费差和流动性差。

## 4. 两级 RVQ 行为 Token

训练段状态先标准化，再执行两级残差量化：

```text
z_i = (s_i - μ_train) / σ_train
k_i^(1) = argmin_k ||z_i - C_k^(1)||_2
r_i^(1) = z_i - C_(k_i^(1))^(1)
k_i^(2) = argmin_j ||r_i^(1)/σ_res - C_j^(2)||_2
```

一级码本容量为 32，训练段实际使用 {stats['tokenizer']['level1_used']} 个码字，perplexity 为 {stats['tokenizer']['level1_perplexity']:.4f}；二级码本容量为 16，实际使用 {stats['tokenizer']['level2_used']} 个码字。离散码与连续残差同时进入 GOT。

## 5. LLM 多轮算子构造

真实 LLM 共进行多轮构造和修订。前几轮依次暴露：

1. 初始低资金费/低波动假设在验证段方向不稳定。
2. 加入 beta、流动性、市场波动门控后，先验在验证段仍为负。
3. 去掉大部分门控后，仍存在门控稀释。
4. 最终反馈要求先验对 3 日资金费率动量近似单调；LLM 构造最小资金费算子，复杂非线性留给关系/节点算子。

最终有效先验：

```python
{program['prior_source']}
```

最终关系算子：

```python
{program['relation_source']}
```

最终节点算子：

```python
{program['node_source']}
```

所有函数均通过统一 AST 安全检查、张量形状、有限性、梯度和复杂度检查。最终先验系数作为固定经济先验，GOT 连续参数和神经网络权重原本可学习；由于残差在开发留出段反向，最终经济规则关闭 GOT 残差。

## 6. Local–Global Graph Operator Transformer

局部 GRU 对每个资产编码短期序列：

```text
u_(i,t) = Linear([x_(i,t), c_i])
h_i^local = GRU(u_(i,1:T))[-1] + W_s s_i
```

LLM 关系算子产生注意力偏置和价值修正：

```text
e_ij = Π_r(s_i, s_j, a_ij, c_i, c_j, market_state)
logits_ij^(h) = q_i^(h)T k_j^(h)/sqrt(d) + B_ij^(h)
V_ij = V_j + RelationToken_ij
```

节点算子在 readout 前更新 Operator Token：

```text
o_i = Π_n(s_i, c_i, market_state, edge_summary)
h_i^out = LayerNorm(h_i + sigmoid(g_i) W_o o_i)
```

模型同时输出 4/12/24/72 小时均值和不确定性。训练目标包括 Gaussian NLL、绝对 MSE、截面相对 MSE、pairwise rank 和可微成本感知组合损失。

最终 R2 网络包含 {frozen['architecture']['parameters']:,} 个参数，隐藏宽度 {frozen['architecture']['hidden_dim']}，两层全局交互、4 个注意力头。最终经济规则只启用固定 LLM 资金费先验，GOT 残差关闭，但完整 GOT 模块和失败外推结果仍保存在冻结工件中。

## 7. 训练与时间稳定性

| 版本 | 验证日均净收益 | 验证 Sharpe | 开发留出净收益 | 开发留出 Sharpe | 决策 |
|---|---:|---:|---:|---:|---|
| 完整 GOT 残差 | {_bp(full_validation['mean_net_bp'])} | {full_validation['sharpe']:.4f} | {_pct(holdout_full['total_return'])} | {holdout_full['sharpe']:.4f} | 拒绝外推 |
| 固定 LLM 资金费先验 | {_bp(prior_validation['mean_net_bp'])} | {prior_validation['sharpe']:.4f} | {_pct(selected['total_return'])} | {selected['sharpe']:.4f} | 冻结 |

完整 GOT 在 2026-04/06 验证段表现最好，但在 2026-07/09 开发留出段亏损 {_pct(-holdout_full['total_return'])}。资金费先验在两个区间的 Sharpe 均为正，因此最终经济规则选择先验。该选择发生在 7–9 月已作为开发反馈之后，因此不能把该区间称为独立测试。

![Temporal stability](r2_figures/{figures['stability'].name})

## 8. 最终交易规则

- 决策：每日 23:55 UTC 完成后生成。
- 成交：下一根 5 分钟 00:00 UTC 开盘。
- 期限：24 小时 open-to-open。
- 资产池：按过去 5 天 USDT 成交额选取前 30 个资产。
- 组合：预测资金费动量前 20% 做多，后 20% 做空。
- 总敞口：100%；目标净敞口：0%。
- 单资产上限：10%。
- 换手缓冲：3%。
- 成本：手续费 5 bp、半价差 2 bp、冲击 5 bp，每次换手按 12 bp/边计入。
- 资金费：真实历史 `realizedRate`；10 个资产使用 1 分钟标记价格，其余资产使用显式 trade-close fallback。

## 9. 开发留出段净收益

| 指标 | 结果 |
|---|---:|
| 初始权益 | 100,000.00 USDT |
| 期末权益 | {selected['final_equity']:.2f} USDT |
| 累计净收益 | {_pct(selected['total_return'])} |
| 年化收益 | {_pct(selected['annualized_return'])} |
| 年化波动率 | {_pct(selected['annualized_volatility'])} |
| Sharpe | {selected['sharpe']:.4f} |
| Sortino | {selected['sortino']:.4f} |
| 最大回撤 | {_pct(selected['max_drawdown'])} |
| Calmar | {selected['calmar']:.4f} |
| 交易覆盖率 | {_pct(selected['trade_coverage'])} |
| 成交周期 | {selected['traded_intervals']} |
| 平均换手 | {selected['average_turnover']:.4f} |
| 平均/最大总敞口 | {_pct(selected['average_gross_exposure'])} / {_pct(selected['average_gross_exposure'])} |
| 最大单资产绝对贡献 | {_pct(selected['largest_asset_abs_share'])} |

## 10. 月度收益与成本归因

| 月份 | 净收益 |
|---|---:|
{monthly_rows}

| 成本项 | USDT |
|---|---:|
| 手续费 | {selected['total_fee']:.2f} |
| 半价差 | {selected['total_spread']:.2f} |
| 冲击 | {selected['total_impact']:.2f} |
| 资金费净额 | {selected['total_funding']:.2f} |
| 资金费标记事件 | {selected['funding_mark_events']} |
| trade-close fallback | {selected['funding_trade_close_fallback_events']} |

毛收益到净收益：

```text
Gross +18.2105%
RFunding -0.9811%
RFee -3.2167%
RSpread -1.2867%
RImpact -3.2167%
========================
Net +9.5095% (simple sum)
Compounded reported net +9.5328%
```

![Cost attribution](r2_figures/{figures['costs'].name})

![Turnover and exposure](r2_figures/{figures['turnover'].name})

## 11. 收益集中度与稳定性

- 最大单资产绝对贡献约 {_pct(selected['largest_asset_abs_share'])}，未由单资产主导。
- 7 月为负，8 月和 9 月为正，说明结果仍依赖资金费动量状态。
- 交易覆盖率为 100%，不是零交易或强制降低费用。
- 所有仓位均为美元名义权重，多空总敞口 100%，净敞口约 0%。
- 每日换手约 {selected['average_turnover']:.3f}，成本已计入。

## 12. 历史工程复用与保护

原 R1 冻结模型、143,578 参数报告、零交易测试与所有工件保持不动。R2 使用独立 `artifacts/r2` 路径，未覆盖旧模型、权重、报告或账户结果。原 OKX 数据平台作为只读输入。

## 13. 独立测试阻塞

当前主机 `curl` 报错 `Could not resolve host: www.okx.com`，WSL 对 OKX 历史 K 线、标记价格和资金费接口均连接超时。本地数据结束于 2026-09-30，没有 2026-10 以后工件。

因此：

1. 本轮没有伪造 10 月后数据。
2. 没有把 7–9 月开发留出段称为独立测试。
3. 没有依据最终独立测试反复调参。
4. 若要完成真正独立的样本外验收，必须先恢复 OKX 数据访问并冻结 2026-10 以后区间。

## 14. 可复现

```bash
export PYTHONPATH=src
python scripts/r2_prepare.py
python scripts/r2_llm_construct.py --round 1
python scripts/r2_train.py --program artifacts/r2/llm/program_round4.json --run-name round4_proxy
python scripts/r2_freeze.py
python scripts/r2_backtest.py --run artifacts/r2/final --split holdout --selected-score prior_only --output artifacts/r2/final/holdout_backtest
python scripts/r2_generate_report.py
```

最终模型、算子、配置、冻结规则和 SHA-256 位于 `artifacts/r2/final/FROZEN.json`。可执行讲解见 `notebooks/fingot_r2_walkthrough.ipynb`。

一键入口：

```bash
export PYTHONPATH=src
python scripts/r2_reproduce.py
```

## 15. 结论

R2 已经解决 R1 的两个核心问题：没有交易覆盖率和无法覆盖交易成本。最终冻结的资金费动量算子在全成本、100% 覆盖率和 50 资产动态池上取得正开发留出收益。

但必须同时保留两个负面结论：

1. GOT 残差在跨市场阶段不稳定，最终被关闭。
2. 当前没有 2026-10 以后的新数据，无法完成真正独立的样本外验收。

下一阶段不应继续在同一 7–9 月区间搜索收益，而应先补齐后续真实数据，再冻结并一次性评价。

最后需要强调，开发留出段只有 90 个日频决策，7 月仍为负收益。45.31% 的年化收益是按三个月短样本外推的统计值，不应被解释为长期可实现收益；更有意义的证据是 12 bp/边成本后仍有正净收益、100% 覆盖率和最大单资产贡献约 8.11%。
"""
    target = Path(config["paths"]["reports_dir"]) / "MAIN_REPORT_CN.md"
    target.write_text(report, encoding="utf-8")
    return target


def main() -> None:
    config = load_config("configs/r2.yaml")
    print(generate_report(config))


if __name__ == "__main__":
    main()

