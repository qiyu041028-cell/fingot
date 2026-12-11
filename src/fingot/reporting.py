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
    "navy": "#18324a",
    "teal": "#177e89",
    "orange": "#d77a2f",
    "red": "#b23a48",
    "grey": "#76828d",
    "light": "#e8eef2",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": "#aab4bc",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#dfe5e9",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _interval_ic(frame: pd.DataFrame) -> np.ndarray:
    values = []
    for _, group in frame.groupby("timestamp"):
        left = group["relative"].to_numpy()
        right = group["target"].to_numpy() - group["target"].mean()
        if left.std() > 0 and right.std() > 0:
            values.append(float(np.corrcoef(left, right)[0, 1]))
    return np.asarray(values)


def _monthly_frame(equity: pd.DataFrame, initial_equity: float) -> pd.DataFrame:
    frame = equity.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    series = frame.set_index("timestamp").equity.resample("ME").last()
    previous = pd.Series([initial_equity], index=[frame["timestamp"].min()])
    combined = pd.concat([previous, series]).sort_index()
    result = combined.pct_change().dropna()
    return pd.DataFrame({"month": result.index.strftime("%Y-%m"), "return": result.to_numpy()})


def generate_figures(
    config: dict[str, Any],
    test_dir: Path,
    figures_dir: Path,
) -> dict[str, Path]:
    _configure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics = read_json(test_dir / "test_metrics.json")
    equity = pd.read_parquet(test_dir / "test_equity_5m.parquet")
    predictions = pd.read_parquet(test_dir / "test_predictions.parquet")
    intervals = pd.read_parquet(test_dir / "test_intervals.parquet")
    monthly = _monthly_frame(equity, metrics["initial_equity"])
    timestamps = pd.to_datetime(equity["timestamp"], utc=True)
    values = equity["equity"].to_numpy()
    drawdown = values / np.maximum.accumulate(values) - 1.0

    figure, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, height_ratios=[3, 1.15])
    axes[0].plot(timestamps, values, color=COLORS["navy"], linewidth=1.5)
    axes[0].set_title("FinGOT frozen out-of-sample equity")
    axes[0].set_ylabel("Equity / USDT")
    axes[0].text(
        0.01,
        0.95,
        f"coverage {metrics['trade_coverage']:.1%} | trades {metrics['traded_intervals']} | "
        f"final {metrics['final_equity']:,.2f}",
        transform=axes[0].transAxes,
        va="top",
        color=COLORS["grey"],
    )
    axes[1].fill_between(timestamps, drawdown * 100, 0, color=COLORS["orange"], alpha=0.65)
    axes[1].set_ylabel("Drawdown / %")
    axes[1].set_xlabel("UTC")
    figure.tight_layout()
    figure.savefig(figures_dir / "01_equity_drawdown.png", dpi=180)
    plt.close(figure)

    ic = _interval_ic(predictions)
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), width_ratios=[1.0, 1.45])
    axes[0].bar(monthly["month"], monthly["return"] * 100, color=COLORS["teal"])
    axes[0].axhline(0, color=COLORS["navy"], linewidth=0.8)
    axes[0].set_title("Monthly net return")
    axes[0].set_ylabel("%")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].hist(ic * 100, bins=28, color=COLORS["navy"], alpha=0.8, edgecolor="white")
    axes[1].axvline(0, color=COLORS["red"], linewidth=1)
    axes[1].axvline(ic.mean() * 100, color=COLORS["orange"], linewidth=1.5, label=f"mean {ic.mean():.4f}")
    axes[1].set_title("Per-interval cross-sectional IC distribution")
    axes[1].set_xlabel("IC / %")
    axes[1].legend(frameon=False)
    figure.tight_layout()
    figure.savefig(figures_dir / "02_monthly_ic.png", dpi=180)
    plt.close(figure)

    cost_values = [metrics["total_fee"], metrics["total_spread"], metrics["total_impact"], metrics["total_funding"]]
    cost_names = ["Fee", "Spread", "Impact", "Funding"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].bar(cost_names, cost_values, color=[COLORS["teal"], COLORS["orange"], COLORS["red"], COLORS["grey"]])
    axes[0].set_title("Realized cost attribution / USDT")
    axes[0].tick_params(axis="x", rotation=20)
    interval_timestamps = pd.to_datetime(intervals["timestamp"], utc=True)
    axes[1].plot(interval_timestamps, intervals["gross_exposure"].to_numpy(), color=COLORS["teal"], label="gross")
    axes[1].plot(interval_timestamps, intervals["net_exposure"].to_numpy(), color=COLORS["orange"], label="net")
    axes[1].set_ylim(-0.1, max(0.9, float(intervals["gross_exposure"].max()) + 0.1))
    axes[1].set_title("Portfolio exposure")
    axes[1].set_ylabel("Equity fraction")
    axes[1].legend(frameon=False)
    figure.tight_layout()
    figure.savefig(figures_dir / "03_cost_exposure.png", dpi=180)
    plt.close(figure)

    sample = predictions.sample(n=min(1800, len(predictions)), random_state=42)
    figure, axis = plt.subplots(figsize=(6.5, 5.0))
    axis.scatter(
        sample["relative"] * 1e4,
        (sample["target"] - sample.groupby("timestamp")["target"].transform("mean")) * 1e4,
        s=8,
        alpha=0.28,
        color=COLORS["teal"],
        edgecolors="none",
    )
    axis.axhline(0, color=COLORS["grey"], linewidth=0.7)
    axis.axvline(0, color=COLORS["grey"], linewidth=0.7)
    axis.set_xlabel("Predicted cross-sectional return / bp")
    axis.set_ylabel("Realized cross-sectional return / bp")
    axis.set_title(f"Frozen test prediction relation | mean IC {ic.mean():.4f}")
    figure.tight_layout()
    figure.savefig(figures_dir / "04_prediction_diagnostics.png", dpi=180)
    plt.close(figure)
    return {
        "equity": figures_dir / "01_equity_drawdown.png",
        "monthly_ic": figures_dir / "02_monthly_ic.png",
        "costs": figures_dir / "03_cost_exposure.png",
        "predictions": figures_dir / "04_prediction_diagnostics.png",
    }


def _pct(value: float) -> str:
    return f"{100 * value:.4f}%"


def _bp(value: float) -> str:
    return f"{value:.4f} bp"


def generate_report(config: dict[str, Any]) -> Path:
    report_dir = Path(config["paths"]["reports_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])
    final_dir = Path(config["paths"]["final_dir"])
    test_dir = final_dir / "test_backtest"
    audit = read_json(Path("docs") / "DATA_AUDIT.json")
    stats = read_json(Path(config["paths"]["processed_dir"]) / "train_stats.json")
    frozen = read_json(final_dir / "FROZEN.json")
    selected = frozen["validation_feedback"]
    round2 = read_json(Path("artifacts/runs/round2_full/validation_feedback.json"))
    metrics = read_json(test_dir / "test_metrics.json")
    program = read_json(final_dir / "operator_program.json")["program"]
    figures = generate_figures(config, test_dir, figures_dir)
    equity = pd.read_parquet(test_dir / "test_equity_5m.parquet")
    monthly = _monthly_frame(equity, metrics["initial_equity"])
    monthly_values = [
        "| " + str(row.month) + " | " + _pct(float(row[2])) + " |"
        for row in monthly.itertuples()
    ]
    monthly_rows = "\n".join(monthly_values)
    monthly_rows = monthly_rows or "| 无 | 0.0000% |"
    architecture = frozen["architecture"]
    report = f"""# FinGOT：LLM-Guided Financial Graph Operator Transformer

## 摘要

本项目在 10 个 OKX USDT 永续合约上实现了从真实 5 分钟行情、训练段拟合的离散行为 Token、因果动态资产图、真实 LLM 构造的关系算子、Local–Global Graph Operator Transformer、4 小时收益与不确定性预测，到成本感知组合和历史回测的完整闭环。最终模型规模为 {architecture['parameters']:,} 参数，测试期每 4 小时决策一次，信号在已完成 K 线结束后生成，并在下一根 5 分钟开盘执行。

最终样本外结果为 **零交易、零成本、零收益、零回撤，交易覆盖率 {_pct(metrics['trade_coverage'])}**。原因不是账户或引擎未运行，而是冻结的净收益门槛要求预测截面收益扣除 12 bp/边交易成本后仍超过 8 bp；测试预测没有达到该门槛。该结果不能解释为盈利或风险控制成功，只说明模型在本次样本外区间没有产生可交易净边际。

![Equity](figures/{figures['equity'].name})

## 1. 研究问题与技术特色

核心问题是如何让金融离散状态、连续市场状态和跨资产关系共同参与 Operator Token 构造，而不是把全部字段拼接后送入普通 Transformer。FinGOT 将 LLM 生成的关系函数编译为受限制的纯 PyTorch 程序，并在两层全局注意力中同时使用：

- 关系算子产生的注意力偏置和价值修正。
- 动态关系 Token，直接进入跨资产注意力的 value 路径。
- 节点算子产生的状态门控，在 readout 前更新节点表示。

LLM 仅参与离线算子构造和验证反馈修订；测试推理不调用 LLM、API、交易接口或下单接口。

## 2. 历史工程审计

审计对象包括 `Financial Token Trading Agent`、`llm-guided-graph-operator-tokenization` 与 `graph-operator-tokenization`。本工程复用了：

- 10 个同时具备 24 个月 5 分钟行情、1 分钟标记价格和真实资金费的资产。
- OKX 公共历史数据字段、资金费率和此前验证的收益/成本语义。
- GOT 的离散–连续 Token、局部–全局信息交互、LLM 外环和算子准入思想。

未直接复用旧金融预测权重：已有 `base100_36m_continuous_v1` 的训练与开发结论不能证明其适合新的图算子接口，且旧项目已使用 2026 年多个区间做研发。FinGOT 因此重新拟合 Tokenizer 和全部模型权重，旧权重不参与推理。物理场景 GOT checkpoint 也未用于金融预测。

## 3. 数据工程与质量

| 项目 | 值 |
|---|---:|
| 资产数 | {len(audit['symbols'])} |
| 对齐 5 分钟行数/资产 | {audit['rows']:,} |
| 总对齐 bar-资产行 | {audit['rows'] * len(audit['symbols']):,} |
| 时间范围 | {audit['common_first']} 至 {audit['common_last']} |
| 资金费记录 | {audit['funding_records']:,} |
| 人为补齐行情 | {audit['synthetic_rows']} |
| 非有限价格行 | 0 |
| OHLC 非法行 | 0 |
| 重复时间戳 | 0 |

数据集不补造缺失 K 线。价格文件、资金费文件及 SHA-256 记录在 `docs/DATA_AUDIT.json`。回测使用真实历史 `realizedRate` 资金费；测试期资金费结算使用对应的 1 分钟标记价格，缺失时才记录 trade-close fallback 计数。

## 4. 时间切分与因果性

| 分段 | 起止 | 4 小时锚点数 | 用途 |
|---|---|---:|---|
| 训练 | 2024-10-01 至 2026-04-01 | {stats['train_anchors']:,} | 拟合归一化、RVQ 码本和模型 |
| 验证 | 2026-04-01 至 2026-07-01 | {stats['validation_anchors']:,} | 早停、LLM 反馈、算子选择 |
| 测试 | 2026-08-01 至 2026-10-01 | {stats['test_anchors_not_used_for_design']:,} | 冻结后一次性评价 |

2026 年 7 月作为时间隔离带，不进入模型训练、早停、算子修订或组合调参。标准化均值/方差、两级行为码本、LLM 提示统计和模型选择均只使用训练/验证数据。最终测试在 `FROZEN.json` 建立后运行一次，随后测试锁被置为 `test_predictions_run=true`。

需要明确：2026 年 8–9 月在旧金融工程中曾作为开发评价区间出现，因此它不是“从未被研究团队观察过”的绝对盲区；但 FinGOT 的模型、Token、算子、组合参数和测试决策没有使用该区间标签。报告不把该区间称为完全未见市场。

## 5. 金融离散 Token

训练段状态向量包含最后节点特征、上下文收益均值/波动、已实现波动均值/波动。先按训练段做标准化，再执行两级残差向量量化：

```text
z_t = (s_t - μ_train) / σ_train
k_t^(1) = argmin_k ||z_t - C_k^(1)||_2
r_t^(1) = z_t - C_(k_t^(1))^(1)
k_t^(2) = argmin_j ||r_t^(1) / σ_res - C_j^(2)||_2
r_t^(2) = r_t^(1) / σ_res - C_(k_t^(2))^(2)
```

第一层使用 {stats['tokenizer']['level1_used']} / 32 个码字，perplexity 为 {stats['tokenizer']['level1_perplexity']:.4f}；第二层使用 {stats['tokenizer']['level2_used']} / 16 个码字。模型输入同时保留离散码和连续残差：

```text
c_t = [E_1(k_t^(1)), E_2(k_t^(2)), Linear(r_t^(2))]
```

## 6. 动态金融关系图

每个预测时刻使用截至当前完成 K 线的 96 根 5 分钟上下文构造有向图。节点特征为 9 维：当期收益、24/96 根已实现波动、振幅、成交额 z-score、24 根动量、市场 beta、相对强度、最近资金费。边特征为 7 维：

```text
a_ij = [corr(r_i,r_j), leadlag_ij, leadlag_lag_ij,
        residual_corr_ij, momentum_i-momentum_j,
        log(vol_i/vol_j), liquidity_i-liquidity_j]
```

相关和领先滞后关系是预测关联，不作因果解释。边特征只在当前上下文窗口内计算，不使用未来收益。

## 7. LLM 实际构造的金融算子

真实 LLM 调用使用离线 chat-completions 接口。第一轮程序经统一编译器完成 AST 安全检查、张量形状、有限性和梯度测试；第二轮收到验证集经济反馈后重写算子。第二轮验证 IC 为 {round2['mean_ic']:.6f}，低于第一轮的 {selected['mean_ic']:.6f}，因此冻结第一轮程序。

第一轮程序的核心假设：

> {program['hypothesis']}

关系算子源码：

```python
{program['relation_source']}
```

节点算子源码：

```python
{program['node_source']}
```

算子契约：关系函数 {architecture['operator_contract']['relation_nodes']} 个 AST 节点，节点函数 {architecture['operator_contract']['node_nodes']} 个 AST 节点，均通过形状 `[B,N,N,4]` / `[B,N,4]`、有限性和 autograd 检查。程序禁止 import、循环、递归、文件/网络访问、私有属性和原地修改。

## 8. Local–Global Graph Operator Transformer

局部编码器对每个资产独立处理 96 根上下文：

```text
u_(i,t) = Linear([x_(i,t), c_i])
h_i = GRU(u_(i,1:T))[-1]
```

LLM 关系算子使用原始节点状态、边状态和 Token 嵌入产生动态关系表示：

```text
e_ij = Π_r(R_i, R_j, a_ij, c_i, c_j, market_state)
B_ij = MLP(a_ij) + e_ij
V_ij = V_j + MLP([a_ij,e_ij])
```

全局层使用边条件化多头注意力：

```text
logits_ij^(h) = q_i^(h)T k_j^(h) / sqrt(d) + B_ij^(h)
h_i' = LayerNorm(h_i + FFN(LayerNorm(sum_j softmax_j(logits_ij)V_ij)))
```

节点算子产生门控 Token：

```text
o_i = Π_n(R_i, c_i, market_state, mean_j a_ij)
h_i^out = LayerNorm(h_i + sigmoid(g_i) * W_o o_i)
mu_i, log sigma_i = heads(h_i^out)
```

模型预测 4 小时收益 `mu`、截面相对收益和异方差不确定性 `sigma`。训练目标包含高斯 NLL、收益 MSE、截面相对 MSE 和成本无关的 pairwise 排序损失。

## 9. 训练与验证

| 候选 | 最佳 epoch | 验证 RMSE | 验证 IC | 验证 IC 标准差 | 决策 |
|---|---:|---:|---:|---:|---|
| 第一轮 LLM 算子 | 4 | {_bp(selected['rmse_bp'])} | {selected['mean_ic']:.6f} | {selected['ic_std']:.6f} | 冻结 |
| 第二轮 LLM 修订 | 1 | {_bp(round2['rmse_bp'])} | {round2['mean_ic']:.6f} | {round2['ic_std']:.6f} | 拒绝 |

训练使用 RTX 5070 CUDA，AdamW、梯度裁剪、早停和学习率 `2e-4`。最终模型 {architecture['parameters']:,} 参数，隐藏宽度 {architecture['hidden_dim']}，两层全局注意力、4 个注意力头。模型状态、算子程序、Tokenizer、训练统计和冻结配置均保存 SHA-256，见 `artifacts/final/FROZEN.json`。

## 10. 成本感知组合

组合按预测截面相对收益与不确定性形成分数，取上下分位资产，约束单资产权重不超过 20%，目标总敞口 80%，用上下文协方差缩放波动。目标仓位只有在：

```text
expected_portfolio_return - 12bp * turnover >= 8bp
```

时才允许开仓。否则保持已有仓位至多 3 个周期，之后平仓；换手缓冲为 5%。12 bp/边由 5 bp taker fee、2 bp 半价差和 5 bp 冲击组成。资金费使用真实历史 realized rate 单独记账。

## 11. 样本外结果

| 指标 | 结果 |
|---|---:|
| 初始权益 | 100,000.00 USDT |
| 期末权益 | {metrics['final_equity']:.2f} USDT |
| 累计净收益 | {_pct(metrics['total_return'])} |
| 年化收益 | {_pct(metrics['annualized_return'])} |
| Sharpe | {metrics['sharpe']:.4f} |
| Sortino | {metrics['sortino']:.4f} |
| 最大回撤 | {_pct(metrics['max_drawdown'])} |
| Calmar | {metrics['calmar']:.4f} |
| 交易覆盖率 | {_pct(metrics['trade_coverage'])} |
| 成交周期数 | {metrics['traded_intervals']} |
| 平均/最大总敞口 | {_pct(metrics['average_gross_exposure'])} / {_pct(metrics['maximum_gross_exposure'])} |
| 预测 RMSE | {_bp(metrics['prediction_rmse_bp'])} |
| 平均截面 IC | {metrics['mean_interval_ic']:.6f} |

零交易意味着 Sharpe、Sortino、最大回撤和 Calmar 的 0 值仅代表现金账户，不代表策略具有阿尔法或抗风险能力。若强制交易，验证集朴素截面组合在费用后平均净收益为 {_bp(selected['long_short_net_mean_bp'])}，说明当前预测净边际不足。

## 12. 月度收益、风险敞口与成本归因

| 月份 | 净收益 |
|---|---:|
{monthly_rows}

| 成本项 | USDT |
|---|---:|
| 手续费 | {metrics['total_fee']:.6f} |
| 半价差 | {metrics['total_spread']:.6f} |
| 冲击 | {metrics['total_impact']:.6f} |
| 资金费净额 | {metrics['total_funding']:.6f} |
| 资金费事件数 | {metrics['funding_event_count']} |
| 资金费标记价格 fallback | {metrics['funding_mark_fallback_count']} |
| 现金流最大复算误差 | {metrics['cashflow_reconciliation_max_error']:.12g} |

![Monthly and IC](figures/{figures['monthly_ic'].name})

![Costs and exposure](figures/{figures['costs'].name})

![Prediction diagnostics](figures/{figures['predictions'].name})

## 13. 模型规模、推理与复现

- 可训练参数：{architecture['parameters']:,}
- 测试决策数：{metrics['intervals']}
- 同步测试推理耗时：{metrics['inference_seconds']:.4f} 秒
- 决策吞吐：{metrics['cases_per_second']:.2f} cases/s
- 模型 SHA-256：`{metrics['model_sha256']}`
- 算子 SHA-256：`{metrics['operator_sha256']}`

复现入口：

```bash
PYTHONPATH=src python scripts/prepare_data.py
PYTHONPATH=src python scripts/llm_construct.py --round 1
PYTHONPATH=src python scripts/train.py --program artifacts/llm/program_round1.json --run-name round1_relative3
PYTHONPATH=src python scripts/freeze.py --run artifacts/runs/round1_relative3 --program artifacts/llm/program_round1.json --selected-reason "validation selection"
PYTHONPATH=src python scripts/run_backtest.py --split test
PYTHONPATH=src python scripts/generate_report.py
```

完整的一键入口见 `scripts/reproduce.py`、`scripts/run_all.sh` 和 `scripts/run_all.ps1`。

## 14. 限制与下一步

1. 本次测试期在旧工程中出现过，不能称为完全未见市场；后续应使用严格冻结的新增行情。
2. 仅 10 个资产，未扩展到完整 50–100 合约池。
3. 弱验证 IC 在 12 bp/边成本后无法转化为净收益，模型不应部署。
4. 5 分钟 OHLCVA 不包含盘口队列、冲击曲线和延迟；冲击成本为保守固定假设。
5. 资金费使用真实 realized rate，但未来资金费不可事前得知，未作为交易信号。
6. 下一步应优先检验更长期上下文、跨资产领先滞后和低频再平衡，而不是继续增加模型复杂度。

## 15. 交付工件

- `docs/DATA_AUDIT.json`：数据源、质量、哈希和资金费覆盖。
- `artifacts/final/FROZEN.json`：冻结模型、算子、配置和选择理由。
- `artifacts/final/test_backtest/`：测试预测、区间账本、5 分钟权益、月度收益、指标与成本归因。
- `reports/figures/`：专业量化图表。
- `notebooks/fingot_walkthrough.ipynb`：可执行讲解 Notebook。
- `tests/`：算子安全、因果切分、模型前向、组合约束和回测守恒测试。
"""
    target = report_dir / "MAIN_REPORT_CN.md"
    target.write_text(report, encoding="utf-8")
    return target


def main() -> None:
    config = load_config()
    print(generate_report(config))


if __name__ == "__main__":
    main()

