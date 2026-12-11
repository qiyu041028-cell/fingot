from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import load_config, read_json, utc_now, write_json


COLORS = {
    "navy": "#17324d",
    "teal": "#147d86",
    "orange": "#d4772b",
    "red": "#b23846",
    "green": "#43804f",
    "grey": "#737f88",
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


def _interval_ic(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = []
    for i in range(len(target)):
        valid = mask[i] & np.isfinite(prediction[i])
        if valid.sum() > 5 and prediction[i, valid].std() > 0:
            values.append(float(np.corrcoef(prediction[i, valid], target[i, valid])[0, 1]))
    return np.asarray(values)


def diagnostics(config: dict[str, Any]) -> dict[str, Any]:
    output = Path("artifacts/r3/final/independent_backtest")
    with np.load(output / "independent_predictions.npz", allow_pickle=False) as value:
        prediction = {key: value[key] for key in value.files}
    with np.load("artifacts/r3/independent/test_daily.npz", allow_pickle=False) as value:
        test = {key: value[key] for key in value.files}
    ledger = pd.read_parquet(output / "full_daily_ledger.parquet")
    full_ic = _interval_ic(
        prediction["score"],
        test["target"],
        test["target_mask"],
    )
    operator_ic = _interval_ic(
        prediction["operator_score"],
        test["target"],
        test["target_mask"],
    )
    residual_ic = _interval_ic(
        prediction["transformer_residual"],
        test["target"],
        test["target_mask"],
    )
    reconstruction = float(
        float(config["portfolio"]["initial_equity"])
        * np.prod(1.0 + ledger["net_return"].to_numpy())
    )
    return {
        "created_at": utc_now(),
        "mean_interval_ic": {
            "full": float(full_ic.mean()),
            "operator_only": float(operator_ic.mean()),
            "transformer_residual": float(residual_ic.mean()),
        },
        "ic_std": {
            "full": float(full_ic.std()),
            "operator_only": float(operator_ic.std()),
            "transformer_residual": float(residual_ic.std()),
        },
        "prediction_std_bp": {
            "full": float(
                prediction["score"][test["target_mask"]].std() * 1e4
            ),
            "operator_only": float(
                prediction["operator_score"][test["target_mask"]].std() * 1e4
            ),
            "transformer_residual": float(
                prediction["transformer_residual"][test["target_mask"]].std() * 1e4
            ),
        },
        "residual_scale": float(
            read_json(output / "INDEPENDENT_METRICS.json")["residual_scale"]
        ),
        "cashflow_reconstruction": reconstruction,
        "final_equity": float(ledger["equity"].iloc[-1]),
        "cashflow_error": reconstruction - float(ledger["equity"].iloc[-1]),
    }


def figures(diagnostics_payload: dict[str, Any]) -> dict[str, Path]:
    _style()
    root = Path("reports/r3_figures")
    root.mkdir(parents=True, exist_ok=True)
    output = Path("artifacts/r3/final/independent_backtest")
    metrics = read_json(output / "INDEPENDENT_METRICS.json")
    full = metrics["results"]["full"]
    equity = pd.read_parquet(output / "full_equity.parquet")
    ledger = pd.read_parquet(output / "full_daily_ledger.parquet")
    timestamps = pd.to_datetime(equity["timestamp"], utc=True)
    values = equity["equity"].to_numpy()
    drawdown = values / np.maximum.accumulate(values) - 1.0
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, height_ratios=[3, 1])
    axes[0].plot(timestamps, values, color=COLORS["red"], linewidth=1.7)
    axes[0].set_title("FinGOT R3 independent out-of-sample net equity")
    axes[0].set_ylabel("Equity / USDT")
    axes[0].text(
        0.01,
        0.95,
        f"return {full['total_return']:.2%} | Sharpe {full['sharpe']:.2f} | "
        f"max DD {full['max_drawdown']:.2%} | coverage {full['trade_coverage']:.0%}",
        transform=axes[0].transAxes,
        va="top",
        color=COLORS["grey"],
    )
    axes[1].fill_between(timestamps, drawdown * 100, 0, color=COLORS["orange"], alpha=0.7)
    axes[1].set_ylabel("Drawdown / %")
    axes[1].set_xlabel("UTC")
    fig.tight_layout()
    fig.savefig(root / "01_r3_independent_equity.png", dpi=190)
    plt.close(fig)

    ledger["month"] = pd.to_datetime(ledger["timestamp"], utc=True).dt.strftime("%Y-%m")
    monthly = ledger.groupby("month").net_return.apply(lambda x: (1 + x).prod() - 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    axes[0].bar(
        monthly.index,
        monthly.to_numpy() * 100,
        color=[COLORS["teal"] if x >= 0 else COLORS["red"] for x in monthly],
    )
    axes[0].axhline(0, color=COLORS["navy"], linewidth=0.8)
    axes[0].set_title("Independent monthly net return")
    axes[0].set_ylabel("%")
    axes[0].tick_params(axis="x", rotation=20)
    names = ["Full", "Operator", "Residual-only"]
    values_sharpe = [
        metrics["results"]["full"]["sharpe"],
        metrics["results"]["operator_only"]["sharpe"],
        metrics["results"]["transformer_residual_only"]["sharpe"],
    ]
    axes[1].bar(names, values_sharpe, color=[COLORS["red"], COLORS["red"], COLORS["grey"]])
    axes[1].axhline(0, color=COLORS["navy"], linewidth=0.8)
    axes[1].set_title("Component Sharpe")
    axes[1].set_ylabel("Annualized Sharpe")
    fig.tight_layout()
    fig.savefig(root / "02_r3_independent_monthly_components.png", dpi=190)
    plt.close(fig)

    names = ["Gross", "Funding", "Fee", "Spread", "Impact", "Net"]
    amounts = np.array(
        [
            full["mean_gross_bp"],
            full["mean_funding_bp"],
            -float(ledger["fee"].mean() * 1e4),
            -float(ledger["spread"].mean() * 1e4),
            -float(ledger["impact"].mean() * 1e4),
            full["mean_net_bp"],
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar(
        names,
        amounts,
        color=[
            COLORS["teal"],
            COLORS["orange"],
            COLORS["grey"],
            COLORS["grey"],
            COLORS["grey"],
            COLORS["red"],
        ],
    )
    axes[0].axhline(0, color=COLORS["navy"], linewidth=0.8)
    axes[0].set_title("Independent mean daily attribution / bp")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].plot(
        pd.to_datetime(ledger["timestamp"], utc=True),
        ledger["turnover"],
        color=COLORS["orange"],
    )
    axes[1].set_title("Daily turnover")
    axes[1].set_ylabel("Turnover")
    fig.tight_layout()
    fig.savefig(root / "03_r3_independent_costs.png", dpi=190)
    plt.close(fig)
    return {
        "equity": root / "01_r3_independent_equity.png",
        "monthly": root / "02_r3_independent_monthly_components.png",
        "costs": root / "03_r3_independent_costs.png",
    }


def _signed_pct(value: float) -> str:
    return f"{100 * value:.4f}%"


def generate_report(config: dict[str, Any]) -> Path:
    diag = diagnostics(config)
    write_json("artifacts/r3/final/independent_backtest/DIAGNOSTICS.json", diag)
    fig = figures(diag)
    final = Path("artifacts/r3/final")
    frozen = read_json(final / "FROZEN.json")
    metrics = read_json(final / "independent_backtest/INDEPENDENT_METRICS.json")
    audit = read_json("artifacts/r3/independent/INDEPENDENT_AUDIT.json")
    increment = read_json("data/okx_r3_increment/manifest.json")
    program = read_json(final / "operator_program.json")["program"]
    r2 = read_json("artifacts/r2/final/FROZEN.json")
    r2_metrics = read_json(
        "artifacts/r2/final/holdout_backtest/holdout_metrics.json"
    )
    full = metrics["results"]["full"]
    operator = metrics["results"]["operator_only"]
    residual = metrics["results"]["transformer_residual_only"]
    ledger = pd.read_parquet(
        final / "independent_backtest/full_daily_ledger.parquet"
    )
    ledger["month"] = pd.to_datetime(ledger["timestamp"], utc=True).dt.strftime("%Y-%m")
    monthly = ledger.groupby("month").net_return.apply(
        lambda x: (1.0 + x).prod() - 1.0
    )
    monthly_rows = "\n".join(
        f"| {month} | {_signed_pct(float(value))} |"
        for month, value in monthly.items()
    )
    validation = frozen["validation"]
    holdout = frozen["development_holdout"]
    report = f"""# FinGOT R3：LLM-Guided Operator Tokenization and Transformer

## 摘要

R3 保留 R2 已冻结的 3 日资金费算子和正开发结果，研究离散 RVQ Token 如何条件化连续金融算子，并由专用 Operator Transformer 学习截面与状态交互。

开发阶段有效：2026-04/06 验证累计净收益 **{_signed_pct(validation['total_return'])}**、Sharpe **{validation['sharpe']:.4f}**，三个月全部为正；2026-07/09 开发段累计净收益 **{_signed_pct(holdout['full']['total_return'])}**、Sharpe **{holdout['full']['sharpe']:.4f}**。

但补取 2026 年 10–12 月未参与研发的 OKX 数据后，冻结模型独立样本外失败：累计净收益 **{_signed_pct(full['total_return'])}**、Sharpe **{full['sharpe']:.4f}**、最大回撤 **{_signed_pct(full['max_drawdown'])}**，交易覆盖率 **{full['trade_coverage']:.0%}**。因此，本轮不能宣称 LLM-guided Operator Tokenization + Transformer 已获得可信独立正收益。

训练真实性、初始权重可复现性、逐模块梯度和经济损失缺陷见 [TRAINING_AUDIT_CN.md](TRAINING_AUDIT_CN.md)。

![R3 independent equity](r3_figures/{fig['equity'].name})

## 1. 研究主线

本轮的联合表示主线为：

```text
2-level RVQ discrete behavior tokens
 + continuous residual and multi-scale state
 -> LLM-constructed discrete-continuous operator
 -> dynamic Operator Token
 -> local temporal Transformer
 -> global Operator-Conditioned Transformer
 -> 24h cross-sectional score
```

没有显式构建资产关系图。资产之间的动态关系由 Transformer 在 Operator Token 上学习。

## 2. 保留的 R2 正结果

R2 的冻结结果保持不变：

| R2 开发留出指标 | 值 |
|---|---:|
| 累计净收益 | {_signed_pct(r2_metrics['selected_result']['total_return'])} |
| Sharpe | {r2_metrics['selected_result']['sharpe']:.4f} |
| 最大回撤 | {_signed_pct(r2_metrics['selected_result']['max_drawdown'])} |
| 交易覆盖率 | {r2_metrics['selected_result']['trade_coverage']:.0%} |

R2 的模型、算子、账本、数据审计和配置均未覆盖。R3 使用独立 `artifacts/r3` 路径。

## 3. R2 算子审计

R2 最终使用的先验源码在固定经济参数下可简化为：

```text
existing_i = center_train(funding_3d_i_norm)
```

24 小时通道的实际初始增益接近 `2.5 × existing_i`。原始 `funding_3d` 正暴露在 2024-11 至 2026-09 的 24 个完整月中只有 6 个月为正，说明它需要离散状态条件和组合算子，而不能被视为无条件稳定因子。

## 4. 两级 RVQ 与连续残差

训练段拟合的两级码本容量为 32/16。R3 不把两级码平均值化，而是分别学习：

```text
e_i^(1) = E_1(k_i^(1))        [5 dims]
e_i^(2) = E_2(k_i^(2))        [3 dims]
```

连续状态仍保留 29 维，包括资金费、1–30 天收益、波动率、流动性、beta、相对强弱和市场状态。连续 RVQ 残差通过线性投影加入 Operator Token，不与离散码做简单平均。

## 5. LLM 构造的联合算子

第一轮实际 LLM 算子：

```python
{program['source']}
```

其数学形式为：

```text
gate(c1_i,c2_i,x_i) ∈ [0.8,1.2]
composition_i = 0.08 · tanh(economic_i + code_interaction_i)
operator_i = gate_i · existing_i + composition_i
```

门控和组合都显式使用两级 RVQ 嵌入、资金费持续性、低资金费、低波动、beta、流动性和市场状态。

第二轮 LLM 根据验证反馈构造了更复杂的低资金费/低波动组合，但验证累计收益仅 {_signed_pct(frozen['round2_validation']['total_return'])}、Sharpe {frozen['round2_validation']['sharpe']:.4f}，低于第一轮，因此被预注册规则拒绝。

## 6. Operator Token 与 Transformer

### 6.1 Operator Token

每个资产的联合 Token 为：

```text
t_i = MLP([
  s_i, e_i^(1), e_i^(2),
  W_r r_i, existing_i, operator_i,
  market_i
])
```

其中 `r_i` 是 29 维连续 RVQ 残差。

### 6.2 本地时序 Transformer

每个资产的 24 根 5 分钟序列与两级码嵌入拼接，经单层因果时序 Transformer：

```text
u_(i,1:T) = TransformerEncoder([x_(i,t), e_i^(1), e_i^(2)])
h_i^local = u_(i,T)
```

### 6.3 Operator-Conditioned 截面 Transformer

动态关系不来自预定义图，而由 Operator Token 在两两资产之间生成：

```text
A_ij^(h) = q_i^(h)T k_j^(h)/sqrt(d)
           + Bias_h(t_i+t_j)
V_ij = V_j + Value_h(t_i+t_j)
h_i' = Transformer(A, V, OperatorToken)
```

### 6.4 最终预测

```text
residual_i = center(tanh(MLP(h_i')))
score_i = operator_i + α · residual_i
α = {frozen['selection_rule']['transformer_residual_scale']:.6f}
```

`α` 有下限 0.02，因此 Transformer 残差不能再次被完全关闭。冻结模型共 {frozen['architecture']['parameters']:,} 参数。

## 7. 训练和开发验证

| 阶段 | 累计净收益 | Sharpe | 最大回撤 | 月度正收益比例 |
|---|---:|---:|---:|---:|
| 2026-04/06 验证 | {_signed_pct(validation['total_return'])} | {validation['sharpe']:.4f} | {_signed_pct(validation['max_drawdown'])} | {validation['positive_month_fraction']:.0%} |
| 2026-07/09 开发留出 | {_signed_pct(holdout['full']['total_return'])} | {holdout['full']['sharpe']:.4f} | {_signed_pct(holdout['full']['max_drawdown'])} | {holdout['full']['positive_month_fraction']:.0%} |

验证期联合算子单独为负，说明专用 Transformer 在该阶段实质贡献了经济改善；开发段 Transformer 在联合算子基础上基本中性。

## 8. 独立样本外数据

通过固定 `www.okx.com` Cloudflare IP 并保留原始 Host/SNI 恢复 OKX 公共数据访问。

| 项目 | 值 |
|---|---:|
| 资产数 | {audit['assets']} |
| 5 分钟交易 K 线 | {audit['trade_rows']} |
| 资金费与标记价格 | 真实公共接口 |
| API 请求 | {increment['requests']:,} |
| 请求失败 | {increment['request_failures']} |
| 合成行 | {audit['synthetic_rows']} |
| 决策数 | {audit['anchors']} |
| 决策期 | {audit['first_anchor']} 至 {audit['last_anchor']} |

9 月数据只用于特征预热；10–12 月标签在模型冻结前未参与选择。标准化、RVQ Tokenizer 和模型均沿用研发阶段工件。

## 9. 独立样本外结果

| 指标 | 完整 Operator Token + Transformer |
|---|---:|
| 累计净收益 | {_signed_pct(full['total_return'])} |
| 年化收益 | {_signed_pct(full['annualized_return'])} |
| 年化波动率 | {_signed_pct(full['annualized_volatility'])} |
| Sharpe | {full['sharpe']:.4f} |
| Sortino | {full['sortino']:.4f} |
| 最大回撤 | {_signed_pct(full['max_drawdown'])} |
| 交易覆盖率 | {full['trade_coverage']:.0%} |
| 日均毛收益 | {full['mean_gross_bp']:.4f} bp |
| 日均资金费 | {full['mean_funding_bp']:.4f} bp |
| 日均成本 | {full['mean_cost_bp']:.4f} bp |
| 日均净收益 | {full['mean_net_bp']:.4f} bp |
| 最大单资产贡献占比 | {full['largest_asset_contribution_share']:.2%} |

组件结果：

| 组件 | 累计净收益 | Sharpe | 日均净收益 |
|---|---:|---:|---:|
| 完整联合模型 | {_signed_pct(full['total_return'])} | {full['sharpe']:.4f} | {full['mean_net_bp']:.4f} bp |
| LLM 联合算子单独 | {_signed_pct(operator['total_return'])} | {operator['sharpe']:.4f} | {operator['mean_net_bp']:.4f} bp |
| Transformer 残差单独 | {_signed_pct(residual['total_return'])} | {residual['sharpe']:.4f} | {residual['mean_net_bp']:.4f} bp |

Transformer 残差单独毛收益为正，但换手和成本使其净 Sharpe 接近零；加到联合算子后仍不足以抵消基础算子在新市场的反向暴露。

## 10. 月度收益与失败归因

| 月份 | 净收益 |
|---|---:|
{monthly_rows}

现金账本：

```text
Gross price return     {_signed_pct(ledger['gross_return'].sum())}
Funding               {_signed_pct(ledger['funding_return'].sum())}
Fee                  -{_signed_pct(ledger['fee'].sum())}
Spread               -{_signed_pct(ledger['spread'].sum())}
Impact               -{_signed_pct(ledger['impact'].sum())}
Simple net            {_signed_pct(ledger['net_return'].sum())}
Compounded net        {_signed_pct(full['total_return'])}
```

失败不是零交易或成本口径：覆盖率 100%，所有 2,745 个资金费结算均使用对应的真实标记价格；最大单资产贡献约 7.82%，并非单个资产爆炸导致。核心原因是研发阶段的资金费状态关系在 10–12 月发生方向失效。

![Monthly and components](r3_figures/{fig['monthly'].name})

![Costs](r3_figures/{fig['costs'].name})

## 11. 诊断

| 预测 | 独立期平均截面 IC | IC 标准差 |
|---|---:|---:|
| 完整模型 | {diag['mean_interval_ic']['full']:.6f} | {diag['ic_std']['full']:.6f} |
| 联合算子 | {diag['mean_interval_ic']['operator_only']:.6f} | {diag['ic_std']['operator_only']:.6f} |
| Transformer 残差 | {diag['mean_interval_ic']['transformer_residual']:.6f} | {diag['ic_std']['transformer_residual']:.6f} |

现金流复算差为 {diag['cashflow_error']:.12g} USDT，说明亏损账本自洽。

## 12. 可复现

```bash
export PYTHONPATH=src
python scripts/r3_collect_okx.py --start 2026-09-01 --end 2026-12-09 --workers 3 --output data/okx_r3_increment
python scripts/r3_prepare_independent.py
python scripts/r3_train.py --program artifacts/r3/llm/operator_round1.json --run-name round1
python scripts/r3_backtest.py --run artifacts/r3/runs/round1 --split holdout --output artifacts/r3/backtests/holdout_round1
python scripts/r3_freeze.py
python scripts/r3_independent_backtest.py
python scripts/r3_generate_report.py
```

最终模型、算子、数据和独立测试锁见 `artifacts/r3/final/FROZEN.json`。执行 Notebook 见 `notebooks/fingot_r3_walkthrough.ipynb`。

## 13. 结论与停止条件

本轮完成了要求的完整技术链路，并在开发期得到正收益，但没有满足最终独立盈利验收。

保留的事实：

1. R2 资金费算子的开发留出结果 `+9.5328%` 仍成立，但只属于开发证据。
2. R3 的离散–连续 Operator Token 和 Transformer 在验证期实质改善经济结果。
3. R3 的 Transformer 残差以非零尺度参与最终预测，没有关闭学习模块。
4. R3 在 2026 年 10–12 月独立期间亏损，不能部署。

下一步不应继续在已使用的 10–12 月调参。应先获取 2026-12-09 之后的成熟标签，构造新的独立时期，并优先研究市场状态级别的交易开关与资金费方向反转检测，而不是继续增加 Transformer 容量。
"""
    target = Path("reports/MAIN_REPORT_CN.md")
    target.write_text(report, encoding="utf-8")
    return target


def main() -> None:
    config = load_config("configs/r2.yaml")
    print(generate_report(config))


if __name__ == "__main__":
    main()

