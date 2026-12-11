from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def pct(value: float) -> str:
    return f"{100 * float(value):.4f}%"


def main() -> None:
    result_dir = ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v10"
    initial_dir = ROOT / "artifacts/r2/rolling/round10_weekly_causal_v17/initial_model"
    summary = json.loads((result_dir / "rolling_summary.json").read_text())
    ledger = pd.read_parquet(result_dir / "continuous_ledger.parquet")
    updates = pd.DataFrame(summary["updates"])
    monthly = summary["monthly"]
    total_cost = summary["total_fee"] + summary["total_spread"] + summary["total_impact"]
    update_seconds = updates["training_wall_seconds"].sum()
    initial_metadata = json.loads((initial_dir / "rolling_metadata.json").read_text())

    monthly_rows = "\n".join(
        f"| {month} | {pct(values['net'])} | {pct(values['price'])} | "
        f"{pct(values['funding'])} | {values['cost']:,.2f} | {values['turnover']:.4f} |"
        for month, values in monthly.items()
    )
    report = f"""# FinGOT v1.0.1 正式发布报告

## 修正结论

发布主体是 **Round10 Weekly Rolling v10 corrected**。本轮修复旧 v9 结果中的因果漂移、未来标签 mask 泄漏、强制平仓语义、SPO+ 符号与持仓传递问题后，使用同一 Round8/Round9/Round10 架构重新训练初始模型并完整重跑 23 次周更新。

主要结果：2026-07-01 至 2026-12-06 的成熟标签回测净收益 **{pct(summary['total_return'])}**，Sharpe **{summary['sharpe']:.4f}**，最大回撤 **{pct(summary['max_drawdown'])}**，最终权益 **{summary['final_equity']:,.2f} USDT**。旧 v9 的 12.4273% 正收益已废弃，不再作为发布结果。

![架构](../results/figures/architecture.svg)

## 真实连续账户结果

| 指标 | 数值 |
|---|---:|
| 成熟决策账本行数 | {summary['ledger_rows']} |
| 初始权益 | {summary['initial_equity']:,.2f} USDT |
| 最终权益 | {summary['final_equity']:,.2f} USDT |
| 连续累计净收益 | {pct(summary['total_return'])} |
| Sharpe Ratio | {summary['sharpe']:.4f} |
| 最大回撤 | {pct(summary['max_drawdown'])} |
| 平均换手 | {summary['average_turnover']:.4f} |
| 交易覆盖率 | {pct(summary['trade_coverage'])} |
| LP solved | {pct(summary['lp_solved_fraction'])} |
| Weekly updates | {int(updates['success'].sum())} / {len(updates)} |

30 日滚动 Sharpe 均值/最小/最大：{summary['rolling_30d_sharpe_mean']:.4f} / {summary['rolling_30d_sharpe_min']:.4f} / {summary['rolling_30d_sharpe_max']:.4f}。

![Rolling dashboard](../results/figures/rolling_dashboard.png)

## 月度归因

| 月份 | 净收益 | 价格收益简单和 | 资金费收益简单和 | 成本合计 USDT | 平均换手 |
|---|---:|---:|---:|---:|---:|
{monthly_rows}

资金费合计 {summary['total_funding']:,.2f} USDT；fee、spread、impact 分别为 {summary['total_fee']:,.2f}、{summary['total_spread']:,.2f}、{summary['total_impact']:,.2f} USDT，交易成本合计 {total_cost:,.2f} USDT。

## 正确性修复

1. `lp_decide` 只用上一期已成交权重和上一期已兑现收益漂移；不再用当前未来 `target` 漂移。
2. LP 可交易宇宙只使用决策时流动性和预测值；`target_mask` 不再影响资产筛选。
3. 移出 top-30 的旧持仓强制平仓，不因加入 `tradable` 而变成可继续持有。强制平仓的必要换手不计入 discretionary turnover cap。
4. SPO+ 的 true/shifted oracle 都包含已知换手成本；完整 loss 的 subgradient 为 `2(z_shift-z_true)`，有限差分测试已验证。
5. 训练 economic 流跨 batch 传递真实 LP post-trade weights，economic soft portfolio 与 SPO oracle 使用同一 entering state。
6. 初始模型训练区间与验证区间无时间重叠；验证诊断宇宙也不再使用未来标签 mask。
7. `entry_timestamp` 使用 `timestamps.npy` 中真实下一根 bar 的 Unix 毫秒时间戳；最后两个未成熟 24h anchor 不进入回测。

## 训练与工件对应

修正初始 cutoff 为 2026-06-30，训练 {initial_metadata['train_rows']:,} 个高密度样本、{initial_metadata['validation_rows']} 个验证样本，GPU 耗时 {initial_metadata['training_wall_seconds']:.1f} 秒。此后 23 次 weekly warm-start 更新 GPU 耗时 {update_seconds:.1f} 秒，全部成功。

- 冻结配置：[configs/r2_round10_spo.yaml](../configs/r2_round10_spo.yaml)
- LLM operator：[program_round8_insession.json](../artifacts/r2/llm/program_round8_insession.json)
- 初始模型：[{initial_dir.name}]({initial_dir.relative_to(ROOT)}/model.pt)
- Rolling summary：[{result_dir.name}/rolling_summary.json]({result_dir.relative_to(ROOT)}/rolling_summary.json)
- Continuous ledger：[{result_dir.name}/continuous_ledger.parquet]({result_dir.relative_to(ROOT)}/continuous_ledger.parquet)
- Checksums：[results/MANIFEST.json](../results/MANIFEST.json)
- Walkthrough：[notebooks/fingot_walkthrough.ipynb](../notebooks/fingot_walkthrough.ipynb)

## 快速检查

```bash
export PYTHONPATH=src
python3 -m pytest -q
python3 scripts/make_release_assets.py --verify-only
```

## 边界

这是历史 OKX 数据上的回顾性 walk-forward research backtest，不是独立盲测、实盘结果或投资建议。亏损结果如实发布，不使用降费、零交易或历史筛选来制造正收益。2026-12-07 与 12-08 的 24h 标签尚未成熟，因此不在连续账本中。
"""
    (ROOT / "reports/MAIN_REPORT_CN.md").write_text(report, encoding="utf-8")
    print(ROOT / "reports/MAIN_REPORT_CN.md")


if __name__ == "__main__":
    main()
