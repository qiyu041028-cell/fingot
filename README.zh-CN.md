# FinGOT 中文说明

**FinGOT：面向量化金融的 LLM-guided Operator Tokenization 与 Decision-Focused Learning**

FinGOT 把 OKX 永续合约的因果市场状态转换为两级 RVQ 离散行为 Token 加连续残差，执行 LLM 构造的离散—连续联合数学算子，并在 Operator Transformer 内部动态迭代。训练阶段使用 SPO+，让预测网络直接面对成本感知 LP 组合优化问题。

修正后发布版本是 **Round10 Weekly Rolling v10**。这是基于历史数据的回顾性 walk-forward research backtest，不是独立盲测、实盘结果或投资建议。

![FinGOT 架构](results/figures/architecture.svg)

## 主要 rolling 结果

回测使用 2026-07-01 至 2026-12-06 的成熟 24 小时标签；12 月 7-8 日因退出时间尚未成熟而排除。每个周五更新模型，最长 72 小时标签完全成熟后才进入训练；每日决策使用与 SPO+ 训练一致的成本感知 LP。

| 指标 | 数值 |
|---|---:|
| 连续累计净收益 | **-17.6078%** |
| 最终权益 | **82,392.19 USDT** |
| Sharpe Ratio | **-1.5366** |
| 最大回撤 | **-20.4399%** |
| 决策账本行数 | 159 |
| 平均换手 | 45.99% |
| 交易覆盖率 | 100% |
| weekly 更新成功 | 23 / 23 |
| LP 求解成功率 | 100% |
| GPU 初始训练与滚动更新总耗时 | 853.0 秒 |

月度净收益：7 月 -5.0519%，8 月 2.9672%，9 月 -7.9579%，10 月 -5.1982%，11 月 -0.0157%，12 月至 12 月 6 日 -3.4025%。资金费合计 -1,345.96 USDT；手续费、spread、impact 分别为 3,327.42、1,330.97、3,327.42 USDT。

![Rolling 结果](results/figures/rolling_dashboard.png)

所有数值来自真实的
[rolling_summary.json](artifacts/r2/rolling/round10_weekly_causal_walk_v10/rolling_summary.json)
和
[continuous_ledger.parquet](artifacts/r2/rolling/round10_weekly_causal_walk_v10/continuous_ledger.parquet)。
完整技术报告见 [MAIN_REPORT_CN.md](reports/MAIN_REPORT_CN.md)。

## 核心能力

- OKX 5 分钟 OHLCVA、资金费、mark price、流动性和风险的因果对齐。
- 两级 RVQ 离散行为 Token，同时保留连续残差，不做单标量压缩。
- Codex in-session LLM 构造的 16 维、4,756 参数联合算子；程序经过安全 AST 编译、有限输出、shape 和 autograd 检查。
- Code-conditioned state matrix 与跨资产 bilinear contraction。
- 两轮内部动态迭代：状态更新后重新计算算子和 Operator Token。
- 多期限 4/12/24/72 小时收益、未来资金费与不确定性预测。
- SPO+ 使用真实组合优化 oracle，决策次梯度可传播到 Transformer、tokenizer、算子和状态更新。
- LP 满足净敞口、总敞口、单资产仓位和强制平仓约束；非强制换手受约束，移出资产必须强制平仓。
- 连续账户保留权益、持仓、漂移仓位、资金费、手续费、spread 和 impact。

## 安装与检查

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[gpu,data,dev]"
export PYTHONPATH=src
python -m pytest -q
python scripts/make_release_assets.py --verify-only
```

最终讲解 Notebook 是
[fingot_walkthrough.ipynb](notebooks/fingot_walkthrough.ipynb)。它读取冻结工件、复算 rolling 指标和账本、检查算子源码，并用确定性示例做模型前向和 LP 决策；不重新训练，也不调用 LLM API。

## 完整数据复现

本仓库不重新分发 OKX 原始行情。公开数据下载入口：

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

1 分钟 mark 数据量较大；`--mark-bar 5m` 是轻量工程检查，不保证逐项复现研究口径。

## 边界

- 这是回顾性研发评价，不称为完全独立盲测。
- 历史数据可能存在上市期效应和资产选择偏差。
- 不宣称实盘盈利、长期稳定盈利或可部署交易策略。
- 实盘执行会遇到延迟、深度、失败成交、做空机制和交易规则差异。

代码使用 [MIT License](LICENSE)。OKX 行情、第三方数据集和权重不在本仓库再分发。
