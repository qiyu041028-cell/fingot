# FinGOT · Repaired R2

[English](README.md) · [复现说明](docs/REPRODUCE.md) · [交互式账本](notebooks/fingot.ipynb) · [复核记录](docs/AUDIT.md)

**v16_r2** 将 LLM 引导的算子标记化、动态 Operator Transformer 和决策导向学习用于永续合约市场中性组合。在 **159 次日频决策**中，扣除模拟交易成本后的累计净收益为 **+21.66917%**，年化 Sharpe **2.110**，最大回撤 **−8.00%**。

这是回顾性滚动开发评价。同一区间曾用于模型选型，固定的 50 个合约也可能带来选择偏差。空头贡献了毛价格损益的 **92.6%**，TIA、AVAX、INJ 三个合约合计贡献 **64.2%**。结果不能证明独立样本或实盘盈利能力。

![技术架构](results/figures/architecture.png)

## 从算子到组合

1. [冻结的 LLM 算子源码](artifacts/r2/final_repaired/operator_program.json) 将两级 RVQ 离散编码、残差和连续市场状态联合建模。码本大小为 32 和 16，节点与关系算子各输出 4 通道。复现无需调用外部 LLM。
2. 112 维 GRU 编码局部历史，每轮迭代执行两层注意力，通过 16 维反馈状态完成两轮动态迭代。模型含 **453,906** 个参数，门控先验和学习残差共同预测 4、12、24、72 小时收益。
3. 预测训练后以 SPO+ 参与经济微调。LP 输入为 24 小时价格预测减去预测资金成本。换手惩罚 60 bp，主动换手上限 30%，强制退出另计。每单位实际换手按 12 bp 计费。
4. 初始训练完成后，每周继承上一期选中权重，共更新 23 次。资金与持仓跨周连续。[配置](configs/v16_r2.yaml) · [权重、预测与逐日账本](artifacts/r2/rolling/v16_r2/)

## 连续账户

按 UTC 信号日统计，区间为 2026 年 7 月 1 日至 12 月 6 日。初始资金 100,000 USDT，期末 **121,669.17 USDT**，日均换手 26.40%。期末按市值结算，未另收强制清仓费用。

![累计净收益与回撤](results/figures/account.png)

| 损益项目 | USDT |
|---|---:|
| 多头价格损益 | +2,213.93 |
| 空头价格损益 | +27,638.69 |
| 资金费 | −2,538.73 |
| 手续费、半点差、冲击成本 | −2,351.96、−940.79、−2,351.96 |
| 净损益 | **+21,669.17** |

各项独立四舍五入。[月度明细](results/monthly.csv)按信号月归因，12 月仅 6 日。成交模拟采用 5 bp 手续费、2 bp 半点差和 5 bp 冲击，未模拟盘口队列。

![月度收益和成本归因](results/figures/attribution.png)

## 训练与验收

![初训和每周更新](results/figures/training.png)

初训两阶段的目标不同。右图是每周最后一轮记录的加权 SPO+ 损失。实际交易使用当期验证选中的检查点。

在 Python 3.10 以上环境安装适配硬件的 PyTorch，在包根目录执行以下命令。

```bash
python -m pip install -e ".[dev]"
python scripts/verify.py
python -m pytest -q
jupyter notebook notebooks/fingot.ipynb
```

离线校验包括文件哈希、权重链、交易成本和账户指标。两项测试需要本地面板。原始行情未随包分发。[复现说明](docs/REPRODUCE.md)列出输入格式、预测重放、结算复核及另存重训命令。
