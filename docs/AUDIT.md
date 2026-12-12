# v16_r2 · 发布前复核 / Audit record

## 范围与证据

本次只读复查已完成的运行。未训练、未改动模型或决策参数。配置与工作目录中的 v16_r2.yaml 逐字节一致。算子文件仅移除两处指向本地历史记录的路径，三个函数的源码、初值、固定 prior 参数与算子哈希保持不变。包内只保留冻结算子的加载函数。执行脚本的默认路径指向 v16_r2，并增加防覆盖检查。完整原始命令行和训练时源码哈希未随旧检查点保存，当前工件的一致性检查无法证明全部历史环境逐字节相同。

- 以原始五分钟时间网格复查可见性。节点需要连续 24 根已出现的 K 线，交易掩码来自信号时点。模型仅接收局部序列、状态、图、两级编码、残差和节点掩码。将未来价格标签、标签掩码、资金费和成交前收益替换后，测试样本的输出与 LP 持仓不变。全部 159 次重放均在剔除标签字段后求解。
- 根据实际训练索引复算局部、状态、边特征均值与尺度、RVQ 输入与残差尺度及四期限标签尺度。核对 24 份统计和码本副本。源码中码本仅拟合初训可用状态，未重新拟合聚类。最后一个拟合样本的最长标签于 2026-05-01 23:05 UTC 结算。初训 3,926 个训练锚点、57 个验证日，每周 321 个训练锚点、36 个验证日。
- CUDA 下按种子 42 初始化的参数与初训入口完全相同。23 次周更均继承前期选中参数且更新后发生变化。按原 CUDA 环境重放的 159 天四期限预测、门控先验和资金费预测与原存档最大绝对差均为零。另一 CPU 环境的最大差分别为 0.00025818、0.00000024、0.00000059，前两项为标准化单位，所有 LP 持仓在容差内一致。
- 23:55 UTC 开始的 K 线在 00:00 收盘，此时按旧仓估值。00:05 开盘模拟调仓，次日 00:05 结算。决策前漂移和实际成交前漂移分别计算，权益分母包含资金费和实际费用。正费率对应多头成本。预测净收益和已实现净收益各自减去对应成本一次，账本的 funding_return 已有方向，不再取负。
- 按 260 份输入哈希核对原始数据。14,140 个事件使用标记开盘价，14,110 个事件以成交开盘价代理。逐日复算价格、资金费、三项费用、实际换手、权益、月度统计、年化波动率、Sharpe、滚动 30 日 Sharpe 与最大回撤。原始数据复算期末权益为 121,669.172854 USDT，逐日权益最大误差 0.000898 USDT。[审计数值](../artifacts/r2/rolling/v16_r2/audit.json)与此次复算一致。

## Optimization checks

Let `F(c,w) = c·w − 0.006 ‖w−w_old‖₁`. The LP maximizes F with zero net exposure, gross exposure at most 1, per-asset absolute weight at most 0.10 and active turnover at most 0.30. The retention set extends from the 30 most liquid eligible assets to 50 for existing positions. Mandatory exits are exempt from the active cap and still pay execution costs. The effective neutrality constraint is equality even though the configuration retains a legacy max_net_weight field. The LP-specific cap takes precedence over the generic 0.75 field. No fallback to the training-only 0.75 cap occurred.

For predicted net returns p and realized net returns y, both SPO+ oracles share the same feasible set and entering portfolio. With z(c) maximizing F, the loss is `F(2p−y,z(2p−y)) − F(2p−y,z(y))`. Its subgradient with respect to p is `2[z(2p−y)−z(y)]`. The tests check directional finite differences, forced exits and cap handling. The differentiable auxiliary portfolio loss uses soft weights. The SPO+ oracles, economic validation and trading use the LP. Each training epoch and validation window starts flat. The 159-day evaluation carries the account continuously.

Full-period Sharpe uses zero risk-free return and population daily volatility scaled by √365. Rolling 30-day Sharpe uses sample volatility. Drawdown includes initial capital. Monthly net returns compound. The price and funding columns in rolling_summary.json monthly entries are sums of daily return contributions, while results/monthly.csv uses USDT at the start of each day.

## Interpretation

The same history informed development choices. No independent holdout claim is made. Daily top-30 24 h price RankIC was +0.0401. The mean position-weighted predicted return after funding was 150.59 bp versus 16.21 bp realized before trading costs. The model's quantitative forecasts were poorly calibrated. Short price P&L dominated and the three largest symbol contributions accounted for 64.2% of price P&L. Funding proxies, fixed costs, the fixed universe and lack of order-book simulation limit interpretation.
