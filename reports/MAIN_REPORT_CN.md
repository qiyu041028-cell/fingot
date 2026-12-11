# FinGOT：动态 Operator Transformer 与 Rolling Walk-forward 报告

## 结论

本轮保持主线不变：LLM 自主构造离散—连续联合算子 → Operator Tokenization → 动态迭代 Operator Transformer → 多期限金融预测 → 组合优化与真实成本回测。技术研发主体是 Round10 v6；主要 rolling 口径为 weekly warm-start 更新，2026-07-01 至 2026-12-08 连续净收益 12.4273%，Sharpe 1.2189，最大回撤 -13.9123%，23/23 次更新成功，LP solved 100.0000%。

Repaired R2 仍是保留的历史正结果：320,644 参数；validation 净收益 1.4083%、Sharpe 0.3785；development holdout 净收益 11.0183%、Sharpe 2.4455。它不再作为 rolling 学习系统的主要验收口径。

权重一致性审计确认 run best、metadata 和 final_repaired 的 SHA-256 均为 69cd09e42afcd3a35cef05dd08d117f270fbef45e735de3e8ff30a1ad7a07813。旧口径 holdout 重放仍为 11.0183% / Sharpe 2.4455；最新 validation 1.4083% 是当前 processed/RVQ 工件下的重评估，而非权重变化。R3 增量数据已接入扩展面板，2026-10 至 12 可作为回顾性 stress。

分阶段训练显著改善预测学习：round6 stage1 最后一个 Epoch 的 24h rank IC 为 0.0571，平均多期限 IC 为 0.0541；stage2 最高 24h IC 为 0.0750。但经济结果没有超过 baseline，因此不替换已冻结模型。

round8 in-session LLM 程序进一步把 relation/node 扩展到 16 通道和 4756 参数，使用 code-conditioned state matrix 与跨资产 bilinear contraction。round8 v2 在 Jul–Sep validation 取得 6.1341% / Sharpe 1.3865，Oct–Dec stress 为 -12.6813% / Sharpe -3.6306；按多窗口规则仍保留 repaired R2 为最终模型。

随后实现的第三类内部动态迭代机制将同一 Round8 联合算子、Operator Tokenization 和 Operator Transformer 执行两轮：`O^k=Operator(c,x,s^k)`，`H^(k+1)=Transformer(T^k)`，`s^(k+1)=StateUpdate(s^k,H^(k+1))`。round9 validation 7.2936% / Sharpe 1.6910，stress -11.8922% / Sharpe -3.2918。审计发现 round2 relation RMS 变化 0.9870%，state-update 梯度存在但较小。修正因果漂移与强制平仓后重新训练的 round10 v6，固定分组 validation/stress 为 6.6767% / 1.5302 与 -11.8014% / -3.3019；统一 LP 主口径为 2.9166% / 0.6510 与 -8.8971% / -2.1285。

![Training curves](r2_figures/01_training_validation_curves.png)

## 0A. validation 口径一致性

旧 training/frozen economic 分数使用 `_economic_score`，最佳 Epoch 1 为 -1.2977 Sharpe、-11.6776 bp/day；它使用全部有效资产的 20%/20% 分组、无换手 buffer 和 panel cumulative funding。最新 `r2_backtest.py` 使用 top-30 liquidity、3% turnover buffer 和资金费事件/标记价。用 frozen tokenizer/stats 重放的旧协议 validation 为 -11.3536% / Sharpe -1.2969；当前 processed/RVQ 重评估为 1.4083% / Sharpe 0.3785。权重 SHA-256 全部一致，因此差异来自 Tokenizer/统计工件和回测口径，不是模型权重变化。

## 1. 损失与梯度审计

预测损失使用训练期 target_scale 归一化；economic 使用 24 小时 open-to-open 收益、同 entry/exit 资金费差和真实换手成本，并除以 0.01 进入百分比量级。审计脚本逐损失 backward，记录裁剪前后全局 L2。

repaired R2 最佳权重：

| 损失 | 平均数值 | 裁剪前 L2 | 裁剪后 L2 |
|---|---:|---:|---:|
| nll | 0.772096 | 1.648951 | 1.648951 |
| mse | 1.920848 | 0.609192 | 0.609192 |
| relative | 1.050993 | 0.526275 | 0.526275 |
| rank | 0.753729 | 0.075674 | 0.075674 |
| economic | 0.218276 | 0.814602 | 0.814602 |

round6 最佳权重：

| 损失 | 平均数值 | 裁剪前 L2 | 裁剪后 L2 |
|---|---:|---:|---:|
| nll | 0.745978 | 2.199684 | 2.199684 |
| mse | 1.555959 | 0.212878 | 0.212878 |
| relative | 0.690838 | 0.121931 | 0.121931 |
| rank | 0.700643 | 0.041337 | 0.041337 |
| economic | 0.160282 | 1.639937 | 1.639937 |

NLL 与 economic 是主要梯度源；旧 rank 阈值 0.10 使排序梯度太小。分阶段实现把 rank threshold 降到 0.05，第一阶段关闭 economic，第二阶段以更低学习率联合微调，并把 economic 组合限制到每日流动性前 30 资产。

![Loss gradients](r2_figures/02_loss_gradient_audit.png)

## 2. 分阶段训练

高密度预测流作用于 6,708 行；日频经济流作用于 516 行，两阶段共同更新同一模型参数。stage1/2 学习率 0.00025/0.00008；最大 Epoch 16/16；patience 6/5；预测损失权重 NLL/MSE/relative/rank 为 0.02/0.15/0.30/0.50 与 0.02/0.10/0.20/0.50；stage2 economic 权重 0.25。

round6 实际耗时约 173.0 秒 + 170.3 秒，更新 3,360 + 3,360 次；stage2 最佳 Epoch 14。round7 实际耗时约 190.6 秒 + 105.5 秒，更新 3,360 + 1,890 次。所有 initial、stage best、final 和逐 Epoch checkpoint 已保存。

## 3. round6 经济结果

| window | 净收益 | Sharpe | 回撤 | 换手 | 成本合计 USDT | funding USDT |
|---|---:|---:|---:|---:|---:|---:|
| validation | -2.5896% | -0.1563 | -23.4496% | 1.0403 | 12627.60 | -372.08 |
| holdout | -8.5766% | -1.2865 | -12.3050% | 0.9278 | 9550.88 | 123.79 |

rank IC 提升没有转化为正经济收益；stage2 validation 平均换手约 1.04，economic loss 在训练集转负但外部窗口恶化，属于经济目标过拟合信号。

## 4. round7 联合算子

round7 实际 LLM API 调用返回 401 Unauthorized。为继续审计，生成明确标注的 deterministic fallback，而非伪造成 LLM 程序：[program_round7_fallback.json](../artifacts/r2/llm/program_round7_fallback.json)。

fallback 保留 round6 funding prior，扩展 relation/node 至 8 通道、32 参数，使用六个 code 通道和有界外积摘要：code_matrix = src_code.unsqueeze(3) * dst_code.unsqueeze(2)，outer = code_matrix.mean(3).mean(2)。安全编译状态为 PASS。其 holdout 净收益 -8.5375%、Sharpe -1.5866，按预设规则拒绝。

## 4A. R3 增量数据接入与 round8 in-session LLM 算子

外部 provider 仍然返回 `INVALID_API_KEY`（HTTP 401）。因此 round8 使用本轮可用的 Codex in-session LLM 构造，并在 provenance 中明确 `constructor=Codex in-session LLM construction`、`deterministic_fallback=false`；这不是 round7 deterministic fallback，也不是伪外部 API 结果。

round8 契约：PASS，relation shape [2, 5, 5, 16]，node shape [2, 5, 16]，可学习参数 4,756。数学结构为：

```text
U(c)=cU_c
A(c)=W_A+W_U U(c)
h=A(c)x
B(h_s,h_d)=W_2(h_s \odot h_d)
r=tanh(B+code_path+market_path+edge_path)
```

这不是对外积取均值：`h_s` 与 `h_d` 的逐元素乘积是跨源/目标资产的 12 维 Hadamard 乘积，再经 `W_2` 完整收缩；离散 code 先条件化连续状态矩阵 `A(c)`。资金费 prior 只作为可学习尾部分量，不固定为永久方向。

R3 增量面板已复用 `data/okx_r3_increment`，不重复下载。扩展 processed 覆盖 2024-11-01 至 2026-12-08；训练 7,891 个每 2 小时锚点，其中 607 个 23:55 日频经济行；Jul–Sep validation 92 天；Oct–Dec 回顾 stress 67 个成熟 24h 区间。历史 1m mark 与 R3 5m mark 已对齐，stress 的 `funding_trade_close_fallback_events=0`。

round8 v2 分阶段训练：stage1 7 Epoch（IC 选择早停），stage2 最佳 Epoch 2，总 13 Epoch；更新次数约 3,211 次。完整 initial/stage best/final/epoch checkpoints 已保存。

round8 v2 真实成本回测：validation 净收益 6.1341%、Sharpe 1.3865、回撤 -5.9128%、换手 0.4873；Oct–Dec stress 净收益 -12.6813%、Sharpe -3.6306、回撤 -15.0763%、换手 0.3955。同窗口 repaired R2 为 validation 19.6508% / Sharpe 4.0521，stress -15.2344% / Sharpe -4.4077。

预测质量审计显示 round8 stress 前30流动性 daily RankIC **+0.0510 / ICIR 0.2046**，高于 repaired R2 的 +0.0201 / 0.0927；但两端绝对收益均负，full 净收益被资金费和 prior 拖累。因此按固定规则不替换 repaired R2。

## 4B. 内部动态迭代、SPO+ 与组合优化

当前 repaired R2 只有 k=1；round9 实现真正的第三类机制。每轮用 `operator_state=state_norm+W_s s^k` 重新计算关系/节点算子与 Operator Token；同一两层 Transformer 生成 `H^k`；`s^(k+1)=tanh(s^k+MLP([s^k,H^k,O^k,edge_summary]))`。历史行情只进入初始 `x`，内部状态不引入未来数据。round9 使用同一 Round8 程序和同一数据面板，只启用 `dynamic_iterations=2`，从而隔离动态机制贡献。

round9 训练 stage1 7 Epoch、stage2 最佳第 1 Epoch；validation full/prior-only/got-only 净收益分别为 7.2936% / 2.9008% / -8.6277%；stress 分别为 -11.8922% / -12.1899% / -11.6775%。这确认 funding prior 仍是收益的主要来源，而 stress 中 Transformer residual 有改善作用但不能完全抵消 prior 的方向损失。

动态执行审计确认每轮重算：round1/round2 relation RMS 为 0.070397 / 0.071092，round2 相对变化 0.9870%；relation-token RMS 变化 -0.00001195。state saturation 为 0，没有 tanh 饱和。backward gradient L2：relation round1/2 5.440e-07 / 5.728e-07，node operator 9.717e-06 / 1.105e-05，state update 2.980e-08。因此机制真实存在，但全局 hidden 对下一轮数学运算的反馈过弱。

成本感知 LP 决策模型使用 `max E[w(r_price-r_funding)]-12bp*sum|w-w_drift|`，线性化 turnover 和 gross，约束 net=0、gross≤100%、单资产≤10%、换手≤75%。`w_drift` 现在只用上一期已到期 24h 收益更新；资产移出 top-30 时进入 LP 变量并强制 `w=0`，其强制平仓进入换手成本。若最小强制换手超过上限，LP 会如实报告 infeasible，不会静默沿用旧仓位。

round9/round10 已新增 `funding_prediction` 头，目标为未来持仓资金费成本；SPO 的 `c_hat` 使用 `predicted_price-predicted_funding`。但 learned-funding LP 在 validation 明显变差，说明当前 funding head 还不能替代因果历史资金费代理。回测实际资金费仍全部使用真实事件/标记价。

SPO+ 使用同一 LP 作为 oracle：`z=(w,u)`，`c_true` 为真实价格收益减未来资金费，shifted cost 严格为 `2c_hat-c_true`。autograd 次梯度是 `2(z_true-z_shifted)`，直接更新 mean/funding 预测头、Transformer、Operator Tokenization、state update 和 round8 算子连续参数；`logvar` 不进入线性 LP 目标，只由 NLL 训练。数学审计确认 true/shifted oracle 最优，tiny finite difference 为零，这是 LP 分段常数解的正确表现；epsilon=0.1 跨 region 后 finite difference 改变，因此 autograd 是次梯度。round10 v6 保留预测损失并设置 `spo_weight=20`；真实固定分组回测为 validation 6.6767% / Sharpe 1.5302，stress -11.8014% / Sharpe -3.3019。统一 LP 主口径为 validation 2.9166% / Sharpe 0.6510，stress -8.8971% / Sharpe -2.1285。

冻结预测 LP 对比：

| candidate/window | 固定分组净收益 | LP 净收益 | 固定 Sharpe | LP Sharpe | 固定换手 | LP 换手 |
|---|---:|---:|---:|---:|---:|---:|
| repaired validation | 19.6508% | 16.3779% | 4.0521 | 3.4493 | 0.7482 | 0.6196 |
| repaired stress | -15.2344% | -15.7406% | -4.4077 | -4.0124 | 0.6318 | 0.5893 |
| round8 validation | 6.1341% | 4.7319% | 1.3865 | 1.0780 | 0.4873 | 0.3114 |
| round8 stress | -12.6813% | -10.0185% | -3.6306 | -2.8218 | 0.3955 | 0.2999 |
| round9 validation | 7.2936% | 1.4104% | 1.6910 | 0.3876 | 0.4928 | 0.3164 |
| round9 stress | -11.8922% | -14.5155% | -3.2918 | -3.8327 | 0.3881 | 0.3182 |

round10 v6 统一 LP 的校准与 regret：

| window | q1 实际bp | q3 实际bp | q5 实际bp | q5 bias bp | LP 预测目标bp | LP 实现bp | mean regret bp | oracle 实现bp/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | 38.86 | 51.00 | 63.55 | 71.87 | 129.47 | 4.74 | 124.73 | 294.92 |
| stress | -57.74 | -93.45 | -101.80 | 275.45 | 189.12 | -13.39 | 202.51 | 258.03 |

结论：oracle 经济空间充足（validation 294.92 bp/day，stress 258.03 bp/day），但 round10 v6 平均 decision regret 分别为 124.73 和 202.51 bp。stress q5 的预测偏高达 275.45 bp，因此主要瓶颈是净收益校准与 stress 机制变化，而不是 oracle 空间不足。

## 5. 多窗口经济选择

R3 增量数据已接入，扩展面板覆盖 2024-11-01 至 2026-12-08。Jul–Sep 是滚动 validation，Oct–Dec 是已观察阶段的回顾性 stress；后者不重新称为独立盲测。

已额外加入一个前滚动窗口：train 2024-11–2025-09、validation 2025-10–12、stress 2026-01–03。该窗口的 tokenizer、归一化、RVQ、模型权重和 LP 配置独立重建。结果明显为负，因此不允许根据当前 2026 stress 表现向前选择模型；也确认 round10 当前结构在较早市场阶段泛化不足。

| candidate | window | intervals | 净收益 | Sharpe | 回撤 | 换手 | 成本合计 | funding |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| repaired_r2_full | validation | 91 | 1.4083% | 0.3785 | -8.3960% | 0.6941 | 7728.16 | -1518.17 |
| repaired_r2_full | holdout | 90 | 11.0183% | 2.4455 | -7.2037% | 0.7500 | 8253.11 | -975.78 |
| round6_joint | validation | 91 | -7.3761% | -1.3997 | -14.2709% | 0.4066 | 4473.04 | -1490.53 |
| round6_joint | holdout | 90 | -0.1765% | 0.0462 | -6.4500% | 0.4852 | 5216.56 | -905.30 |
| staged_round6_v8 | validation | 91 | -2.5896% | -0.1563 | -23.4496% | 1.0403 | 12627.60 | -372.08 |
| staged_round6_v8 | holdout | 90 | -8.5766% | -1.2865 | -12.3050% | 0.9278 | 9550.88 | 123.79 |
| staged_round7_v1 | holdout | 90 | -8.5375% | -1.5866 | -12.9095% | 0.7889 | 8336.73 | -22.84 |
| repaired_r2_full/extended | validation | 92 | 19.6508% | 4.0521 | -6.4424% | 0.7482 | 8594.99 | -1008.42 |
| repaired_r2_full/extended | stress | 67 | -15.2344% | -4.4077 | -16.9942% | 0.6318 | 4918.79 | -2020.53 |
| round8_extended_v2 | validation | 92 | 6.1341% | 1.3865 | -5.9128% | 0.4873 | 5455.72 | -960.67 |
| round8_extended_v2 | stress | 67 | -12.6813% | -3.6306 | -15.0763% | 0.3955 | 3043.54 | -2051.02 |
| round9_dynamic_v2 | validation | 92 | 7.2936% | 1.6910 | -5.2551% | 0.4928 | 5531.89 | -964.94 |
| round9_dynamic_v2 | stress | 67 | -11.8922% | -3.2918 | -14.5450% | 0.3881 | 3016.74 | -2072.29 |
| round10_spo_v6/fixeddiag | validation | 92 | 6.6767% | 1.5302 | -5.2551% | 0.4891 | 5461.48 | -961.89 |
| round10_spo_v6/fixeddiag | stress | 67 | -11.8014% | -3.3019 | -14.5224% | 0.3806 | 2970.33 | -2080.68 |
| round10_spo_v6/unifiedLP | validation | 92 | 2.9166% | 0.6510 | -8.0912% | 0.3572 | 3931.73 | -1109.13 |
| round10_spo_v6/unifiedLP | stress | 67 | -8.8971% | -2.1285 | -12.4922% | 0.3610 | 2867.42 | -2298.41 |
| round10/rolling2025H2/fixeddiag | validation | 92 | -15.3602% | -2.5151 | -16.5340% | 0.7065 | 7159.16 | -1448.35 |
| round10/rolling2025H2/fixeddiag | stress | 90 | -27.9047% | -5.9258 | -31.6480% | 0.6611 | 6011.76 | -8631.87 |
| round10/rolling2025H2/unifiedLP | validation | 92 | -14.2590% | -2.0271 | -17.2722% | 0.4815 | 4814.37 | -1567.05 |
| round10/rolling2025H2/unifiedLP | stress | 90 | -30.5088% | -6.0523 | -32.4254% | 0.5129 | 4403.63 | -9378.60 |

多窗口汇总：

| candidate | 窗口 | 平均净收益 | 最差净收益 | 平均 Sharpe | 平均换手 |
|---|---:|---:|---:|---:|---:|
| repaired_r2_full | 2 | 6.2133% | 1.4083% | 1.4120 | 0.7221 |
| round6_joint | 2 | -3.7763% | -7.3761% | -0.6767 | 0.4459 |
| staged_round6_v8 | 2 | -5.5831% | -8.5766% | -0.7214 | 0.9840 |
| staged_round6_v8_stage1 | 2 | -17.1060% | -21.6767% | -2.3097 | 0.9448 |
| staged_round7_v1 | 1 | -8.5375% | -8.5375% | -1.5866 | 0.7889 |
| staged_round7_v1_stage1 | 2 | -20.2994% | -26.2301% | -2.8794 | 0.8519 |

![Holdout equity](r2_figures/03_multiwindow_holdout_equity.png)

## 5A. 真正 Rolling Walk-forward

主要经济口径改为连续账户 weekly rolling：初始 cutoff 为 2026-06-30，初始模型使用 4,649 个高密度锚点和 58 个因果验证锚点，训练 147.9 秒。此后 2026-07-03 至 2026-12-08 每周五更新；每个 cutoff 只使用锚点时间早于 cutoff 且最长 72h 标签已经成熟的样本，训练窗口约 365 天。RVQ 和 normalization 冻结在初始 cutoff，连续参数用上一期模型 warm-start；stage1 保留全部高密度样本，stage2 只使用 23 点日频决策流。

v9 共有 23 个 weekly 更新，成功 23 个；第一个 cutoff 2026-07-03，最后一个 cutoff 2026-12-04。更新训练总耗时 645.5 秒，加初始模型合计 793.4 秒。逐期 initial/stage best/final/checkpoint、training history、gradient history 和 rolling metadata 均已保存。

| 指标 | 数值 |
|---|---:|
| 账本行数 | 161 |
| 最终权益 | 112,427.35 |
| 连续累计净收益 | 12.4273% |
| Sharpe | 1.2189 |
| 最大回撤 | -13.9123% |
| 30日滚动 Sharpe 均值/最小/最大 | 0.4975 / -3.9486 / 4.8508 |
| 平均换手 | 0.4459 |
| 交易覆盖率 | 98.7578% |
| LP solved | 100.0000% |
| funding 合计 | -2,844.01 USDT |
| fee/spread/impact 合计 | 3712.35 / 1484.94 / 3712.35 USDT |

月度分解：

| 月份 | 净收益 | 价格收益简单和 | funding收益简单和 | 成本合计 USDT | 平均换手 |
|---|---:|---:|---:|---:|---:|
| 2026-07 | 3.6500% | 5.4069% | -0.7514% | 989.39 | 0.2595 |
| 2026-08 | 3.1127% | 4.8430% | -0.3220% | 1,272.11 | 0.3298 |
| 2026-09 | -2.2010% | 0.3669% | -0.3140% | 1,958.54 | 0.5171 |
| 2026-10 | -3.1839% | 0.3831% | -1.4603% | 1,883.71 | 0.5013 |
| 2026-11 | 1.2671% | 3.5788% | -0.0190% | 2,248.65 | 0.6036 |
| 2026-12 | 9.7084% | 9.8275% | 0.0821% | 557.24 | 0.5453 |

![Round10 weekly rolling equity](r2_figures/04_round10_weekly_rolling_equity.png)

逐期更新账本中的 `update_cutoff` 与 `update_success` 保留每个决策使用的模型版本；训练/评价统一使用 LP，而不是固定前后 20% 分组。这里仍是 2026-07 至 12 的回顾性研发评价，不称为独立盲测。

## 6. 技术主体与最终配置

历史候选选择规则仍然保留：候选必须通过安全编译、真实 economic 行参与和核心模块参数更新。Repaired R2 是历史盈利冻结结果；round6 joint、staged round6、round6 stage1-only、staged round7、round8 v1/v2、round9 dynamic、round10 SPO+ v2/v6 的固定窗口结果按当时规则拒绝。本轮按用户要求不再把研发整体退回 Repaired R2，而是以 Round10 v6 统一 LP 架构作为 rolling learning 主体，配置为 [configs/r2_round10_spo.yaml](../configs/r2_round10_spo.yaml)。

该配置保留 operator_dim 16、hidden 96、两层全局交互、4 heads、dynamic_iterations 2、funding prediction 和 SPO+；模型参数量与 Round10 v6 一致。Repaired R2 的 accepted 配置仍保存为 [configs/r2.yaml](../configs/r2.yaml)，分阶段复现配置保存为 [configs/r2_staged.yaml](../configs/r2_staged.yaml)。

## 7. 工件与命令

- baseline 训练：[repaired_r2_full](../artifacts/r2/runs/repaired_r2_full)
- baseline 冻结：[final_repaired](../artifacts/r2/final_repaired)
- staged round6：[staged_round6_v8](../artifacts/r2/runs/staged_round6_v8)
- staged round7：[staged_round7_v1](../artifacts/r2/runs/staged_round7_v1)
- round8 in-session LLM 算子：[program_round8_insession.json](../artifacts/r2/llm/program_round8_insession.json)
- round8 训练：[round8_extended_v2](../artifacts/r2/runs/round8_extended_v2)
- round8 validation：[round8_extended_v2_validation](../artifacts/r2/backtests/round8_extended_v2_validation)
- round8 stress：[round8_extended_v2_holdout](../artifacts/r2/backtests/round8_extended_v2_holdout)
- round9 训练：[round9_dynamic_v2](../artifacts/r2/runs/round9_dynamic_v2)
- round9 回测：[validation](../artifacts/r2/backtests/round9_dynamic_v2_validation)、[stress](../artifacts/r2/backtests/round9_dynamic_v2_holdout)
- round10 训练：[round10_spo_v6](../artifacts/r2/runs/round10_spo_v6)
- round10 固定分组诊断：[validation](../artifacts/r2/backtests/round10_spo_v6_validation_fixeddiag)、[stress](../artifacts/r2/backtests/round10_spo_v6_holdout_fixeddiag)
- round10 统一 LP 主评价：[validation](../artifacts/r2/backtests/round10_spo_v6_validation_unified_lp)、[stress](../artifacts/r2/backtests/round10_spo_v6_holdout_unified_lp)
- 真正 weekly rolling：[rolling summary](../artifacts/r2/rolling/round10_weekly_causal_walk_v9/rolling_summary.json)、[continuous ledger](../artifacts/r2/rolling/round10_weekly_causal_walk_v9/continuous_ledger.parquet)
- rolling 初始模型与更新：[initial model](../artifacts/r2/rolling/round10_weekly_causal_v16/initial_model)、[v9 updates](../artifacts/r2/rolling/round10_weekly_causal_walk_v9)
- 前滚动窗口：[round10_rolling_2025h2](../artifacts/r2/runs/round10_rolling_2025h2)
- SPO+ 数学审计：[spo_math_audit.json](../artifacts/r2/diagnostics/spo_math_audit.json)
- 动态迭代审计：[round9_dynamic_audit.json](../artifacts/r2/diagnostics/round9_dynamic_audit.json)
- 校准/regret/oracle：[validation](../artifacts/r2/diagnostics/round10_v6_validation_economics_audit.json)、[stress](../artifacts/r2/diagnostics/round10_v6_stress_economics_audit.json)
- LP 决策层：[repaired](../artifacts/r2/backtests/repaired_r2_full_extended_validation_lp)、[round8](../artifacts/r2/backtests/round8_extended_v2_holdout_lp)、[round9](../artifacts/r2/backtests/round9_dynamic_v2_holdout_lp)
- 完整契约：[repaired](../artifacts/r2/contracts/repaired_r2_full_contract)、[round10](../artifacts/r2/contracts/round10_spo_v2_contract)
- 权重一致性审计：[baseline_consistency_audit.json](../artifacts/r2/diagnostics/baseline_consistency_audit.json)
- 多窗口结果：[multiwindow_selection.json](../artifacts/r2/diagnostics/multiwindow_selection.json)
- 损失审计：[repaired](../artifacts/r2/diagnostics/repaired_loss_audit.json)、[round6](../artifacts/r2/diagnostics/operator6_loss_audit.json)

```bash
cd /mnt/d/codex_project/fingot
export PYTHONPATH=src
python3 scripts/r2_train.py --program artifacts/r2/llm/program_round4.json --run-name repaired_r2_full
python3 scripts/r2_backtest.py --run artifacts/r2/runs/repaired_r2_full --split holdout --output artifacts/r2/backtests/repaired_r2_full
python3 scripts/r2_train.py --config configs/r2_staged.yaml --program artifacts/r2/llm/program_round6.json --run-name staged_round6_v8
python3 scripts/r2_loss_audit.py --run artifacts/r2/runs/repaired_r2_full --output artifacts/r2/diagnostics/repaired_loss_audit.json
python3 scripts/r2_multiwindow_report.py
python3 scripts/r10_rolling_walkforward.py --initial-run artifacts/r2/rolling/round10_weekly_causal_v16/initial_model --output artifacts/r2/rolling/round10_weekly_causal_walk_v9
python3 scripts/generate_main_report_cn.py
```

## 8. 边界

所有窗口均属回顾性研发评价；2026-07 至 12 的 rolling 结果同样不能重新称为独立盲测。固定模型 stress 只作为长期鲁棒性诊断。成本按每期 `previous_equity` 折算为 USDT，不使用零交易或降费制造收益。外部 provider key 仍无效；round8 使用 in-session LLM 构造并明确 provenance。下一步若恢复外部 provider key，应将 round8 的 bilinear/code-conditioned 构造反馈给真实 API 继续自主迭代。
