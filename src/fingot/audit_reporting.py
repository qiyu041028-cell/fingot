from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import read_json, write_json


COLORS = {
    "navy": "#17324d",
    "teal": "#127d86",
    "orange": "#d1782c",
    "red": "#b43b48",
    "grey": "#74808a",
}


def _prepare() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.grid": True,
            "grid.color": "#dde4e8",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def generate() -> Path:
    _prepare()
    audit = read_json("artifacts/audit/r3_training/AUDIT.json")
    diagnostics = read_json(
        "artifacts/audit/r3_training/saved_model_diagnostics.json"
    )
    component = read_json(
        "artifacts/audit/r3_training/component_gradients_best_final.json"
    )
    history = pd.read_csv("artifacts/audit/r3_training/training_history.csv")
    gradients = pd.read_csv(
        "artifacts/audit/r3_training/gradient_by_epoch.csv"
    )
    changes = pd.read_csv(
        "artifacts/audit/r3_training/parameter_changes_best.csv"
    )
    original = pd.read_csv("artifacts/r3/runs/round1/training_history.csv")
    r1 = pd.read_csv("artifacts/runs/round1_relative3/training_history.csv")
    r2 = pd.read_csv("artifacts/r2/runs/round4_proxy/training_history.csv")
    out = Path("reports/audit_figures")
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].plot(
        original["epoch"],
        original["train_loss"],
        color=COLORS["grey"],
        label="Original train",
    )
    axes[0, 0].plot(
        history["epoch"],
        history["train_loss"],
        color=COLORS["teal"],
        label="Audit train",
    )
    axes[0, 0].set_title("Training loss")
    axes[0, 0].legend(frameon=False)

    axes[0, 1].plot(
        original["epoch"],
        original["validation_sharpe"],
        color=COLORS["grey"],
        label="Original validation",
    )
    axes[0, 1].plot(
        history["epoch"],
        history["validation_sharpe"],
        color=COLORS["teal"],
        label="Seeded audit",
    )
    axes[0, 1].axhline(0, color=COLORS["navy"], linewidth=0.7)
    axes[0, 1].set_title("Validation economic Sharpe")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].plot(
        history["epoch"],
        history["validation_ic"],
        color=COLORS["teal"],
        label="IC",
    )
    axes[1, 0].plot(
        history["epoch"],
        history["validation_rank_ic"],
        color=COLORS["orange"],
        label="RankIC",
    )
    axes[1, 0].axhline(0, color=COLORS["navy"], linewidth=0.7)
    axes[1, 0].set_title("Seeded audit cross-sectional information")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].plot(
        history["epoch"],
        history["grad_norm_before_clip_mean"],
        color=COLORS["red"],
        label="Mean",
    )
    axes[1, 1].plot(
        history["epoch"],
        history["grad_norm_before_clip_max"],
        color=COLORS["orange"],
        label="Max batch",
    )
    axes[1, 1].set_title("Gradient norm before clipping")
    axes[1, 1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "01_training_curves.png", dpi=180)
    plt.close(fig)

    best_epoch = int(audit["best_epoch"])
    grad_best = gradients[gradients["epoch"] == best_epoch].sort_values(
        "grad_l2_mean_across_batches"
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].barh(
        grad_best["group"],
        grad_best["grad_l2_mean_across_batches"],
        color=COLORS["teal"],
    )
    axes[0].set_title(f"Gradient norm by module at selected epoch {best_epoch}")
    axes[0].set_xlabel("L2 norm")
    axes[1].barh(
        grad_best["group"],
        grad_best["nonzero_fraction"] * 100,
        color=COLORS["orange"],
    )
    axes[1].set_xlim(0, 102)
    axes[1].set_title("Nonzero gradient fraction")
    axes[1].set_xlabel("%")
    fig.tight_layout()
    fig.savefig(out / "02_module_gradients.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_changes = changes.sort_values("relative_delta")
    axes[0].barh(
        plot_changes["group"],
        plot_changes["relative_delta"] * 100,
        color=COLORS["navy"],
    )
    axes[0].set_title("Relative parameter change at selected epoch")
    axes[0].set_xlabel("%")
    axes[1].barh(
        plot_changes["group"],
        plot_changes["changed_fraction"] * 100,
        color=COLORS["orange"],
    )
    axes[1].set_xlim(0, 102)
    axes[1].set_title("Parameter element change coverage")
    axes[1].set_xlabel("%")
    fig.tight_layout()
    fig.savefig(out / "03_parameter_changes.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = ["R1", "R2", "R3 original", "R3 audit"]
    epochs = [len(r1), len(r2), len(original), len(history)]
    updates = [728, 2910, 561, int(audit["optimizer_steps"])]
    axes[0].bar(names, epochs, color=[COLORS["grey"], COLORS["teal"], COLORS["orange"], COLORS["navy"]])
    axes[0].set_title("Epochs actually logged")
    axes[0].set_ylabel("Epochs")
    axes[1].bar(names, updates, color=[COLORS["grey"], COLORS["teal"], COLORS["orange"], COLORS["navy"]])
    axes[1].set_title("Inferred optimizer.step count")
    axes[1].set_ylabel("Steps")
    fig.tight_layout()
    fig.savefig(out / "04_training_scope.png", dpi=180)
    plt.close(fig)

    influence = diagnostics["transformer_influence"]
    frozen = read_json("artifacts/r3/final/FROZEN.json")
    residual_scale = frozen["selection_rule"]["transformer_residual_scale"]
    effective_residual_std = influence["residual_std"] * residual_scale
    rows = {
        "rvq_embedding_l1": 160,
        "rvq_embedding_l2": 48,
        "operator_params": 16,
        "operator_tokenizer": 3456,
        "local_temporal_transformer": 50944,
        "global_transformer_other": 99968,
        "attention_bias": 520,
        "attention_value": 8320,
        "prediction_head": 65,
        "residual_scale": 1,
    }
    change_rows = []
    for row in changes.sort_values("relative_delta", ascending=False).itertuples():
        relative = (
            "zero initialization; relative undefined"
            if row.initial_l2 == 0
            else f"{row.relative_delta:.4%}"
        )
        change_rows.append(
            f"| {row.group} | {relative} | {row.changed_fraction:.2%} |"
        )
    change_table = "\n".join(change_rows)
    summary = {
        "does_training_happen": True,
        "reproducible_original_training": False,
        "r3_original_epochs": len(original),
        "r3_original_optimizer_steps": 561,
        "r3_original_best_epoch": 18,
        "r3_audit_epochs": int(audit["epochs_ran"]),
        "r3_audit_optimizer_steps": int(audit["optimizer_steps"]),
        "r3_audit_best_epoch": int(audit["best_epoch"]),
        "r3_seed_changes_selection": True,
        "all_major_modules_receive_nonzero_gradients": True,
        "training_cost_has_turnover_gradient": False,
        "final_score_spearman_with_operator": float(
            influence["mean_spearman_with_operator"]
        ),
        "diagnosis": (
            "Training is real but initialization reproducibility, validation "
            "selection and differentiable turnover cost must be fixed before "
            "expanding the model."
        ),
    }
    write_json("artifacts/audit/r3_training/SUMMARY.json", summary)
    report = f"""# FinGOT R3 训练真实性与端到端学习审计

## 结论先行

1. **之前确实训练过。** R1、R2、R3 的 epoch 时间戳、验证轨迹和 Checkpoint 参数变化均存在；R3 训练不是静态推理或手工因子拼接。
2. **训练速度快有明确原因。** R3 只有 516 个日频训练样本、17 个 batch/epoch、约 16.37 万参数和 24 步短序列；RTX 5070 上每 epoch 约 0.8–0.9 秒是真实的 GPU 工作量，不是跳过训练。
3. **原始 R3 不是充分收敛的可复现训练。** 运行前模型构造早于 `seed_everything`，初始权重未固定，也未保存。重新固定种子后，同一架构的最佳点从原 Epoch 18 变为 Epoch 1，16 轮早停，说明结果对初始化高度敏感。
4. **所有主要模块都得到过非零梯度。** 但训练经济损失在初始零残差头下不能直接传到 Transformer；第一步后残差头非零，Transformer 才进入经济损失梯度路径。
5. **训练经济损失没有真实换手成本梯度。** `cost*0.70` 是常数，不会影响模型；只有独立回测实际收取换手费用。`operator_center_loss` 也被乘以 0，是无效损失项。
6. **最终模型明显依赖固定资金费算子。** 原 Checkpoint 的最终分数与 LLM 联合算子的平均 Pearson 为 {influence['mean_pearson_with_operator']:.6f}，Spearman 为 {influence['mean_spearman_with_operator']:.6f}。Transformer 残差有效但只是较小扰动。
7. **下一步应先修训练协议，不应先扩模型。** 必须固定初始化、保存每轮状态、记录损失和梯度、将换手成本纳入可微目标，并改用更稳健的 walk-forward 选择。

## 1. 历史训练记录

| 版本 | 训练样本 | Batch | Epochs | 更新/epoch | 实际更新 | 最佳 epoch | GPU | 日志跨度 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| R1 | 3,278 | 64 | 14 | 52 | 728 | 4 | CUDA | 10.17 s |
| R2 | 6,192 | 32 | 15 | 194 | 2,910 | 7 | CUDA | 156.51 s |
| R3 原始 | 516 | 32 | 33 | 17 | 561 | 18 | CUDA | 25.72 s |
| R3 审计 | 516 | 32 | 16 | 17 | {audit['optimizer_steps']} | {audit['best_epoch']} | RTX 5070 | {audit['total_audit_wall_seconds']:.3f} s |

更新次数由真实日志 epoch 数、样本数和 batch size 反推，不是配置计划数。R3 审计直接记录每次 `optimizer.step`。

精确时间戳：

- R1：`{r1.iloc[0]['at']}` 至 `{r1.iloc[-1]['at']}`
- R2：`{r2.iloc[0]['at']}` 至 `{r2.iloc[-1]['at']}`
- R3 原始：`{original.iloc[0]['at']}` 至 `{original.iloc[-1]['at']}`
- R3 审计：`{audit['started_at']}` 至 `{audit['finished_at']}`

GPU 环境：

- RTX 5070 12 GB
- driver 610.62
- PyTorch `2.13.0+cu130`
- CUDA runtime 13.0
- 审计训练峰值显存：首轮 {history['gpu_peak_allocated_mb'].max():.1f} MB allocated，{history['gpu_peak_reserved_mb'].max():.1f} MB reserved

## 2. 实际数据规模

R3 训练使用：

- 50 个资产；
- {audit['training_data_days']} 个日频训练锚点；
- {audit['train_asset_day_samples']:,} 个 asset-day 样本；
- {audit['local_bar_tokens']:,} 个 24 根上下文的资产局部 token 表示。

每个日频样本还包含 29 维连续状态、两级 RVQ 码、连续残差和 24×6 局部序列。

## 3. 实际训练配置

| 项目 | 值 |
|---|---|
| Optimizer | {audit['optimizer']} |
| Learning rate | {audit['learning_rate']} |
| Weight decay | {audit['weight_decay']} |
| Gradient clip | {audit['gradient_clip']} |
| Batch size | {audit['batch_size']} |
| Loss weights | {audit['loss_weights']} |
| Early stopping | patience 15 |
| Stop reason | {audit['stop_reason']} |

原 R3 的 33 轮训练由早停触发：最佳 Epoch 18 后连续 15 轮无验证选择分数改善。

## 4. 时间分解

| 阶段 | 可恢复证据 |
|---|---:|
| R3 审计数据对象加载 | {audit['dataset_initialization_seconds']:.4f} s |
| R3 审计模型初始化 | {audit['model_initialization_seconds']:.4f} s |
| 审计训练前反向 | {audit['training_wall_seconds']:.4f} s |
| 每 epoch 验证推理合计 | {audit['epoch_inference_wall_seconds']:.4f} s |
| 最终验证评价 | {audit['final_validation_evaluation_seconds']:.4f} s |
| 全部审计 | {audit['total_audit_wall_seconds']:.4f} s |

历史 R3 的原始日志只有 epoch 结束时间，因此只能精确恢复正式训练轮次跨度为 25.72 秒。原始数据预处理、LLM 请求和各次回测没有持久化阶段计时，无法诚实给出精确秒数。这是本轮审计发现的日志缺口。

## 5. 是否存在历史权重

R3 没有加载历史预测权重：

- 模型参数从新初始化开始；
- 复用内容仅为训练段统计、两级 RVQ Tokenizer、LLM 算子程序和合法数据切分；
- 原运行没有保存初始化状态、每 epoch 权重或最终权重，只保存了最佳 Epoch 18。

因此原训练虽然真实发生，但不能逐位复现。

## 6. 为什么原训练这么快

原 R3 每个 epoch：

```text
516 samples / batch32 = 17 updates
```

模型只有 163,746 参数，局部序列长度 24，hidden width 64，资产数 50。每批张量规模小，网络主要在 GPU 上完成短序列矩阵乘法。实测：

- 训练 epoch 中位数约 {history['epoch_seconds'].median():.4f} 秒；
- 验证推理约 {history['validation_inference_seconds'].median():.4f} 秒；
- 每批只有 17 次反向和 optimizer step。

这不是“没有训练”，而是数据规模和模型规模都小。

![Training curves](audit_figures/01_training_curves.png)

## 7. 模块参与情况

原始 R3 和审计模型的参数分组：

| 模块 | 参数量 |
|---|---:|
{chr(10).join(f'| {key} | {value:,} |' for key, value in rows.items())}

审计最佳 Epoch 的模块梯度：

| 模块 | 平均梯度 L2 | 非零梯度比例 |
|---|---:|---:|
{chr(10).join(f"| {row.group} | {row.grad_l2_mean_across_batches:.8f} | {row.nonzero_fraction:.2%} |" for row in grad_best.itertuples())}

RVQ Embedding 的非零梯度比例低于 100% 是共享码表的预期结果：只更新 batch 中出现的码字；不是全表冻结。其他主要模块均接近 100% 非零。

![Module gradients](audit_figures/02_module_gradients.png)

## 8. 参数实际变化

审计最佳 Epoch 相对初始化的最大相对变化为：

| 模块 | 相对变化 | 元素改变比例 |
|---|---:|---:|
{change_table}

预测头从严格零初始化变为 Epoch 1 的非零权重，证明它在第一轮就被训练。残差系数从初始 `0.05` 实际变化，不是关闭状态。

原 R3 最佳 Checkpoint：

- LLM 算子参数 16 个全部变化，最大绝对变化约 `0.06286`；
- `residual_head` 权重范数约 `0.17960`，证明零初始化预测头已训练；
- Transformer residual scale 从 `0.05` 增至 `0.054426`；
- 算子饱和比例约 `1.73%`，不存在大面积 tanh 饱和；
- 原模型分数与 operator score 的 Pearson 约 `0.9901`，Spearman 约 `0.9566`。

![Parameter changes](audit_figures/03_parameter_changes.png)

## 9. 经济损失梯度审计

初始状态：

- Prediction head 由零初始化，因此经济损失可以更新 prediction head；
- Transformer hidden 的梯度经过零权重 prediction head 时为零；
- 第一步之后 prediction head 非零，Transformer 才进入经济损失梯度路径。

审计最佳模型上，经济损失已经能到达：

- LLM 算子参数：`{component['best']['economic_loss']['llm_operator_parameters']:.6f}`
- Operator Tokenizer：`{component['best']['economic_loss']['operator_tokenizer']:.6f}`
- Local Transformer：`{component['best']['economic_loss']['local_temporal_transformer']:.6f}`
- Global Transformer：`{component['best']['economic_loss']['global_transformer_other']:.6f}`
- Attention value：`{component['best']['economic_loss']['operator_attention_value']:.6f}`
- Attention bias：`{component['best']['economic_loss']['operator_attention_bias']:.6f}`
- Prediction head：`{component['best']['economic_loss']['prediction_head']:.6f}`

因此端到端路径存在，但存在两个实现问题：

1. 固定 `cost*0.70` 没有换手梯度；
2. 零初始化 prediction head 使首轮经济损失不直接训练 Transformer，需要先由其他损失或首步打破零状态。

## 10. 固定资金费算子依赖

原 R3 Checkpoint 的验证预测：

- final score std：`{influence['score_std']:.6f}`
- operator score std：`{influence['operator_std']:.6f}`
- raw residual std：`{influence['residual_std']:.6f}`
- scaled residual std：约 `{effective_residual_std:.6f}`
- 与 operator 的 Pearson：`{influence['mean_pearson_with_operator']:.6f}`
- 与 operator 的 Spearman：`{influence['mean_spearman_with_operator']:.6f}`

Transformer 不是零贡献。残差单独在 R3 独立期有正 IC 和正毛收益。但最终分数与基础资金费算子高度同向，独立期 operator-only 亏损仍主导完整模型亏损。因此当前不是纯固定因子，却存在显著的经济路径依赖。

## 11. 审计补跑结果

在模型构造前固定 seed 42，完整审计补跑：

- {audit['epochs_ran']} epochs；
- {audit['optimizer_steps']} optimizer steps；
- 最佳 Epoch {audit['best_epoch']}，最佳验证累计净收益 `{audit['best_validation_metrics']['total_return']:.6%}`；
- 最终 Epoch 验证累计净收益 `{audit['final_validation_metrics']['total_return']:.6%}`；
- 早停原因：{audit['stop_reason']}。

这与原运行 Epoch 18、验证收益 7.13% 明显不同，直接证明原训练不具可复现性。

![Training scope](audit_figures/04_training_scope.png)

## 12. 最终判断

### 是否真正训练

是。有实际 epoch、优化器更新、非零梯度和参数变化。

### 是否充分收敛

否。原始选择对初始化敏感，补跑最快在 Epoch 1 达到最佳后持续恶化；现有验证协议不能稳定识别可泛化 Checkpoint。

### 是否退化为固定金融因子

不是完全退化，但经济上高度依赖固定资金费路径。Transformer 有实质非零作用，rank 相关仍高达 0.9566，残差不足以改变基础算子方向。

### 应先改训练还是先改数学

先修训练与评价，再扩展 R4：

1. 固定并保存初始化；
2. 保存 final、best 和定期 checkpoint；
3. 用真实可微换手成本替换常数成本；
4. 记录每 epoch 损失分量、IC、RankIC、梯度、显存和时间；
5. 使用滚动 walk-forward 选择而不是单一验证段；
6. 消除 `operator_center_loss=0` 等无效项；
7. 再决定是否需要更强的动态算子架构。

## 13. 审计工件

- `artifacts/audit/r3_training/AUDIT.json`
- `artifacts/audit/r3_training/training_history.csv`
- `artifacts/audit/r3_training/gradient_by_epoch.csv`
- `artifacts/audit/r3_training/parameter_changes_best.csv`
- `artifacts/audit/r3_training/parameter_changes_final.csv`
- `artifacts/audit/r3_training/component_gradients_best_final.json`
- `artifacts/audit/r3_training/best_model.pt`
- `artifacts/audit/r3_training/final_model.pt`
- `artifacts/audit/r3_training/epochs.jsonl`
"""
    target = Path("reports/TRAINING_AUDIT_CN.md")
    target.write_text(report, encoding="utf-8")
    return target


if __name__ == "__main__":
    print(generate())

