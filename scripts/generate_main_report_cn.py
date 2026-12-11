from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "r2_figures"


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def pct(value: float) -> str:
    return f"{100.0 * float(value):.4f}%"


def fig(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def figures() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    baseline = pd.read_csv(ROOT / "artifacts/r2/runs/repaired_r2_full/training_history.csv")
    staged = pd.read_csv(ROOT / "artifacts/r2/runs/staged_round6_v8/training_history.csv")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    axes[0].plot(baseline.epoch, baseline.train_loss, "o-", label="repaired R2")
    axes[0].plot(staged.global_epoch, staged.train_loss, "s-", label="staged round6")
    axes[0].set_ylabel("train loss")
    axes[0].legend(frameon=False)
    for stage, marker in (("prediction", "o"), ("economic_finetune", "s")):
        frame = staged[staged.stage == stage]
        axes[1].plot(frame.stage_epoch, frame.prediction_rank_ic, marker + "-", label=stage)
    axes[1].set_ylabel("24h rank IC")
    axes[1].legend(frameon=False)
    stage2 = staged[staged.stage == "economic_finetune"]
    axes[2].plot(stage2.stage_epoch, stage2.validation_mean_net_bp, "o-")
    axes[2].axhline(0, color="gray", linewidth=0.8)
    axes[2].set_xlabel("stage epoch")
    axes[2].set_ylabel("validation net bp")
    fig.tight_layout()
    fig.savefig(FIG / "01_training_validation_curves.png", dpi=180)
    plt.close(fig)

    audits = {
        "repaired": load("artifacts/r2/diagnostics/repaired_loss_audit.json")["summary"],
        "round6": load("artifacts/r2/diagnostics/operator6_loss_audit.json")["summary"],
    }
    labels = ["nll", "mse", "relative", "rank", "economic"]
    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar([i - width / 2 for i in x], [audits["repaired"].get(label, {}).get("mean_preclip_l2", 0) for label in labels], width, label="repaired")
    ax.bar([i + width / 2 for i in x], [audits["round6"].get(label, {}).get("mean_preclip_l2", 0) for label in labels], width, label="round6")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("pre-clip gradient L2")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "02_loss_gradient_audit.png", dpi=180)
    plt.close(fig)

    curves = [
        ("repaired R2", "artifacts/r2/backtests/repaired_r2_full/full_equity.parquet", "#17324d"),
        ("round6 joint", "artifacts/r2/backtests/operator6_repaired_holdout/full_equity.parquet", "#3b7d4f"),
        ("staged round6", "artifacts/r2/backtests/staged_round6_v8_holdout/full_equity.parquet", "#b53a46"),
        ("staged round7", "artifacts/r2/backtests/staged_round7_v1_holdout/full_equity.parquet", "#d47a2a"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, path, color in curves:
        frame = pd.read_parquet(ROOT / path)
        ax.plot(pd.to_datetime(frame.timestamp, utc=True), frame.equity, label=label, color=color)
    ax.set_ylabel("equity / USDT")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "03_multiwindow_holdout_equity.png", dpi=180)
    plt.close(fig)

    rolling_ledger_path = ROOT / "artifacts/r2/rolling/round10_weekly_causal_walk_v9/continuous_ledger.parquet"
    if rolling_ledger_path.exists():
        ledger = pd.read_parquet(rolling_ledger_path)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(pd.to_datetime(ledger.anchor_timestamp, utc=True), ledger.equity, color="#17324d", linewidth=1.6)
        ax.axhline(100000, color="gray", linewidth=0.8, linestyle="--")
        ax.set_ylabel("equity / USDT")
        ax.set_xlabel("decision date")
        fig.tight_layout()
        fig.savefig(FIG / "04_round10_weekly_rolling_equity.png", dpi=180)
        plt.close(fig)


def loss_table(payload: dict) -> str:
    rows = []
    for name in ("nll", "mse", "relative", "rank", "economic"):
        row = payload["summary"].get(name)
        if row:
            rows.append(f"| {name} | {row['mean_value']:.6f} | {row['mean_preclip_l2']:.6f} | {row['mean_postclip_l2']:.6f} |")
    return "\n".join(rows)


def window_table(results: dict, candidates: list[str]) -> str:
    rows = []
    for candidate in candidates:
        for window, result in results[candidate].items():
            cost = result["total_fee"] + result["total_spread"] + result["total_impact"]
            rows.append(
                f"| {candidate} | {window} | {result['intervals']} | {pct(result['total_return'])} | "
                f"{fig(result['sharpe'])} | {pct(result['max_drawdown'])} | {fig(result['average_turnover'])} | "
                f"{cost:.2f} | {result['total_funding']:.2f} |"
            )
    return "\n".join(rows)


def stage_seconds(run: str, stage: str) -> float:
    path = ROOT / "artifacts/r2/runs" / run
    prediction_start = (path / "prediction_initial_model.pt").stat().st_mtime
    economic_start = (path / "economic_finetune_initial_model.pt").stat().st_mtime
    finish = (path / "final_model.pt").stat().st_mtime
    return economic_start - prediction_start if stage == "prediction" else finish - economic_start


def main() -> None:
    figures()
    stats = load("artifacts/r2/processed/stats.json")
    baseline_meta = load("artifacts/r2/runs/repaired_r2_full/metadata.json")
    baseline_val = load("artifacts/r2/backtests/repaired_r2_full_validation/validation_metrics.json")["results"]["full"]
    baseline_hold = load("artifacts/r2/backtests/repaired_r2_full/holdout_metrics.json")["results"]["full"]
    round6_train = load("artifacts/r2/runs/staged_round6_v8/training.json")
    round6_val = load("artifacts/r2/backtests/staged_round6_v8_validation/validation_metrics.json")["results"]["full"]
    round6_hold = load("artifacts/r2/backtests/staged_round6_v8_holdout/holdout_metrics.json")["results"]["full"]
    round7_train = load("artifacts/r2/runs/staged_round7_v1/training.json")
    round7_hold = load("artifacts/r2/backtests/staged_round7_v1_holdout/holdout_metrics.json")["results"]["full"]
    round7_program = load("artifacts/r2/llm/program_round7_fallback.json")
    multi = load("artifacts/r2/diagnostics/multiwindow_selection.json")
    consistency = load("artifacts/r2/diagnostics/baseline_consistency_audit.json")
    round8_program = load("artifacts/r2/llm/program_round8_insession.json")
    round8_train = load("artifacts/r2/runs/round8_extended_v2/training.json")
    baseline_new_validation = load("artifacts/r2/backtests/repaired_r2_full_extended_validation/validation_metrics.json")["results"]["full"]
    baseline_new_stress = load("artifacts/r2/backtests/repaired_r2_full_extended_stress/holdout_metrics.json")["results"]["full"]
    baseline_old_validation = load("artifacts/r2/backtests/repaired_r2_full_validation_old_protocol_v2/validation_metrics.json")["results"]["full"]
    round8_validation = load("artifacts/r2/backtests/round8_extended_v2_validation/validation_metrics.json")["results"]["full"]
    round8_stress = load("artifacts/r2/backtests/round8_extended_v2_holdout/holdout_metrics.json")["results"]["full"]
    round9_train = load("artifacts/r2/runs/round9_dynamic_v2/training.json")
    round9_validation = load("artifacts/r2/backtests/round9_dynamic_v2_validation/validation_metrics.json")["results"]
    round9_stress = load("artifacts/r2/backtests/round9_dynamic_v2_holdout/holdout_metrics.json")["results"]
    round10_train = load("artifacts/r2/runs/round10_spo_v6/training.json")
    round10_validation = load("artifacts/r2/backtests/round10_spo_v6_validation_fixeddiag/validation_metrics.json")["results"]
    round10_stress = load("artifacts/r2/backtests/round10_spo_v6_holdout_fixeddiag/holdout_metrics.json")["results"]
    repaired_validation_lp = load("artifacts/r2/backtests/repaired_r2_full_extended_validation_lp/validation_lp_metrics.json")["metrics"]
    repaired_stress_lp = load("artifacts/r2/backtests/repaired_r2_full_extended_stress_lp/holdout_lp_metrics.json")["metrics"]
    round8_validation_lp = load("artifacts/r2/backtests/round8_extended_v2_validation_lp/validation_lp_metrics.json")["metrics"]
    round8_stress_lp = load("artifacts/r2/backtests/round8_extended_v2_holdout_lp/holdout_lp_metrics.json")["metrics"]
    round9_validation_lp = load("artifacts/r2/backtests/round9_dynamic_v2_validation_lp/validation_lp_metrics.json")["metrics"]
    round9_stress_lp = load("artifacts/r2/backtests/round9_dynamic_v2_holdout_lp/holdout_lp_metrics.json")["metrics"]
    round9_validation_lp_funding = load("artifacts/r2/backtests/round9_dynamic_v2_validation_lp_fundingpred/validation_lp_metrics.json")["metrics"]
    round9_stress_lp_funding = load("artifacts/r2/backtests/round9_dynamic_v2_holdout_lp_fundingpred/holdout_lp_metrics.json")["metrics"]
    round10_validation_unified_lp = load("artifacts/r2/backtests/round10_spo_v6_validation_unified_lp/validation_lp_metrics.json")["metrics"]
    round10_stress_unified_lp = load("artifacts/r2/backtests/round10_spo_v6_holdout_unified_lp/holdout_lp_metrics.json")["metrics"]
    rolling_validation = load("artifacts/r2/backtests/round10_rolling_2025h2_validation_fixeddiag/validation_metrics.json")["results"]["full"]
    rolling_stress = load("artifacts/r2/backtests/round10_rolling_2025h2_holdout_fixeddiag/holdout_metrics.json")["results"]["full"]
    rolling_validation_lp = load("artifacts/r2/backtests/round10_rolling_2025h2_validation_unified_lp/validation_lp_metrics.json")["metrics"]
    rolling_stress_lp = load("artifacts/r2/backtests/round10_rolling_2025h2_holdout_unified_lp/holdout_lp_metrics.json")["metrics"]
    spo_math = load("artifacts/r2/diagnostics/spo_math_audit.json")
    dynamic_audit = load("artifacts/r2/diagnostics/round9_dynamic_audit.json")
    rolling_walk = load("artifacts/r2/rolling/round10_weekly_causal_walk_v9/rolling_summary.json")
    round10_validation_economics = load("artifacts/r2/diagnostics/round10_v6_validation_economics_audit.json")
    round10_stress_economics = load("artifacts/r2/diagnostics/round10_v6_stress_economics_audit.json")
    repaired_audit = load("artifacts/r2/diagnostics/repaired_loss_audit.json")
    round6_audit = load("artifacts/r2/diagnostics/operator6_loss_audit.json")
    stage1 = [row for row in round6_train["history"] if row["stage"] == "prediction"]
    stage2 = [row for row in round6_train["history"] if row["stage"] == "economic_finetune"]
    updates = math.ceil(stats["train_anchors"] / 32)
    summary_rows = "\n".join(
        f"| {row['candidate']} | {row['windows']} | {pct(row['mean_total_return'])} | {pct(row['min_total_return'])} | {fig(row['mean_sharpe'])} | {fig(row['mean_turnover'])} |"
        for row in multi["summary"]
    )
    monthly_rows = "\n".join(
        f"| {month} | {pct(row['net'])} | {pct(row['price'])} | {pct(row['funding'])} | "
        f"{row['cost']:,.2f} | {fig(row['turnover'])} |"
        for month, row in rolling_walk["monthly"].items()
    )
    successful_updates = sum(bool(row["success"]) for row in rolling_walk["updates"])
    weekly_training_seconds = sum(float(row["training_wall_seconds"]) for row in rolling_walk["updates"])
    first_cutoff = rolling_walk["updates"][0]["cutoff"]
    last_cutoff = rolling_walk["updates"][-1]["cutoff"]
    sections = [
        "# FinGOT：动态 Operator Transformer 与 Rolling Walk-forward 报告",
        "",
        "## 结论",
        "",
        f"本轮保持主线不变：LLM 自主构造离散—连续联合算子 → Operator Tokenization → 动态迭代 Operator Transformer → 多期限金融预测 → 组合优化与真实成本回测。技术研发主体是 Round10 v6；主要 rolling 口径为 weekly warm-start 更新，2026-07-01 至 2026-12-08 连续净收益 {pct(rolling_walk['total_return'])}，Sharpe {fig(rolling_walk['sharpe'])}，最大回撤 {pct(rolling_walk['max_drawdown'])}，23/23 次更新成功，LP solved {pct(rolling_walk['lp_solved_fraction'])}。",
        "",
        f"Repaired R2 仍是保留的历史正结果：{baseline_meta['architecture']['parameters']:,} 参数；validation 净收益 {pct(baseline_val['total_return'])}、Sharpe {fig(baseline_val['sharpe'])}；development holdout 净收益 {pct(baseline_hold['total_return'])}、Sharpe {fig(baseline_hold['sharpe'])}。它不再作为 rolling 学习系统的主要验收口径。",
        "",
        f"权重一致性审计确认 run best、metadata 和 final_repaired 的 SHA-256 均为 {consistency['weights']['run_model_sha256']}。旧口径 holdout 重放仍为 {pct(baseline_hold['total_return'])} / Sharpe {fig(baseline_hold['sharpe'])}；最新 validation {pct(baseline_val['total_return'])} 是当前 processed/RVQ 工件下的重评估，而非权重变化。R3 增量数据已接入扩展面板，2026-10 至 12 可作为回顾性 stress。",
        "",
        f"分阶段训练显著改善预测学习：round6 stage1 最后一个 Epoch 的 24h rank IC 为 {stage1[-1]['prediction_rank_ic']:.4f}，平均多期限 IC 为 {stage1[-1]['prediction_mean_rank_ic']:.4f}；stage2 最高 24h IC 为 {max(row['prediction_rank_ic'] for row in stage2):.4f}。但经济结果没有超过 baseline，因此不替换已冻结模型。",
        "",
        f"round8 in-session LLM 程序进一步把 relation/node 扩展到 {round8_program['contract']['relation_shape'][3]} 通道和 {round8_program['program']['parameter_count']} 参数，使用 code-conditioned state matrix 与跨资产 bilinear contraction。round8 v2 在 Jul–Sep validation 取得 {pct(round8_validation['total_return'])} / Sharpe {fig(round8_validation['sharpe'])}，Oct–Dec stress 为 {pct(round8_stress['total_return'])} / Sharpe {fig(round8_stress['sharpe'])}；按多窗口规则仍保留 repaired R2 为最终模型。",
        "",
        f"随后实现的第三类内部动态迭代机制将同一 Round8 联合算子、Operator Tokenization 和 Operator Transformer 执行两轮：`O^k=Operator(c,x,s^k)`，`H^(k+1)=Transformer(T^k)`，`s^(k+1)=StateUpdate(s^k,H^(k+1))`。round9 validation {pct(round9_validation['full']['total_return'])} / Sharpe {fig(round9_validation['full']['sharpe'])}，stress {pct(round9_stress['full']['total_return'])} / Sharpe {fig(round9_stress['full']['sharpe'])}。审计发现 round2 relation RMS 变化 {dynamic_audit['round_output_changes']['relation_output_change_fraction']:.4%}，state-update 梯度存在但较小。修正因果漂移与强制平仓后重新训练的 round10 v6，固定分组 validation/stress 为 {pct(round10_validation['full']['total_return'])} / {fig(round10_validation['full']['sharpe'])} 与 {pct(round10_stress['full']['total_return'])} / {fig(round10_stress['full']['sharpe'])}；统一 LP 主口径为 {pct(round10_validation_unified_lp['total_return'])} / {fig(round10_validation_unified_lp['sharpe'])} 与 {pct(round10_stress_unified_lp['total_return'])} / {fig(round10_stress_unified_lp['sharpe'])}。",
        "",
        "![Training curves](r2_figures/01_training_validation_curves.png)",
        "",
        "## 0A. validation 口径一致性",
        "",
        f"旧 training/frozen economic 分数使用 `_economic_score`，最佳 Epoch 1 为 {fig(consistency['validation_metric_definitions']['old_training_economic_score']['sharpe'])} Sharpe、{consistency['validation_metric_definitions']['old_training_economic_score']['mean_net_bp']:.4f} bp/day；它使用全部有效资产的 20%/20% 分组、无换手 buffer 和 panel cumulative funding。最新 `r2_backtest.py` 使用 top-30 liquidity、3% turnover buffer 和资金费事件/标记价。用 frozen tokenizer/stats 重放的旧协议 validation 为 {pct(baseline_old_validation['total_return'])} / Sharpe {fig(baseline_old_validation['sharpe'])}；当前 processed/RVQ 重评估为 {pct(baseline_val['total_return'])} / Sharpe {fig(baseline_val['sharpe'])}。权重 SHA-256 全部一致，因此差异来自 Tokenizer/统计工件和回测口径，不是模型权重变化。",
        "",
        "## 1. 损失与梯度审计",
        "",
        "预测损失使用训练期 target_scale 归一化；economic 使用 24 小时 open-to-open 收益、同 entry/exit 资金费差和真实换手成本，并除以 0.01 进入百分比量级。审计脚本逐损失 backward，记录裁剪前后全局 L2。",
        "",
        "repaired R2 最佳权重：",
        "",
        "| 损失 | 平均数值 | 裁剪前 L2 | 裁剪后 L2 |",
        "|---|---:|---:|---:|",
        loss_table(repaired_audit),
        "",
        "round6 最佳权重：",
        "",
        "| 损失 | 平均数值 | 裁剪前 L2 | 裁剪后 L2 |",
        "|---|---:|---:|---:|",
        loss_table(round6_audit),
        "",
        "NLL 与 economic 是主要梯度源；旧 rank 阈值 0.10 使排序梯度太小。分阶段实现把 rank threshold 降到 0.05，第一阶段关闭 economic，第二阶段以更低学习率联合微调，并把 economic 组合限制到每日流动性前 30 资产。",
        "",
        "![Loss gradients](r2_figures/02_loss_gradient_audit.png)",
        "",
        "## 2. 分阶段训练",
        "",
        f"高密度预测流作用于 {stats['train_anchors']:,} 行；日频经济流作用于 516 行，两阶段共同更新同一模型参数。stage1/2 学习率 0.00025/0.00008；最大 Epoch 16/16；patience 6/5；预测损失权重 NLL/MSE/relative/rank 为 0.02/0.15/0.30/0.50 与 0.02/0.10/0.20/0.50；stage2 economic 权重 0.25。",
        "",
        f"round6 实际耗时约 {stage_seconds('staged_round6_v8','prediction'):.1f} 秒 + {stage_seconds('staged_round6_v8','economic'):.1f} 秒，更新 {16*updates:,} + {16*updates:,} 次；stage2 最佳 Epoch {round6_train['best_epoch']}。round7 实际耗时约 {stage_seconds('staged_round7_v1','prediction'):.1f} 秒 + {stage_seconds('staged_round7_v1','economic'):.1f} 秒，更新 {16*updates:,} + {(round7_train['epochs_ran']-16)*updates:,} 次。所有 initial、stage best、final 和逐 Epoch checkpoint 已保存。",
        "",
        "## 3. round6 经济结果",
        "",
        "| window | 净收益 | Sharpe | 回撤 | 换手 | 成本合计 USDT | funding USDT |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| validation | {pct(round6_val['total_return'])} | {fig(round6_val['sharpe'])} | {pct(round6_val['max_drawdown'])} | {fig(round6_val['average_turnover'])} | {round6_val['total_fee'] + round6_val['total_spread'] + round6_val['total_impact']:.2f} | {round6_val['total_funding']:.2f} |",
        f"| holdout | {pct(round6_hold['total_return'])} | {fig(round6_hold['sharpe'])} | {pct(round6_hold['max_drawdown'])} | {fig(round6_hold['average_turnover'])} | {round6_hold['total_fee'] + round6_hold['total_spread'] + round6_hold['total_impact']:.2f} | {round6_hold['total_funding']:.2f} |",
        "",
        "rank IC 提升没有转化为正经济收益；stage2 validation 平均换手约 1.04，economic loss 在训练集转负但外部窗口恶化，属于经济目标过拟合信号。",
        "",
        "## 4. round7 联合算子",
        "",
        "round7 实际 LLM API 调用返回 401 Unauthorized。为继续审计，生成明确标注的 deterministic fallback，而非伪造成 LLM 程序：[program_round7_fallback.json](../artifacts/r2/llm/program_round7_fallback.json)。",
        "",
        f"fallback 保留 round6 funding prior，扩展 relation/node 至 {round7_program['contract']['relation_shape'][3]} 通道、{round7_program['program']['parameter_count']} 参数，使用六个 code 通道和有界外积摘要：code_matrix = src_code.unsqueeze(3) * dst_code.unsqueeze(2)，outer = code_matrix.mean(3).mean(2)。安全编译状态为 {round7_program['contract']['status']}。其 holdout 净收益 {pct(round7_hold['total_return'])}、Sharpe {fig(round7_hold['sharpe'])}，按预设规则拒绝。",
        "",
        "## 4A. R3 增量数据接入与 round8 in-session LLM 算子",
        "",
        "外部 provider 仍然返回 `INVALID_API_KEY`（HTTP 401）。因此 round8 使用本轮可用的 Codex in-session LLM 构造，并在 provenance 中明确 `constructor=Codex in-session LLM construction`、`deterministic_fallback=false`；这不是 round7 deterministic fallback，也不是伪外部 API 结果。",
        "",
        f"round8 契约：{round8_program['contract']['status']}，relation shape {round8_program['contract']['relation_shape']}，node shape {round8_program['contract']['node_shape']}，可学习参数 {round8_program['program']['parameter_count']:,}。数学结构为：\n\n```text\nU(c)=cU_c\nA(c)=W_A+W_U U(c)\nh=A(c)x\nB(h_s,h_d)=W_2(h_s \\odot h_d)\nr=tanh(B+code_path+market_path+edge_path)\n```\n\n这不是对外积取均值：`h_s` 与 `h_d` 的逐元素乘积是跨源/目标资产的 12 维 Hadamard 乘积，再经 `W_2` 完整收缩；离散 code 先条件化连续状态矩阵 `A(c)`。资金费 prior 只作为可学习尾部分量，不固定为永久方向。",
        "",
        "R3 增量面板已复用 `data/okx_r3_increment`，不重复下载。扩展 processed 覆盖 2024-11-01 至 2026-12-08；训练 7,891 个每 2 小时锚点，其中 607 个 23:55 日频经济行；Jul–Sep validation 92 天；Oct–Dec 回顾 stress 67 个成熟 24h 区间。历史 1m mark 与 R3 5m mark 已对齐，stress 的 `funding_trade_close_fallback_events=0`。",
        "",
        f"round8 v2 分阶段训练：stage1 7 Epoch（IC 选择早停），stage2 最佳 Epoch {round8_train['best_epoch']}，总 {round8_train['epochs_ran']} Epoch；更新次数约 {(7+round8_train['epochs_ran']-7)*math.ceil(7891/32):,} 次。完整 initial/stage best/final/epoch checkpoints 已保存。",
        "",
        f"round8 v2 真实成本回测：validation 净收益 {pct(round8_validation['total_return'])}、Sharpe {fig(round8_validation['sharpe'])}、回撤 {pct(round8_validation['max_drawdown'])}、换手 {fig(round8_validation['average_turnover'])}；Oct–Dec stress 净收益 {pct(round8_stress['total_return'])}、Sharpe {fig(round8_stress['sharpe'])}、回撤 {pct(round8_stress['max_drawdown'])}、换手 {fig(round8_stress['average_turnover'])}。同窗口 repaired R2 为 validation {pct(baseline_new_validation['total_return'])} / Sharpe {fig(baseline_new_validation['sharpe'])}，stress {pct(baseline_new_stress['total_return'])} / Sharpe {fig(baseline_new_stress['sharpe'])}。",
        "",
        "预测质量审计显示 round8 stress 前30流动性 daily RankIC **+0.0510 / ICIR 0.2046**，高于 repaired R2 的 +0.0201 / 0.0927；但两端绝对收益均负，full 净收益被资金费和 prior 拖累。因此按固定规则不替换 repaired R2。",
        "",
        "## 4B. 内部动态迭代、SPO+ 与组合优化",
        "",
        "当前 repaired R2 只有 k=1；round9 实现真正的第三类机制。每轮用 `operator_state=state_norm+W_s s^k` 重新计算关系/节点算子与 Operator Token；同一两层 Transformer 生成 `H^k`；`s^(k+1)=tanh(s^k+MLP([s^k,H^k,O^k,edge_summary]))`。历史行情只进入初始 `x`，内部状态不引入未来数据。round9 使用同一 Round8 程序和同一数据面板，只启用 `dynamic_iterations=2`，从而隔离动态机制贡献。",
        "",
        f"round9 训练 stage1 7 Epoch、stage2 最佳第 {round9_train['best_epoch']} Epoch；validation full/prior-only/got-only 净收益分别为 {pct(round9_validation['full']['total_return'])} / {pct(round9_validation['prior_only']['total_return'])} / {pct(round9_validation['got_only']['total_return'])}；stress 分别为 {pct(round9_stress['full']['total_return'])} / {pct(round9_stress['prior_only']['total_return'])} / {pct(round9_stress['got_only']['total_return'])}。这确认 funding prior 仍是收益的主要来源，而 stress 中 Transformer residual 有改善作用但不能完全抵消 prior 的方向损失。",
        "",
        f"动态执行审计确认每轮重算：round1/round2 relation RMS 为 {dynamic_audit['mean_iteration_diagnostics']['relation_rms']['0']:.6f} / {dynamic_audit['mean_iteration_diagnostics']['relation_rms']['1']:.6f}，round2 相对变化 {dynamic_audit['round_output_changes']['relation_output_change_fraction']:.4%}；relation-token RMS 变化 {dynamic_audit['round_output_changes']['relation_token_rms_change']:.8f}。state saturation 为 0，没有 tanh 饱和。backward gradient L2：relation round1/2 {dynamic_audit['backward_gradient_l2_by_module_and_round']['relation']['0']:.3e} / {dynamic_audit['backward_gradient_l2_by_module_and_round']['relation']['1']:.3e}，node operator {dynamic_audit['backward_gradient_l2_by_module_and_round']['node_operator']['0']:.3e} / {dynamic_audit['backward_gradient_l2_by_module_and_round']['node_operator']['1']:.3e}，state update {dynamic_audit['backward_gradient_l2_by_module_and_round']['state_update']['0']:.3e}。因此机制真实存在，但全局 hidden 对下一轮数学运算的反馈过弱。",
        "",
        "成本感知 LP 决策模型使用 `max E[w(r_price-r_funding)]-12bp*sum|w-w_drift|`，线性化 turnover 和 gross，约束 net=0、gross≤100%、单资产≤10%、换手≤75%。`w_drift` 现在只用上一期已到期 24h 收益更新；资产移出 top-30 时进入 LP 变量并强制 `w=0`，其强制平仓进入换手成本。若最小强制换手超过上限，LP 会如实报告 infeasible，不会静默沿用旧仓位。",
        "",
        "round9/round10 已新增 `funding_prediction` 头，目标为未来持仓资金费成本；SPO 的 `c_hat` 使用 `predicted_price-predicted_funding`。但 learned-funding LP 在 validation 明显变差，说明当前 funding head 还不能替代因果历史资金费代理。回测实际资金费仍全部使用真实事件/标记价。",
        "",
        f"SPO+ 使用同一 LP 作为 oracle：`z=(w,u)`，`c_true` 为真实价格收益减未来资金费，shifted cost 严格为 `2c_hat-c_true`。autograd 次梯度是 `2(z_true-z_shifted)`，直接更新 mean/funding 预测头、Transformer、Operator Tokenization、state update 和 round8 算子连续参数；`logvar` 不进入线性 LP 目标，只由 NLL 训练。数学审计确认 true/shifted oracle 最优，tiny finite difference 为零，这是 LP 分段常数解的正确表现；epsilon=0.1 跨 region 后 finite difference 改变，因此 autograd 是次梯度。round10 v6 保留预测损失并设置 `spo_weight=20`；真实固定分组回测为 validation {pct(round10_validation['full']['total_return'])} / Sharpe {fig(round10_validation['full']['sharpe'])}，stress {pct(round10_stress['full']['total_return'])} / Sharpe {fig(round10_stress['full']['sharpe'])}。统一 LP 主口径为 validation {pct(round10_validation_unified_lp['total_return'])} / Sharpe {fig(round10_validation_unified_lp['sharpe'])}，stress {pct(round10_stress_unified_lp['total_return'])} / Sharpe {fig(round10_stress_unified_lp['sharpe'])}。",
        "",
        "冻结预测 LP 对比：",
        "",
        "| candidate/window | 固定分组净收益 | LP 净收益 | 固定 Sharpe | LP Sharpe | 固定换手 | LP 换手 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| repaired validation | {pct(baseline_new_validation['total_return'])} | {pct(repaired_validation_lp['total_return'])} | {fig(baseline_new_validation['sharpe'])} | {fig(repaired_validation_lp['sharpe'])} | {fig(baseline_new_validation['average_turnover'])} | {fig(repaired_validation_lp['average_turnover'])} |",
        f"| repaired stress | {pct(baseline_new_stress['total_return'])} | {pct(repaired_stress_lp['total_return'])} | {fig(baseline_new_stress['sharpe'])} | {fig(repaired_stress_lp['sharpe'])} | {fig(baseline_new_stress['average_turnover'])} | {fig(repaired_stress_lp['average_turnover'])} |",
        f"| round8 validation | {pct(round8_validation['total_return'])} | {pct(round8_validation_lp['total_return'])} | {fig(round8_validation['sharpe'])} | {fig(round8_validation_lp['sharpe'])} | {fig(round8_validation['average_turnover'])} | {fig(round8_validation_lp['average_turnover'])} |",
        f"| round8 stress | {pct(round8_stress['total_return'])} | {pct(round8_stress_lp['total_return'])} | {fig(round8_stress['sharpe'])} | {fig(round8_stress_lp['sharpe'])} | {fig(round8_stress['average_turnover'])} | {fig(round8_stress_lp['average_turnover'])} |",
        f"| round9 validation | {pct(round9_validation['full']['total_return'])} | {pct(round9_validation_lp['total_return'])} | {fig(round9_validation['full']['sharpe'])} | {fig(round9_validation_lp['sharpe'])} | {fig(round9_validation['full']['average_turnover'])} | {fig(round9_validation_lp['average_turnover'])} |",
        f"| round9 stress | {pct(round9_stress['full']['total_return'])} | {pct(round9_stress_lp['total_return'])} | {fig(round9_stress['full']['sharpe'])} | {fig(round9_stress_lp['sharpe'])} | {fig(round9_stress['full']['average_turnover'])} | {fig(round9_stress_lp['average_turnover'])} |",
        "",
        "round10 v6 统一 LP 的校准与 regret：",
        "",
        "| window | q1 实际bp | q3 实际bp | q5 实际bp | q5 bias bp | LP 预测目标bp | LP 实现bp | mean regret bp | oracle 实现bp/day |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| validation | {round10_validation_economics['net_calibration']['q1']['mean_actual_bp']:.2f} | {round10_validation_economics['net_calibration']['q3']['mean_actual_bp']:.2f} | {round10_validation_economics['net_calibration']['q5']['mean_actual_bp']:.2f} | {round10_validation_economics['net_calibration']['q5']['bias_bp']:.2f} | {round10_validation_economics['predicted_lp']['mean_predicted_objective_bp']:.2f} | {round10_validation_economics['predicted_lp']['mean_realized_objective_bp']:.2f} | {round10_validation_economics['predicted_lp']['mean_decision_regret_bp']:.2f} | {round10_validation_economics['true_oracle_upper_bound']['mean_realized_objective_bp']:.2f} |",
        f"| stress | {round10_stress_economics['net_calibration']['q1']['mean_actual_bp']:.2f} | {round10_stress_economics['net_calibration']['q3']['mean_actual_bp']:.2f} | {round10_stress_economics['net_calibration']['q5']['mean_actual_bp']:.2f} | {round10_stress_economics['net_calibration']['q5']['bias_bp']:.2f} | {round10_stress_economics['predicted_lp']['mean_predicted_objective_bp']:.2f} | {round10_stress_economics['predicted_lp']['mean_realized_objective_bp']:.2f} | {round10_stress_economics['predicted_lp']['mean_decision_regret_bp']:.2f} | {round10_stress_economics['true_oracle_upper_bound']['mean_realized_objective_bp']:.2f} |",
        "",
        f"结论：oracle 经济空间充足（validation {round10_validation_economics['true_oracle_upper_bound']['mean_realized_objective_bp']:.2f} bp/day，stress {round10_stress_economics['true_oracle_upper_bound']['mean_realized_objective_bp']:.2f} bp/day），但 round10 v6 平均 decision regret 分别为 {round10_validation_economics['predicted_lp']['mean_decision_regret_bp']:.2f} 和 {round10_stress_economics['predicted_lp']['mean_decision_regret_bp']:.2f} bp。stress q5 的预测偏高达 {round10_stress_economics['net_calibration']['q5']['bias_bp']:.2f} bp，因此主要瓶颈是净收益校准与 stress 机制变化，而不是 oracle 空间不足。",
        "",
        "## 5. 多窗口经济选择",
        "",
        "R3 增量数据已接入，扩展面板覆盖 2024-11-01 至 2026-12-08。Jul–Sep 是滚动 validation，Oct–Dec 是已观察阶段的回顾性 stress；后者不重新称为独立盲测。",
        "",
        "已额外加入一个前滚动窗口：train 2024-11–2025-09、validation 2025-10–12、stress 2026-01–03。该窗口的 tokenizer、归一化、RVQ、模型权重和 LP 配置独立重建。结果明显为负，因此不允许根据当前 2026 stress 表现向前选择模型；也确认 round10 当前结构在较早市场阶段泛化不足。",
        "",
        "| candidate | window | intervals | 净收益 | Sharpe | 回撤 | 换手 | 成本合计 | funding |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        window_table(multi["results"], ["repaired_r2_full", "round6_joint", "staged_round6_v8", "staged_round7_v1"]),
        f"| repaired_r2_full/extended | validation | {baseline_new_validation['intervals']} | {pct(baseline_new_validation['total_return'])} | {fig(baseline_new_validation['sharpe'])} | {pct(baseline_new_validation['max_drawdown'])} | {fig(baseline_new_validation['average_turnover'])} | {baseline_new_validation['total_fee'] + baseline_new_validation['total_spread'] + baseline_new_validation['total_impact']:.2f} | {baseline_new_validation['total_funding']:.2f} |",
        f"| repaired_r2_full/extended | stress | {baseline_new_stress['intervals']} | {pct(baseline_new_stress['total_return'])} | {fig(baseline_new_stress['sharpe'])} | {pct(baseline_new_stress['max_drawdown'])} | {fig(baseline_new_stress['average_turnover'])} | {baseline_new_stress['total_fee'] + baseline_new_stress['total_spread'] + baseline_new_stress['total_impact']:.2f} | {baseline_new_stress['total_funding']:.2f} |",
        f"| round8_extended_v2 | validation | {round8_validation['intervals']} | {pct(round8_validation['total_return'])} | {fig(round8_validation['sharpe'])} | {pct(round8_validation['max_drawdown'])} | {fig(round8_validation['average_turnover'])} | {round8_validation['total_fee'] + round8_validation['total_spread'] + round8_validation['total_impact']:.2f} | {round8_validation['total_funding']:.2f} |",
        f"| round8_extended_v2 | stress | {round8_stress['intervals']} | {pct(round8_stress['total_return'])} | {fig(round8_stress['sharpe'])} | {pct(round8_stress['max_drawdown'])} | {fig(round8_stress['average_turnover'])} | {round8_stress['total_fee'] + round8_stress['total_spread'] + round8_stress['total_impact']:.2f} | {round8_stress['total_funding']:.2f} |",
        f"| round9_dynamic_v2 | validation | {round9_validation['full']['intervals']} | {pct(round9_validation['full']['total_return'])} | {fig(round9_validation['full']['sharpe'])} | {pct(round9_validation['full']['max_drawdown'])} | {fig(round9_validation['full']['average_turnover'])} | {round9_validation['full']['total_fee'] + round9_validation['full']['total_spread'] + round9_validation['full']['total_impact']:.2f} | {round9_validation['full']['total_funding']:.2f} |",
        f"| round9_dynamic_v2 | stress | {round9_stress['full']['intervals']} | {pct(round9_stress['full']['total_return'])} | {fig(round9_stress['full']['sharpe'])} | {pct(round9_stress['full']['max_drawdown'])} | {fig(round9_stress['full']['average_turnover'])} | {round9_stress['full']['total_fee'] + round9_stress['full']['total_spread'] + round9_stress['full']['total_impact']:.2f} | {round9_stress['full']['total_funding']:.2f} |",
        f"| round10_spo_v6/fixeddiag | validation | {round10_validation['full']['intervals']} | {pct(round10_validation['full']['total_return'])} | {fig(round10_validation['full']['sharpe'])} | {pct(round10_validation['full']['max_drawdown'])} | {fig(round10_validation['full']['average_turnover'])} | {round10_validation['full']['total_fee'] + round10_validation['full']['total_spread'] + round10_validation['full']['total_impact']:.2f} | {round10_validation['full']['total_funding']:.2f} |",
        f"| round10_spo_v6/fixeddiag | stress | {round10_stress['full']['intervals']} | {pct(round10_stress['full']['total_return'])} | {fig(round10_stress['full']['sharpe'])} | {pct(round10_stress['full']['max_drawdown'])} | {fig(round10_stress['full']['average_turnover'])} | {round10_stress['full']['total_fee'] + round10_stress['full']['total_spread'] + round10_stress['full']['total_impact']:.2f} | {round10_stress['full']['total_funding']:.2f} |",
        f"| round10_spo_v6/unifiedLP | validation | {round10_validation_unified_lp['intervals']} | {pct(round10_validation_unified_lp['total_return'])} | {fig(round10_validation_unified_lp['sharpe'])} | {pct(round10_validation_unified_lp['max_drawdown'])} | {fig(round10_validation_unified_lp['average_turnover'])} | {round10_validation_unified_lp['total_fee'] + round10_validation_unified_lp['total_spread'] + round10_validation_unified_lp['total_impact']:.2f} | {round10_validation_unified_lp['total_funding']:.2f} |",
        f"| round10_spo_v6/unifiedLP | stress | {round10_stress_unified_lp['intervals']} | {pct(round10_stress_unified_lp['total_return'])} | {fig(round10_stress_unified_lp['sharpe'])} | {pct(round10_stress_unified_lp['max_drawdown'])} | {fig(round10_stress_unified_lp['average_turnover'])} | {round10_stress_unified_lp['total_fee'] + round10_stress_unified_lp['total_spread'] + round10_stress_unified_lp['total_impact']:.2f} | {round10_stress_unified_lp['total_funding']:.2f} |",
        f"| round10/rolling2025H2/fixeddiag | validation | {rolling_validation['intervals']} | {pct(rolling_validation['total_return'])} | {fig(rolling_validation['sharpe'])} | {pct(rolling_validation['max_drawdown'])} | {fig(rolling_validation['average_turnover'])} | {rolling_validation['total_fee'] + rolling_validation['total_spread'] + rolling_validation['total_impact']:.2f} | {rolling_validation['total_funding']:.2f} |",
        f"| round10/rolling2025H2/fixeddiag | stress | {rolling_stress['intervals']} | {pct(rolling_stress['total_return'])} | {fig(rolling_stress['sharpe'])} | {pct(rolling_stress['max_drawdown'])} | {fig(rolling_stress['average_turnover'])} | {rolling_stress['total_fee'] + rolling_stress['total_spread'] + rolling_stress['total_impact']:.2f} | {rolling_stress['total_funding']:.2f} |",
        f"| round10/rolling2025H2/unifiedLP | validation | {rolling_validation_lp['intervals']} | {pct(rolling_validation_lp['total_return'])} | {fig(rolling_validation_lp['sharpe'])} | {pct(rolling_validation_lp['max_drawdown'])} | {fig(rolling_validation_lp['average_turnover'])} | {rolling_validation_lp['total_fee'] + rolling_validation_lp['total_spread'] + rolling_validation_lp['total_impact']:.2f} | {rolling_validation_lp['total_funding']:.2f} |",
        f"| round10/rolling2025H2/unifiedLP | stress | {rolling_stress_lp['intervals']} | {pct(rolling_stress_lp['total_return'])} | {fig(rolling_stress_lp['sharpe'])} | {pct(rolling_stress_lp['max_drawdown'])} | {fig(rolling_stress_lp['average_turnover'])} | {rolling_stress_lp['total_fee'] + rolling_stress_lp['total_spread'] + rolling_stress_lp['total_impact']:.2f} | {rolling_stress_lp['total_funding']:.2f} |",
        "",
        "多窗口汇总：",
        "",
        "| candidate | 窗口 | 平均净收益 | 最差净收益 | 平均 Sharpe | 平均换手 |",
        "|---|---:|---:|---:|---:|---:|",
        summary_rows,
        "",
        "![Holdout equity](r2_figures/03_multiwindow_holdout_equity.png)",
        "",
        "## 5A. 真正 Rolling Walk-forward",
        "",
        "主要经济口径改为连续账户 weekly rolling：初始 cutoff 为 2026-06-30，初始模型使用 4,649 个高密度锚点和 58 个因果验证锚点，训练 147.9 秒。此后 2026-07-03 至 2026-12-08 每周五更新；每个 cutoff 只使用锚点时间早于 cutoff 且最长 72h 标签已经成熟的样本，训练窗口约 365 天。RVQ 和 normalization 冻结在初始 cutoff，连续参数用上一期模型 warm-start；stage1 保留全部高密度样本，stage2 只使用 23 点日频决策流。",
        "",
        f"v9 共有 {len(rolling_walk['updates'])} 个 weekly 更新，成功 {successful_updates} 个；第一个 cutoff {first_cutoff[:10]}，最后一个 cutoff {last_cutoff[:10]}。更新训练总耗时 {weekly_training_seconds:.1f} 秒，加初始模型合计 {weekly_training_seconds + 147.862215:.1f} 秒。逐期 initial/stage best/final/checkpoint、training history、gradient history 和 rolling metadata 均已保存。",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 账本行数 | {rolling_walk['ledger_rows']} |",
        f"| 最终权益 | {rolling_walk['final_equity']:,.2f} |",
        f"| 连续累计净收益 | {pct(rolling_walk['total_return'])} |",
        f"| Sharpe | {fig(rolling_walk['sharpe'])} |",
        f"| 最大回撤 | {pct(rolling_walk['max_drawdown'])} |",
        f"| 30日滚动 Sharpe 均值/最小/最大 | {fig(rolling_walk['rolling_30d_sharpe_mean'])} / {fig(rolling_walk['rolling_30d_sharpe_min'])} / {fig(rolling_walk['rolling_30d_sharpe_max'])} |",
        f"| 平均换手 | {fig(rolling_walk['average_turnover'])} |",
        f"| 交易覆盖率 | {pct(rolling_walk['trade_coverage'])} |",
        f"| LP solved | {pct(rolling_walk['lp_solved_fraction'])} |",
        f"| funding 合计 | {rolling_walk['total_funding']:,.2f} USDT |",
        f"| fee/spread/impact 合计 | {rolling_walk['total_fee']:.2f} / {rolling_walk['total_spread']:.2f} / {rolling_walk['total_impact']:.2f} USDT |",
        "",
        "月度分解：",
        "",
        "| 月份 | 净收益 | 价格收益简单和 | funding收益简单和 | 成本合计 USDT | 平均换手 |",
        "|---|---:|---:|---:|---:|---:|",
        monthly_rows,
        "",
        "![Round10 weekly rolling equity](r2_figures/04_round10_weekly_rolling_equity.png)",
        "",
        f"逐期更新账本中的 `update_cutoff` 与 `update_success` 保留每个决策使用的模型版本；训练/评价统一使用 LP，而不是固定前后 20% 分组。这里仍是 2026-07 至 12 的回顾性研发评价，不称为独立盲测。",
        "",
        "## 6. 技术主体与最终配置",
        "",
        "历史候选选择规则仍然保留：候选必须通过安全编译、真实 economic 行参与和核心模块参数更新。Repaired R2 是历史盈利冻结结果；round6 joint、staged round6、round6 stage1-only、staged round7、round8 v1/v2、round9 dynamic、round10 SPO+ v2/v6 的固定窗口结果按当时规则拒绝。本轮按用户要求不再把研发整体退回 Repaired R2，而是以 Round10 v6 统一 LP 架构作为 rolling learning 主体，配置为 [configs/r2_round10_spo.yaml](../configs/r2_round10_spo.yaml)。",
        "",
        "该配置保留 operator_dim 16、hidden 96、两层全局交互、4 heads、dynamic_iterations 2、funding prediction 和 SPO+；模型参数量与 Round10 v6 一致。Repaired R2 的 accepted 配置仍保存为 [configs/r2.yaml](../configs/r2.yaml)，分阶段复现配置保存为 [configs/r2_staged.yaml](../configs/r2_staged.yaml)。",
        "",
        "## 7. 工件与命令",
        "",
        "- baseline 训练：[repaired_r2_full](../artifacts/r2/runs/repaired_r2_full)",
        "- baseline 冻结：[final_repaired](../artifacts/r2/final_repaired)",
        "- staged round6：[staged_round6_v8](../artifacts/r2/runs/staged_round6_v8)",
        "- staged round7：[staged_round7_v1](../artifacts/r2/runs/staged_round7_v1)",
        "- round8 in-session LLM 算子：[program_round8_insession.json](../artifacts/r2/llm/program_round8_insession.json)",
        "- round8 训练：[round8_extended_v2](../artifacts/r2/runs/round8_extended_v2)",
        "- round8 validation：[round8_extended_v2_validation](../artifacts/r2/backtests/round8_extended_v2_validation)",
        "- round8 stress：[round8_extended_v2_holdout](../artifacts/r2/backtests/round8_extended_v2_holdout)",
        "- round9 训练：[round9_dynamic_v2](../artifacts/r2/runs/round9_dynamic_v2)",
        "- round9 回测：[validation](../artifacts/r2/backtests/round9_dynamic_v2_validation)、[stress](../artifacts/r2/backtests/round9_dynamic_v2_holdout)",
        "- round10 训练：[round10_spo_v6](../artifacts/r2/runs/round10_spo_v6)",
        "- round10 固定分组诊断：[validation](../artifacts/r2/backtests/round10_spo_v6_validation_fixeddiag)、[stress](../artifacts/r2/backtests/round10_spo_v6_holdout_fixeddiag)",
        "- round10 统一 LP 主评价：[validation](../artifacts/r2/backtests/round10_spo_v6_validation_unified_lp)、[stress](../artifacts/r2/backtests/round10_spo_v6_holdout_unified_lp)",
        "- 真正 weekly rolling：[rolling summary](../artifacts/r2/rolling/round10_weekly_causal_walk_v9/rolling_summary.json)、[continuous ledger](../artifacts/r2/rolling/round10_weekly_causal_walk_v9/continuous_ledger.parquet)",
        "- rolling 初始模型与更新：[initial model](../artifacts/r2/rolling/round10_weekly_causal_v16/initial_model)、[v9 updates](../artifacts/r2/rolling/round10_weekly_causal_walk_v9)",
        "- 前滚动窗口：[round10_rolling_2025h2](../artifacts/r2/runs/round10_rolling_2025h2)",
        "- SPO+ 数学审计：[spo_math_audit.json](../artifacts/r2/diagnostics/spo_math_audit.json)",
        "- 动态迭代审计：[round9_dynamic_audit.json](../artifacts/r2/diagnostics/round9_dynamic_audit.json)",
        "- 校准/regret/oracle：[validation](../artifacts/r2/diagnostics/round10_v6_validation_economics_audit.json)、[stress](../artifacts/r2/diagnostics/round10_v6_stress_economics_audit.json)",
        "- LP 决策层：[repaired](../artifacts/r2/backtests/repaired_r2_full_extended_validation_lp)、[round8](../artifacts/r2/backtests/round8_extended_v2_holdout_lp)、[round9](../artifacts/r2/backtests/round9_dynamic_v2_holdout_lp)",
        "- 完整契约：[repaired](../artifacts/r2/contracts/repaired_r2_full_contract)、[round10](../artifacts/r2/contracts/round10_spo_v2_contract)",
        "- 权重一致性审计：[baseline_consistency_audit.json](../artifacts/r2/diagnostics/baseline_consistency_audit.json)",
        "- 多窗口结果：[multiwindow_selection.json](../artifacts/r2/diagnostics/multiwindow_selection.json)",
        "- 损失审计：[repaired](../artifacts/r2/diagnostics/repaired_loss_audit.json)、[round6](../artifacts/r2/diagnostics/operator6_loss_audit.json)",
        "",
        "```bash",
        "cd /mnt/d/codex_project/fingot",
        "export PYTHONPATH=src",
        "python3 scripts/r2_train.py --program artifacts/r2/llm/program_round4.json --run-name repaired_r2_full",
        "python3 scripts/r2_backtest.py --run artifacts/r2/runs/repaired_r2_full --split holdout --output artifacts/r2/backtests/repaired_r2_full",
        "python3 scripts/r2_train.py --config configs/r2_staged.yaml --program artifacts/r2/llm/program_round6.json --run-name staged_round6_v8",
        "python3 scripts/r2_loss_audit.py --run artifacts/r2/runs/repaired_r2_full --output artifacts/r2/diagnostics/repaired_loss_audit.json",
        "python3 scripts/r2_multiwindow_report.py",
        "python3 scripts/r10_rolling_walkforward.py --initial-run artifacts/r2/rolling/round10_weekly_causal_v16/initial_model --output artifacts/r2/rolling/round10_weekly_causal_walk_v9",
        "python3 scripts/generate_main_report_cn.py",
        "```",
        "",
        "## 8. 边界",
        "",
        "所有窗口均属回顾性研发评价；2026-07 至 12 的 rolling 结果同样不能重新称为独立盲测。固定模型 stress 只作为长期鲁棒性诊断。成本按每期 `previous_equity` 折算为 USDT，不使用零交易或降费制造收益。外部 provider key 仍无效；round8 使用 in-session LLM 构造并明确 provenance。下一步若恢复外部 provider key，应将 round8 的 bilinear/code-conditioned 构造反馈给真实 API 继续自主迭代。",
    ]
    (ROOT / "reports" / "MAIN_REPORT_CN.md").write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(ROOT / "reports" / "MAIN_REPORT_CN.md")


if __name__ == "__main__":
    main()
