from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .r3_eval import FastEconomicEvaluator
from .r3_model import R3JointOperatorTransformer
from .r3_operators import DiscreteContinuousOperator
from .r3_training import (
    R3DailyDataset,
    _actual_economics,
    _pairwise_rank_loss,
    _soft_weights,
    predict,
)
from .utils import load_config, read_json, seed_everything, utc_now, write_json


GROUP_PATTERNS = {
    "rvq_level1_embedding": lambda name: name.startswith("code_1."),
    "rvq_level2_embedding": lambda name: name.startswith("code_2."),
    "llm_operator_parameters": lambda name: name == "operator_params",
    "continuous_residual_projection": lambda name: name.startswith(
        "residual_projection."
    ),
    "operator_tokenizer": lambda name: name.startswith(
        "operator_token_encoder."
    ),
    "local_temporal_transformer": lambda name: (
        name.startswith("local_input.")
        or name.startswith("local_transformer.")
    ),
    "operator_attention_bias": lambda name: ".attention.op_bias." in name,
    "operator_attention_value": lambda name: ".attention.op_value." in name,
    "global_transformer_other": lambda name: (
        name.startswith("global_transformer.")
        and ".attention.op_bias." not in name
        and ".attention.op_value." not in name
    ),
    "final_norm": lambda name: name.startswith("final_norm."),
    "prediction_head": lambda name: name.startswith("residual_head."),
    "transformer_residual_scale": lambda name: name == "residual_log_scale",
}


def module_group(name: str) -> str:
    for group, predicate in GROUP_PATTERNS.items():
        if predicate(name):
            return group
    return "other"


def state_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def parameter_table(model: nn.Module) -> pd.DataFrame:
    rows = []
    for name, parameter in model.named_parameters():
        rows.append(
            {
                "name": name,
                "group": module_group(name),
                "numel": parameter.numel(),
                "trainable": bool(parameter.requires_grad),
            }
        )
    return pd.DataFrame(rows)


def parameter_changes(
    initial: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
    model: nn.Module,
) -> pd.DataFrame:
    grouped: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    parameter_names = {name for name, _ in model.named_parameters()}
    for name in parameter_names:
        if name not in initial or name not in after:
            continue
        grouped.setdefault(module_group(name), []).append(
            (initial[name].float(), after[name].float())
        )
    rows = []
    for group, values in grouped.items():
        before = torch.cat([pair[0].reshape(-1) for pair in values])
        post = torch.cat([pair[1].reshape(-1) for pair in values])
        delta = post - before
        rows.append(
            {
                "group": group,
                "parameters": int(before.numel()),
                "delta_l2": float(delta.norm()),
                "initial_l2": float(before.norm()),
                "relative_delta": float(delta.norm() / before.norm().clamp_min(1e-12)),
                "max_abs_delta": float(delta.abs().max()),
                "changed_fraction": float((delta.abs() > 1e-12).float().mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def gradient_survey(model: nn.Module) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[torch.Tensor]] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        grouped.setdefault(module_group(name), []).append(
            parameter.grad.detach().reshape(-1)
        )
    output = {}
    for group, values in grouped.items():
        grad = torch.cat(values).float()
        output[group] = {
            "grad_l2": float(grad.norm()),
            "grad_rms": float(grad.square().mean().sqrt()),
            "grad_max": float(grad.abs().max()),
            "nonzero_fraction": float((grad != 0).float().mean()),
            "elements": int(grad.numel()),
        }
    return output


def loss_components(
    model: R3JointOperatorTransformer,
    batch: dict[str, torch.Tensor],
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    state = batch["state"]
    local = batch["local"]
    code1 = batch["code1"]
    code2 = batch["code2"]
    mask = batch["target_mask"]
    target = torch.nan_to_num(batch["target"], nan=0.0, posinf=0.0, neginf=0.0)
    funding = torch.nan_to_num(batch["funding"], nan=0.0, posinf=0.0, neginf=0.0)
    result = model(state, local, code1, code2, mask)
    score = torch.nan_to_num(result["score"], nan=0.0, posinf=0.0, neginf=0.0)
    portfolio = config["portfolio"]
    weights = _soft_weights(
        score,
        mask,
        float(portfolio["long_short_quantile"]),
    )
    gross = (weights * target).sum(dim=1)
    fund = -(weights * funding).sum(dim=1)
    cost = (
        float(portfolio["fee_bps"])
        + float(portfolio["half_spread_bps"])
        + float(portfolio["impact_bps"])
    ) / 1e4
    economic = gross + fund - cost * 0.70
    economic_loss = -economic.mean() / 0.01
    mask_float = mask.to(score.dtype)
    centered_score = score - (
        score * mask_float
    ).sum(dim=1, keepdim=True) / mask_float.sum(
        dim=1,
        keepdim=True,
    ).clamp_min(1.0)
    target_scale = target.std(dim=1, keepdim=True).clamp_min(1e-5)
    normalized_target = target / target_scale
    regression_loss = (
        ((centered_score - normalized_target) ** 2) * mask_float
    ).sum() / mask.sum().clamp_min(1)
    rank_loss = _pairwise_rank_loss(score, target, mask, margin=0.10)
    residual_norm = result["transformer_residual"].square().mean()
    training = config["training"]
    total = (
        float(training.get("r3_economic_weight", 2.5)) * economic_loss
        + float(training.get("r3_regression_weight", 0.10))
        * regression_loss
        + float(training.get("r3_rank_weight", 0.50)) * rank_loss
        + 0.01 * residual_norm
    )
    return (
        total,
        {
            "economic_loss": economic_loss,
            "regression_loss": regression_loss,
            "rank_loss": rank_loss,
            "residual_norm": residual_norm,
            "mean_economic_return": economic.mean(),
        },
        result,
    )


def validation_losses(
    model: R3JointOperatorTransformer,
    loader: DataLoader,
    device: torch.device,
    config: dict[str, Any],
) -> dict[str, float]:
    model.eval()
    totals = {
        "loss": [],
        "economic_loss": [],
        "regression_loss": [],
        "rank_loss": [],
        "residual_norm": [],
    }
    with torch.inference_mode():
        for raw in loader:
            batch = {key: value.to(device) for key, value in raw.items()}
            total, values, _ = loss_components(model, batch, config)
            totals["loss"].append(float(total))
            for key in (
                "economic_loss",
                "regression_loss",
                "rank_loss",
                "residual_norm",
            ):
                totals[key].append(float(values[key]))
    return {key: float(np.mean(value)) for key, value in totals.items()}


def validation_ic(
    prediction: dict[str, np.ndarray],
) -> tuple[float, float]:
    ic_values = []
    rank_ic_values = []
    for score, target, mask in zip(
        prediction["score"],
        prediction["target"],
        prediction["target_mask"],
    ):
        valid = mask & np.isfinite(score) & np.isfinite(target)
        if valid.sum() < 10:
            continue
        left = score[valid]
        right = target[valid]
        if left.std() < 1e-12 or right.std() < 1e-12:
            continue
        ic_values.append(float(np.corrcoef(left, right)[0, 1]))
        left_rank = pd.Series(left).rank(method="average").to_numpy()
        right_rank = pd.Series(right).rank(method="average").to_numpy()
        rank_ic_values.append(float(np.corrcoef(left_rank, right_rank)[0, 1]))
    return float(np.mean(ic_values)), float(np.mean(rank_ic_values))


def operator_diagnostics(
    model: R3JointOperatorTransformer,
    dataset: R3DailyDataset,
    device: torch.device,
) -> dict[str, Any]:
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    values = []
    model.eval()
    with torch.inference_mode():
        for raw in loader:
            batch = {key: value.to(device) for key, value in raw.items()}
            state = model.normalize_state(batch["state"])
            mask = batch["target_mask"]
            existing = model.existing_operator(state, mask)
            code1 = model.code_1(batch["code1"])
            code2 = model.code_2(batch["code2"])
            score = model.runtime.forward(
                state,
                code1,
                code2,
                existing,
                mask,
                model.operator_params,
            )
            values.append(
                {
                    "existing": existing.cpu(),
                    "score": score.cpu(),
                    "mask": mask.cpu(),
                    "code1_embedding": code1.cpu(),
                    "code2_embedding": code2.cpu(),
                }
            )
    joined = {
        key: torch.cat([item[key] for item in values]).numpy()
        for key in values[0]
    }
    mask = joined["mask"]
    score = joined["score"][mask]
    existing = joined["existing"][mask]
    return {
        "operator_score_std": float(score.std()),
        "operator_score_min": float(score.min()),
        "operator_score_max": float(score.max()),
        "saturated_fraction": float((np.abs(score) > 0.95).mean()),
        "existing_std": float(existing.std()),
        "code1_embedding_std": float(joined["code1_embedding"].std()),
        "code2_embedding_std": float(joined["code2_embedding"].std()),
        "operator_initial_params": model.program.initial_params,
        "operator_final_params": (
            model.operator_params.detach().cpu().tolist()
            if model.operator_params is not None
            else []
        ),
    }


def transformer_influence(
    prediction: dict[str, np.ndarray],
) -> dict[str, float]:
    score = prediction["score"]
    operator = prediction["operator_score"]
    residual = prediction["transformer_residual"]
    mask = prediction["target_mask"]
    correlations = []
    rank_correlations = []
    for i in range(len(score)):
        valid = mask[i]
        if valid.sum() < 10:
            continue
        left = score[i, valid]
        right = operator[i, valid]
        if left.std() > 0 and right.std() > 0:
            correlations.append(float(np.corrcoef(left, right)[0, 1]))
            rank_correlations.append(
                float(
                    np.corrcoef(
                        pd.Series(left).rank().to_numpy(),
                        pd.Series(right).rank().to_numpy(),
                    )[0, 1]
                )
            )
    contribution = np.abs(residual[mask])
    base = np.abs(operator[mask])
    return {
        "mean_pearson_with_operator": float(np.mean(correlations)),
        "mean_spearman_with_operator": float(np.mean(rank_correlations)),
        "residual_abs_contribution_ratio": float(
            np.mean(contribution / np.maximum(base, 1e-12))
        ),
        "score_std": float(score[mask].std()),
        "operator_std": float(operator[mask].std()),
        "residual_std": float(residual[mask].std()),
    }


def main() -> None:
    config = load_config("configs/r2.yaml")
    processed = Path(config["paths"]["processed_dir"])
    output = Path("artifacts/audit/r3_training")
    output.mkdir(parents=True, exist_ok=True)
    seed = int(config["project"]["seed"])
    started_at = utc_now()
    wall_start = time.perf_counter()
    seed_everything(seed)
    stats = read_json(processed / "stats.json")
    tokenizer = read_json(processed / "tokenizer.json")
    payload = read_json("artifacts/r3/llm/operator_round1.json")
    program = DiscreteContinuousOperator.from_dict(payload["program"])
    evaluator = FastEconomicEvaluator(processed, config)
    dates = evaluator.dates
    train_indices = evaluator.daily[
        (dates >= pd.Timestamp("2024-11-01", tz="UTC"))
        & (dates < pd.Timestamp("2026-04-01", tz="UTC"))
    ]
    validation_indices = evaluator.daily[
        (dates >= pd.Timestamp("2026-04-01", tz="UTC"))
        & (dates < pd.Timestamp("2026-07-01", tz="UTC"))
    ]
    data_start = time.perf_counter()
    train_dataset = R3DailyDataset(processed, train_indices)
    validation_dataset = R3DailyDataset(processed, validation_indices)
    data_seconds = time.perf_counter() - data_start
    model_start = time.perf_counter()
    model = R3JointOperatorTransformer(
        program=program,
        state_mean=torch.tensor(stats["state_mean"]),
        state_scale=torch.tensor(stats["state_scale"]),
        codebook_1=int(tokenizer["codebook_1"]),
        codebook_2=int(tokenizer["codebook_2"]),
        code_1_dim=5,
        code_2_dim=3,
        local_dim=len(stats["local_features"]),
        hidden_dim=int(config["model"].get("r3_hidden_dim", 64)),
        heads=int(config["model"]["attention_heads"]),
        temporal_layers=1,
        global_layers=int(config["model"].get("r3_global_layers", 2)),
        dropout=float(config["model"]["dropout"]),
        residual_gate_init=0.05,
        residual_gate_min=0.02,
        residual_gate_max=0.25,
    )
    device = torch.device(
        config["project"]["device"] if torch.cuda.is_available() else "cpu"
    )
    model = model.to(device)
    model_seconds = time.perf_counter() - model_start
    initial_state = state_cpu(model)
    params_table = parameter_table(model)
    params_table.to_csv(output / "parameter_inventory.csv", index=False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"].get("r3_learning_rate", 0.0003)),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    batch_size = int(config["training"].get("r3_batch_size", 32))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    max_epochs = int(config["training"].get("r3_epochs", 80))
    patience = int(config["training"].get("r3_patience", 15))
    history = []
    gradient_rows = []
    best_score = -float("inf")
    best_state = None
    best_epoch = -1
    stale = 0
    global_steps = 0
    initial_component_gradients = None
    epoch_log = output / "epochs.jsonl"
    if epoch_log.exists():
        epoch_log.unlink()
    for epoch in range(1, max_epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        epoch_start = time.perf_counter()
        model.train()
        if epoch == 1:
            first_batch = next(iter(train_loader))
            first_batch = {
                key: value.to(device) for key, value in first_batch.items()
            }
            component_norms = {}
            for key in (
                "economic_loss",
                "regression_loss",
                "rank_loss",
                "residual_norm",
            ):
                optimizer.zero_grad(set_to_none=True)
                total, components, _ = loss_components(model, first_batch, config)
                components[key].backward(retain_graph=True)
                survey = gradient_survey(model)
                component_norms[key] = {
                    group: values["grad_l2"] for group, values in survey.items()
                }
            optimizer.zero_grad(set_to_none=True)
            initial_component_gradients = component_norms
        component_values = {
            "economic_loss": [],
            "regression_loss": [],
            "rank_loss": [],
            "residual_norm": [],
            "mean_economic_return": [],
            "total_loss": [],
        }
        gradient_accum: dict[str, dict[str, float]] = {}
        batch_count = 0
        clip_norms = []
        for raw in train_loader:
            batch = {key: value.to(device) for key, value in raw.items()}
            total, components, _ = loss_components(model, batch, config)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            clip_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(config["training"]["grad_clip"]),
            )
            clip_norms.append(float(clip_norm))
            survey = gradient_survey(model)
            for group, values in survey.items():
                state = gradient_accum.setdefault(
                    group,
                    {
                        "sq_sum": 0.0,
                        "nonzero": 0.0,
                        "elements": 0.0,
                        "max": 0.0,
                    },
                )
                state["sq_sum"] += values["grad_l2"] ** 2
                state["nonzero"] += (
                    values["nonzero_fraction"] * values["elements"]
                )
                state["elements"] += values["elements"]
                state["max"] = max(state["max"], values["grad_max"])
            optimizer.step()
            global_steps += 1
            batch_count += 1
            for key in component_values:
                if key == "total_loss":
                    component_values[key].append(float(total.detach()))
                else:
                    component_values[key].append(float(components[key].detach()))
        train_seconds = time.perf_counter() - epoch_start
        inference_start = time.perf_counter()
        validation_prediction = predict(
            model,
            validation_dataset,
            device,
            batch_size,
        )
        validation_seconds = time.perf_counter() - inference_start
        validation_metrics = _actual_economics(
            evaluator,
            validation_prediction,
            validation_indices,
            use_final=True,
        )
        selection_value = (
            validation_metrics["sharpe"]
            + 0.015 * validation_metrics["mean_net_bp"]
            + 0.25 * validation_metrics["positive_month_fraction"]
            + 0.20 * float(np.median(list(validation_metrics["monthly"].values())))
            - 0.10 * validation_metrics["mean_turnover"]
            + 0.05 * validation_metrics["trade_coverage"]
        )
        val_loss = validation_losses(
            model,
            validation_loader,
            device,
            config,
        )
        ic_value, rank_ic_value = validation_ic(validation_prediction)
        rowwise = {
            "epoch": epoch,
            "train_loss": float(np.mean(component_values["total_loss"])),
            "train_economic_loss": float(
                np.mean(component_values["economic_loss"])
            ),
            "train_regression_loss": float(
                np.mean(component_values["regression_loss"])
            ),
            "train_rank_loss": float(np.mean(component_values["rank_loss"])),
            "train_residual_norm": float(
                np.mean(component_values["residual_norm"])
            ),
            "train_mean_economic_return": float(
                np.mean(component_values["mean_economic_return"])
            ),
            "validation_loss": float(val_loss["loss"]),
            "validation_economic_loss": float(val_loss["economic_loss"]),
            "validation_regression_loss": float(val_loss["regression_loss"]),
            "validation_rank_loss": float(val_loss["rank_loss"]),
            "validation_residual_norm": float(val_loss["residual_norm"]),
            "validation_ic": ic_value,
            "validation_rank_ic": rank_ic_value,
            "validation_sharpe": validation_metrics["sharpe"],
            "validation_mean_net_bp": validation_metrics["mean_net_bp"],
            "validation_total_return": validation_metrics["total_return"],
            "validation_max_drawdown": validation_metrics["max_drawdown"],
            "validation_positive_month_fraction": validation_metrics[
                "positive_month_fraction"
            ],
            "validation_turnover": validation_metrics["mean_turnover"],
            "selection_score": selection_value,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "grad_norm_before_clip_mean": float(np.mean(clip_norms)),
            "grad_norm_before_clip_max": float(np.max(clip_norms)),
            "batches": batch_count,
            "optimizer_steps_epoch": batch_count,
            "optimizer_steps_total": global_steps,
            "epoch_seconds": train_seconds,
            "validation_inference_seconds": validation_seconds,
            "residual_scale": float(
                model.residual_log_scale.exp().detach().cpu()
            ),
            "gpu_peak_allocated_mb": (
                torch.cuda.max_memory_allocated() / 1024**2
                if device.type == "cuda"
                else 0.0
            ),
            "gpu_peak_reserved_mb": (
                torch.cuda.max_memory_reserved() / 1024**2
                if device.type == "cuda"
                else 0.0
            ),
            "timestamp": utc_now(),
        }
        history.append(rowwise)
        with epoch_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rowwise, allow_nan=False) + "\n")
        for group, values in gradient_accum.items():
            gradient_rows.append(
                {
                    "epoch": epoch,
                    "group": group,
                    "grad_l2_mean_across_batches": math.sqrt(
                        values["sq_sum"] / max(batch_count, 1)
                    ),
                    "nonzero_fraction": values["nonzero"]
                    / max(values["elements"], 1),
                    "grad_max": values["max"],
                    "elements": int(values["elements"] / max(batch_count, 1)),
                }
            )
        print(rowwise, flush=True)
        if selection_value > best_score + 1e-6:
            best_score = selection_value
            best_epoch = epoch
            best_state = copy.deepcopy(state_cpu(model))
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            stop_reason = (
                f"early_stopping: no validation selection improvement for "
                f"{patience} epochs after epoch {best_epoch}"
            )
            break
    else:
        stop_reason = "max_epochs_reached"
    if best_state is None:
        raise RuntimeError("Audit training produced no checkpoint")
    final_state = state_cpu(model)
    final_eval_start = time.perf_counter()
    final_prediction = predict(
        model,
        validation_dataset,
        device,
        batch_size,
    )
    final_metrics = _actual_economics(
        evaluator,
        final_prediction,
        validation_indices,
        use_final=True,
    )
    final_evaluation_seconds = time.perf_counter() - final_eval_start
    final_operator_metrics = _actual_economics(
        evaluator,
        final_prediction,
        validation_indices,
        use_final=False,
    )
    model.load_state_dict(best_state)
    best_prediction = predict(
        model,
        validation_dataset,
        device,
        batch_size,
    )
    best_metrics = _actual_economics(
        evaluator,
        best_prediction,
        validation_indices,
        use_final=True,
    )
    best_operator_metrics = _actual_economics(
        evaluator,
        best_prediction,
        validation_indices,
        use_final=False,
    )
    influence = transformer_influence(best_prediction)
    operator_diag = operator_diagnostics(
        model,
        validation_dataset,
        device,
    )
    torch.save(
        {
            "state_dict": final_state,
            "epoch": len(history),
            "optimizer_steps": global_steps,
        },
        output / "final_model.pt",
    )
    torch.save(
        {
            "state_dict": best_state,
            "epoch": best_epoch,
            "selection_score": best_score,
            "optimizer_steps": sum(
                row["optimizer_steps_epoch"]
                for row in history[:best_epoch]
            ),
        },
        output / "best_model.pt",
    )
    pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
    pd.DataFrame(gradient_rows).to_csv(
        output / "gradient_by_epoch.csv",
        index=False,
    )
    parameter_changes(initial_state, best_state, model).to_csv(
        output / "parameter_changes_best.csv",
        index=False,
    )
    parameter_changes(initial_state, final_state, model).to_csv(
        output / "parameter_changes_final.csv",
        index=False,
    )
    write_json(
        output / "AUDIT.json",
        {
            "started_at": started_at,
            "finished_at": utc_now(),
            "seed": seed,
            "seed_called_before_model_initialization": True,
            "historical_weights_loaded": False,
            "training_data_days": int(len(train_indices)),
            "validation_data_days": int(len(validation_indices)),
            "assets": int(len(stats["symbols"])),
            "train_asset_day_samples": int(len(train_indices) * len(stats["symbols"])),
            "local_bar_tokens": int(
                len(train_indices)
                * len(stats["symbols"])
                * int(config["data"]["context_bars"])
            ),
            "batch_size": batch_size,
            "batches_per_epoch": int(math.ceil(len(train_indices) / batch_size)),
            "epochs_ran": len(history),
            "optimizer_steps": global_steps,
            "best_epoch": best_epoch,
            "best_optimizer_steps": sum(
                row["optimizer_steps_epoch"]
                for row in history[:best_epoch]
            ),
            "stop_reason": stop_reason,
            "optimizer": "AdamW",
            "learning_rate": float(
                config["training"].get("r3_learning_rate", 0.0003)
            ),
            "weight_decay": float(config["training"]["weight_decay"]),
            "gradient_clip": float(config["training"]["grad_clip"]),
            "loss_weights": {
                "economic": float(
                    config["training"].get("r3_economic_weight", 2.5)
                ),
                "regression": float(
                    config["training"].get("r3_regression_weight", 0.10)
                ),
                "rank": float(
                    config["training"].get("r3_rank_weight", 0.50)
                ),
                "residual_norm": 0.01,
            },
            "economic_cost_gradient_in_training": False,
            "economic_cost_note": (
                "The training loss subtracts a constant cost*0.70 and thus "
                "has zero derivative with respect to portfolio weights and "
                "model parameters. Validation and final backtests do charge "
                "actual turnover cost."
            ),
            "module_parameters": {
                group: int(frame["numel"].sum())
                for group, frame in params_table.groupby("group")
            },
            "model_device": str(device),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "model_initialization_seconds": model_seconds,
            "dataset_initialization_seconds": data_seconds,
            "training_wall_seconds": sum(
                row["epoch_seconds"] for row in history
            ),
            "epoch_inference_wall_seconds": sum(
                row["validation_inference_seconds"] for row in history
            ),
            "final_validation_evaluation_seconds": final_evaluation_seconds,
            "total_audit_wall_seconds": time.perf_counter() - wall_start,
            "best_validation_metrics": best_metrics,
            "final_validation_metrics": final_metrics,
            "best_operator_only_metrics": best_operator_metrics,
            "final_operator_only_metrics": final_operator_metrics,
            "transformer_influence": influence,
            "operator_diagnostics": operator_diag,
            "initial_component_gradient_norms": initial_component_gradients,
        },
    )
    print(
        {
            "epochs_ran": len(history),
            "optimizer_steps": global_steps,
            "best_epoch": best_epoch,
            "best_validation_return": best_metrics["total_return"],
            "best_validation_sharpe": best_metrics["sharpe"],
            "stop_reason": stop_reason,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()

