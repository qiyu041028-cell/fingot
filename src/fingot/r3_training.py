from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .r3_eval import FastEconomicEvaluator
from .r3_model import R3JointOperatorTransformer
from .utils import seed_everything, utc_now, write_json


class R3DailyDataset(Dataset):
    def __init__(self, processed_dir: Path, indices: np.ndarray) -> None:
        self.processed = Path(processed_dir)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.local = np.load(self.processed / "local_seq.npy", mmap_mode="r")
        self.state = np.load(self.processed / "state_raw.npy", mmap_mode="r")
        self.code1 = np.load(self.processed / "code1.npy", mmap_mode="r")
        self.code2 = np.load(self.processed / "code2.npy", mmap_mode="r")
        self.target = np.load(self.processed / "targets.npy", mmap_mode="r")
        self.target_mask = np.load(self.processed / "target_masks.npy", mmap_mode="r")
        self.funding = np.load(
            self.processed / "funding_cumulative.npy",
            mmap_mode="r",
        )
        self.anchor_bar = np.load(self.processed / "anchor_bar.npy", mmap_mode="r")
        self.horizon = 2

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        entry = int(self.anchor_bar[index]) + 1
        exit_ = entry + 24 * 12
        return {
            "local": torch.from_numpy(self.local[index].astype(np.float32)),
            "state": torch.from_numpy(self.state[index].astype(np.float32)),
            "code1": torch.from_numpy(self.code1[index].astype(np.int64)),
            "code2": torch.from_numpy(self.code2[index].astype(np.int64)),
            "target": torch.from_numpy(
                self.target[index, :, self.horizon].astype(np.float32)
            ),
            "target_mask": torch.from_numpy(
                self.target_mask[index, :, self.horizon].astype(bool)
            ),
            "funding": torch.from_numpy(
                (
                    self.funding[exit_].astype(np.float32)
                    - self.funding[entry].astype(np.float32)
                )
            ),
            "index": torch.tensor(index, dtype=torch.long),
        }


def _soft_weights(
    score: torch.Tensor,
    mask: torch.Tensor,
    quantile: float,
) -> torch.Tensor:
    weights = torch.zeros_like(score)
    for row in range(score.shape[0]):
        valid = score[row][mask[row]]
        if len(valid) < 10:
            continue
        high = torch.quantile(valid.detach(), 1.0 - quantile)
        low = torch.quantile(valid.detach(), quantile)
        long_weight = nn.functional.relu(score[row] - high) * mask[row]
        short_weight = nn.functional.relu(low - score[row]) * mask[row]
        if float(long_weight.sum().detach()) > 1e-8:
            weights[row] += 0.5 * long_weight / long_weight.sum()
        if float(short_weight.sum().detach()) > 1e-8:
            weights[row] -= 0.5 * short_weight / short_weight.sum()
    return weights


def _pairwise_rank_loss(
    score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    margin: float = 0.10,
) -> torch.Tensor:
    score_difference = score.unsqueeze(2) - score.unsqueeze(1)
    target_difference = target.unsqueeze(2) - target.unsqueeze(1)
    pair_mask = mask.unsqueeze(2) & mask.unsqueeze(1)
    pair_mask = pair_mask & (target_difference.abs() >= margin)
    if not pair_mask.any():
        return score.sum() * 0.0
    loss = nn.functional.softplus(
        -torch.sign(target_difference) * score_difference
    )
    return loss[pair_mask].mean()


def predict(
    model: R3JointOperatorTransformer,
    dataset: R3DailyDataset,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    output_keys = (
        "score",
        "operator_score",
        "transformer_residual",
        "existing",
        "target",
        "target_mask",
        "funding",
        "index",
    )
    values = {key: [] for key in output_keys}
    with torch.inference_mode():
        for batch in loader:
            result = model(
                batch["state"].to(device),
                batch["local"].to(device),
                batch["code1"].to(device),
                batch["code2"].to(device),
                batch["target_mask"].to(device),
            )
            for key in (
                "score",
                "operator_score",
                "transformer_residual",
                "existing",
            ):
                values[key].append(result[key].cpu().numpy())
            for key in ("target", "target_mask", "funding", "index"):
                values[key].append(batch[key].numpy())
    return {key: np.concatenate(value, axis=0) for key, value in values.items()}


def _validation_panel(
    evaluator: FastEconomicEvaluator,
    indices: np.ndarray,
) -> Any:
    return evaluator.panel(indices)


def _selection_score(metrics: dict[str, Any]) -> float:
    monthly = metrics["monthly"]
    if not monthly:
        return -1e9
    values = np.asarray(list(monthly.values()))
    median = float(np.median(values))
    return (
        metrics["sharpe"]
        + 0.015 * metrics["mean_net_bp"]
        + 0.25 * metrics["positive_month_fraction"]
        + 0.20 * median
        - 0.10 * metrics["mean_turnover"]
        + 0.05 * metrics["trade_coverage"]
    )


def _actual_economics(
    evaluator: FastEconomicEvaluator,
    prediction: dict[str, np.ndarray],
    indices: np.ndarray,
    use_final: bool = True,
) -> dict[str, Any]:
    panel = _validation_panel(evaluator, indices)
    score = prediction["score"] if use_final else prediction["operator_score"]
    assert np.array_equal(panel.indices, np.asarray(indices))
    metrics = evaluator.evaluate(score, panel)
    return metrics


def train_model(
    model: R3JointOperatorTransformer,
    train_dataset: R3DailyDataset,
    validation_dataset: R3DailyDataset,
    validation_indices: np.ndarray,
    evaluator: FastEconomicEvaluator,
    config: dict[str, Any],
    run_dir: Path,
) -> tuple[R3JointOperatorTransformer, dict[str, Any]]:
    seed_everything(int(config["project"]["seed"]))
    device = torch.device(
        config["project"]["device"] if torch.cuda.is_available() else "cpu"
    )
    model = model.to(device)
    training = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("r3_learning_rate", 0.0003)),
        weight_decay=float(training["weight_decay"]),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training.get("r3_batch_size", 32)),
        shuffle=True,
        num_workers=0,
    )
    history = []
    best_score = -float("inf")
    best_state = None
    best_epoch = -1
    stale = 0
    portfolio = config["portfolio"]
    cost = (
        float(portfolio["fee_bps"])
        + float(portfolio["half_spread_bps"])
        + float(portfolio["impact_bps"])
    ) / 1e4
    for epoch in range(1, int(training.get("r3_epochs", 80)) + 1):
        model.train()
        losses = []
        for batch in train_loader:
            state = batch["state"].to(device)
            local = batch["local"].to(device)
            code1 = batch["code1"].to(device)
            code2 = batch["code2"].to(device)
            mask = batch["target_mask"].to(device)
            target = torch.nan_to_num(
                batch["target"].to(device),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            funding = torch.nan_to_num(
                batch["funding"].to(device),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            result = model(state, local, code1, code2, mask)
            score = torch.nan_to_num(
                result["score"],
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            weights = _soft_weights(
                score,
                mask,
                float(portfolio["long_short_quantile"]),
            )
            gross = (weights * target).sum(dim=1)
            fund = -(weights * funding).sum(dim=1)
            economic = gross + fund - cost * 0.70
            economic_loss = -economic.mean() / 0.01
            centered_score = score - (
                score * mask.to(score.dtype)
            ).sum(dim=1, keepdim=True) / mask.to(score.dtype).sum(
                dim=1,
                keepdim=True,
            ).clamp_min(1.0)
            target_scale = target.std(dim=1, keepdim=True).clamp_min(1e-5)
            normalized_target = target / target_scale
            regression_loss = (
                ((centered_score - normalized_target) ** 2)
                * mask.to(score.dtype)
            ).sum() / mask.sum().clamp_min(1)
            rank_loss = _pairwise_rank_loss(score, target, mask, margin=0.10)
            operator_center_loss = result["operator_score"].square().mean() * 0.0
            residual_norm = result["transformer_residual"].square().mean()
            loss = (
                float(training.get("r3_economic_weight", 2.5)) * economic_loss
                + float(training.get("r3_regression_weight", 0.10))
                * regression_loss
                + float(training.get("r3_rank_weight", 0.50)) * rank_loss
                + 0.01 * residual_norm
                + operator_center_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(training["grad_clip"]),
            )
            optimizer.step()
            losses.append(float(loss.detach()))
        validation_prediction = predict(
            model,
            validation_dataset,
            device,
            int(training.get("r3_batch_size", 32)),
        )
        validation_metrics = _actual_economics(
            evaluator,
            validation_prediction,
            validation_indices,
            use_final=True,
        )
        score_value = _selection_score(validation_metrics)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_sharpe": validation_metrics["sharpe"],
            "validation_mean_net_bp": validation_metrics["mean_net_bp"],
            "validation_total_return": validation_metrics["total_return"],
            "validation_max_drawdown": validation_metrics["max_drawdown"],
            "validation_positive_month_fraction": validation_metrics[
                "positive_month_fraction"
            ],
            "validation_turnover": validation_metrics["mean_turnover"],
            "selection_score": score_value,
            "residual_scale": float(
                model.residual_log_scale.exp().detach().cpu()
            ),
            "at": utc_now(),
        }
        history.append(row)
        print(row, flush=True)
        if score_value > best_score + 1e-6:
            best_score = score_value
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= int(training.get("r3_patience", 12)):
                break
    if best_state is None:
        raise RuntimeError("R3 training produced no economic checkpoint")
    model.load_state_dict(best_state)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "selection_score": best_score,
        },
        run_dir / "model.pt",
    )
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    return model, {
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "epochs_ran": len(history),
        "device": str(device),
        "history": history,
    }

