from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import FinancialGraphOperatorTransformer
from .utils import seed_everything, utc_now


@dataclass
class LoadedSplit:
    x_seq: torch.Tensor
    graph: torch.Tensor
    graph_raw: torch.Tensor
    state_raw: torch.Tensor
    y: torch.Tensor
    timestamps: np.ndarray
    anchor_index: np.ndarray
    entry_index: np.ndarray
    exit_index: np.ndarray
    code1: torch.Tensor
    code2: torch.Tensor
    residual: torch.Tensor


def load_split(path: str | Path) -> LoadedSplit:
    with np.load(path, allow_pickle=False) as value:
        return LoadedSplit(
            x_seq=torch.from_numpy(value["x_seq"].astype(np.float32)),
            graph=torch.from_numpy(value["graph"].astype(np.float32)),
            graph_raw=torch.from_numpy(value["graph_raw"].astype(np.float32)),
            state_raw=torch.from_numpy(
                value["state_features"][..., : value["x_seq"].shape[-1]].astype(np.float32)
            ),
            y=torch.from_numpy(value["y"].astype(np.float32)),
            timestamps=value["timestamps"].astype(np.int64),
            anchor_index=value["anchor_index"].astype(np.int64),
            entry_index=value["entry_index"].astype(np.int64),
            exit_index=value["exit_index"].astype(np.int64),
            code1=torch.from_numpy(value["code1"].astype(np.int64)),
            code2=torch.from_numpy(value["code2"].astype(np.int64)),
            residual=torch.from_numpy(value["residual"].astype(np.float32)),
        )


def _dataset(split: LoadedSplit) -> TensorDataset:
    return TensorDataset(
        split.x_seq,
        split.graph,
        split.graph_raw,
        split.state_raw,
        split.code1,
        split.code2,
        split.residual,
        split.y,
    )


def predict(
    model: FinancialGraphOperatorTransformer,
    split: LoadedSplit,
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    loader = DataLoader(_dataset(split), batch_size=batch_size, shuffle=False, num_workers=0)
    outputs = {"mu": [], "sigma": [], "relative": [], "y": []}
    with torch.inference_mode():
        for x, graph, graph_raw, state_raw, code1, code2, residual, target in loader:
            item = model(
                x.to(device),
                graph.to(device),
                graph_raw.to(device),
                state_raw.to(device),
                code1.to(device),
                code2.to(device),
                residual.to(device),
            )
            outputs["mu"].append(item["mu"].cpu().numpy())
            outputs["sigma"].append(item["sigma"].cpu().numpy())
            outputs["relative"].append(item["relative"].cpu().numpy())
            outputs["y"].append(target.numpy())
    return {key: np.concatenate(value, axis=0) for key, value in outputs.items()}


def prediction_frame(
    split: LoadedSplit,
    prediction: dict[str, np.ndarray],
    symbols: list[str],
) -> pd.DataFrame:
    rows = []
    for i, timestamp in enumerate(split.timestamps):
        for j, symbol in enumerate(symbols):
            rows.append(
                {
                    "timestamp": pd.Timestamp(int(timestamp), unit="ms", tz="UTC"),
                    "symbol": symbol,
                    "mu": float(prediction["mu"][i, j]),
                    "sigma": float(prediction["sigma"][i, j]),
                    "relative": float(prediction["relative"][i, j]),
                    "target": float(prediction["y"][i, j]),
                    "entry_index": int(split.entry_index[i]),
                    "exit_index": int(split.exit_index[i]),
                }
            )
    return pd.DataFrame(rows)


def validation_feedback(prediction: dict[str, np.ndarray]) -> dict[str, Any]:
    mu = prediction["mu"]
    sigma = prediction["sigma"]
    target = prediction["y"]
    centered_target = target - target.mean(axis=1, keepdims=True)
    centered_mu = mu - mu.mean(axis=1, keepdims=True)
    ic = []
    for left, right in zip(centered_mu, centered_target):
        if left.std() > 0 and right.std() > 0:
            ic.append(float(np.corrcoef(left, right)[0, 1]))
    scores = centered_mu / np.maximum(sigma, 1e-5)
    ranks = np.argsort(np.argsort(scores, axis=1), axis=1)
    n = scores.shape[1]
    longs = ranks >= int(np.ceil(n * 0.7))
    shorts = ranks <= int(np.floor(n * 0.3) - 1)
    weights = np.zeros_like(scores)
    weights[longs] = 1.0 / max(longs.sum(axis=1).mean(), 1.0)
    weights[shorts] = -1.0 / max(shorts.sum(axis=1).mean(), 1.0)
    gross = np.abs(weights).sum(axis=1, keepdims=True)
    weights = weights / np.maximum(gross, 1.0)
    gross_return = (weights * target).sum(axis=1)
    turnover = np.abs(np.diff(weights, axis=0, prepend=np.zeros((1, weights.shape[1])))).sum(axis=1)
    net_return = gross_return - 0.0012 * turnover
    interval_per_year = 6 * 365
    sharpe = float(net_return.mean() / max(net_return.std(), 1e-8) * np.sqrt(interval_per_year))
    return {
        "n_intervals": int(len(target)),
        "rmse_bp": float(np.sqrt(np.mean((mu - target) ** 2)) * 1e4),
        "mean_ic": float(np.mean(ic)) if ic else 0.0,
        "ic_std": float(np.std(ic)) if ic else 0.0,
        "long_short_net_mean_bp": float(net_return.mean() * 1e4),
        "long_short_net_sharpe_annualized": sharpe,
        "mean_turnover": float(turnover.mean()),
        "mean_sigma_bp": float(sigma.mean() * 1e4),
        "target_std_bp": float(target.std() * 1e4),
    }


def _cross_sectional_rank_loss(mu: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    score_difference = mu.unsqueeze(2) - mu.unsqueeze(1)
    target_difference = target.unsqueeze(2) - target.unsqueeze(1)
    eye = torch.eye(mu.shape[1], device=mu.device, dtype=torch.bool)[None]
    valid = (~eye) & (target_difference.abs() >= 0.10)
    if not valid.any():
        return mu.sum() * 0.0
    pairwise = nn.functional.softplus(
        -torch.sign(target_difference) * score_difference
    )
    return pairwise[valid].mean()


def _mean_ic(mu: np.ndarray, target: np.ndarray) -> float:
    values = []
    for left, right in zip(mu - mu.mean(axis=1, keepdims=True), target - target.mean(axis=1, keepdims=True)):
        if left.std() > 0 and right.std() > 0:
            values.append(float(np.corrcoef(left, right)[0, 1]))
    return float(np.mean(values)) if values else 0.0


def train_model(
    train: LoadedSplit,
    validation: LoadedSplit,
    model: FinancialGraphOperatorTransformer,
    config: dict[str, Any],
    run_dir: Path,
) -> tuple[FinancialGraphOperatorTransformer, dict[str, Any]]:
    seed = int(config["project"]["seed"])
    seed_everything(seed)
    device = torch.device(config["project"]["device"] if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    train_config = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    train_loader = DataLoader(
        _dataset(train),
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        _dataset(validation),
        batch_size=int(train_config["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    target_scale = float(config["model"]["target_scale"])
    history = []
    best_loss = float("inf")
    best_state = None
    best_epoch = -1
    stale = 0
    for epoch in range(1, int(train_config["epochs"]) + 1):
        model.train()
        train_losses = []
        for x, graph, graph_raw, state_raw, code1, code2, residual, target in train_loader:
            x = x.to(device)
            graph = graph.to(device)
            graph_raw = graph_raw.to(device)
            state_raw = state_raw.to(device)
            code1 = code1.to(device)
            code2 = code2.to(device)
            residual = residual.to(device)
            target = target.to(device) / target_scale
            output = model(x, graph, graph_raw, state_raw, code1, code2, residual)
            mu = output["mu_scaled"]
            logvar = output["logvar_scaled"]
            nll = 0.5 * (logvar + (target - mu) ** 2 / torch.exp(logvar)).mean()
            mse = nn.functional.mse_loss(mu, target)
            centered_mu = mu - mu.mean(dim=1, keepdim=True)
            centered_target = target - target.mean(dim=1, keepdim=True)
            relative = nn.functional.mse_loss(centered_mu, centered_target)
            rank = _cross_sectional_rank_loss(mu, target)
            loss = (
                float(train_config["nll_weight"]) * nll
                + float(train_config["mse_weight"]) * mse
                + float(train_config["relative_weight"]) * relative
                + float(train_config["rank_weight"]) * rank
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_config["grad_clip"]))
            optimizer.step()
            train_losses.append(float(loss.detach()))

        model.eval()
        val_losses = []
        validation_mu = []
        validation_target = []
        with torch.inference_mode():
            for x, graph, graph_raw, state_raw, code1, code2, residual, target in val_loader:
                target = target.to(device) / target_scale
                output = model(
                    x.to(device),
                    graph.to(device),
                    graph_raw.to(device),
                    state_raw.to(device),
                    code1.to(device),
                    code2.to(device),
                    residual.to(device),
                )
                mu = output["mu_scaled"]
                logvar = output["logvar_scaled"]
                nll = 0.5 * (logvar + (target - mu) ** 2 / torch.exp(logvar)).mean()
                mse = nn.functional.mse_loss(mu, target)
                centered_mu = mu - mu.mean(dim=1, keepdim=True)
                centered_target = target - target.mean(dim=1, keepdim=True)
                relative = nn.functional.mse_loss(centered_mu, centered_target)
                rank = _cross_sectional_rank_loss(mu, target)
                loss = (
                    float(train_config["nll_weight"]) * nll
                    + float(train_config["mse_weight"]) * mse
                    + float(train_config["relative_weight"]) * relative
                    + float(train_config["rank_weight"]) * rank
                )
                val_losses.append(float(loss))
                validation_mu.append(mu.detach().cpu().numpy())
                validation_target.append(target.detach().cpu().numpy())
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        validation_ic = _mean_ic(
            np.concatenate(validation_mu, axis=0),
            np.concatenate(validation_target, axis=0),
        )
        validation_score = val_loss - 0.5 * validation_ic
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_ic": validation_ic,
            "selection_score": validation_score,
            "device": str(device),
            "at": utc_now(),
        }
        history.append(row)
        print(row, flush=True)
        if validation_score < best_loss - 1e-6:
            best_loss = validation_score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= int(train_config["patience"]):
                break
    if best_state is None:
        raise RuntimeError("Training produced no validation checkpoint")
    model.load_state_dict(best_state)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "epoch": best_epoch,
            "validation_selection_score": best_loss,
        },
        run_dir / "model.pt",
    )
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    return model, {
        "best_epoch": best_epoch,
        "best_validation_selection_score": best_loss,
        "epochs_ran": len(history),
        "device": str(device),
        "history": history,
    }

