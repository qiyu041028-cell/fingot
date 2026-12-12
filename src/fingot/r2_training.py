from __future__ import annotations

import copy
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .r2_model import R2GraphOperatorTransformer
from .portfolio_optimizer import optimize_portfolio, drift_weights, lp_decide
from .spo import SPOPlusSurrogate, spo_plus_value_and_gradient
from .utils import seed_everything, utc_now, write_json


class R2Dataset(Dataset):
    def __init__(
        self,
        processed_dir: Path,
        split_indices: np.ndarray,
        primary_horizon: int,
        training: bool,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.indices = np.asarray(split_indices, dtype=np.int64)
        self.primary = int(primary_horizon)
        self.training = training
        self.local = np.load(self.processed_dir / "local_seq.npy", mmap_mode="r")
        self.state = np.load(self.processed_dir / "state_raw.npy", mmap_mode="r")
        self.graph = np.load(self.processed_dir / "graph_raw.npy", mmap_mode="r")
        self.code1 = np.load(self.processed_dir / "code1.npy", mmap_mode="r")
        self.code2 = np.load(self.processed_dir / "code2.npy", mmap_mode="r")
        self.residual = np.load(self.processed_dir / "residual.npy", mmap_mode="r")
        self.target = np.load(self.processed_dir / "targets.npy", mmap_mode="r")
        self.target_mask = np.load(self.processed_dir / "target_masks.npy", mmap_mode="r")
        self.node_mask = np.load(self.processed_dir / "causal_node_mask.npy", mmap_mode="r")
        self.trade_mask = np.load(self.processed_dir / "causal_trade_mask.npy", mmap_mode="r")
        self.anchor_time = np.load(self.processed_dir / "anchor_time.npy", mmap_mode="r")
        self.liquidity = np.load(self.processed_dir / "liquidity_5d.npy", mmap_mode="r")
        pretrade_path = self.processed_dir / "pretrade_returns.npy"
        self.pretrade = np.load(pretrade_path, mmap_mode="r") if pretrade_path.exists() else None
        self.funding_cumulative = np.load(
            self.processed_dir / "funding_cumulative.npy", mmap_mode="r"
        )
        funding_cashflow_path = self.processed_dir / "funding_cashflows.npy"
        self.funding_cashflows = (
            np.load(funding_cashflow_path, mmap_mode="r")
            if funding_cashflow_path.exists()
            else None
        )
        self.anchor_bar = np.load(self.processed_dir / "anchor_bar.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        entry = int(self.anchor_bar[index]) + 1
        exit_ = entry + 24 * 12
        last_bar = self.funding_cumulative.shape[0] - 1
        entry = min(entry, last_bar)
        exit_ = min(exit_, last_bar)
        return {
            "local": torch.from_numpy(self.local[index].astype(np.float32)),
            "state": torch.from_numpy(self.state[index].astype(np.float32)),
            "graph": torch.from_numpy(self.graph[index].astype(np.float32)),
            "code1": torch.from_numpy(self.code1[index].astype(np.int64)),
            "code2": torch.from_numpy(self.code2[index].astype(np.int64)),
            "residual": torch.from_numpy(self.residual[index].astype(np.float32)),
            **({"pretrade": torch.from_numpy(self.pretrade[index].copy())} if self.pretrade is not None else {}),
            "target": torch.from_numpy(self.target[index].astype(np.float32)),
            "target_mask": torch.from_numpy(self.target_mask[index].astype(bool)),
            "node_mask": torch.from_numpy(self.node_mask[index].astype(bool)),
            "trade_mask": torch.from_numpy(self.trade_mask[index].astype(bool)),
            "funding": torch.from_numpy(
                self.funding_cashflows[index].astype(np.float32)
                if self.funding_cashflows is not None
                else (self.funding_cumulative[exit_] - self.funding_cumulative[entry]).astype(np.float32)
            ),
            "index": torch.tensor(index, dtype=torch.long),
            "liquidity": torch.from_numpy(self.liquidity[index].astype(np.float32)),
            "is_rebalance": torch.tensor(
                pd.Timestamp(int(self.anchor_time[index]), unit="ms", tz="UTC").hour == 23,
                dtype=torch.bool,
            ),
        }


def _masked_mse(left: torch.Tensor, right: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    left = torch.nan_to_num(left, nan=0.0, posinf=0.0, neginf=0.0)
    right = torch.nan_to_num(right, nan=0.0, posinf=0.0, neginf=0.0)
    error = ((left - right) ** 2) * mask.to(left.dtype)
    return error.sum() / mask.sum().clamp_min(1)


def _rank_loss(
    mu: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    threshold: float = 0.10,
) -> torch.Tensor:
    mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    score_difference = mu.unsqueeze(2) - mu.unsqueeze(1)
    target_difference = target.unsqueeze(2) - target.unsqueeze(1)
    pair_mask = mask.unsqueeze(2) & mask.unsqueeze(1)
    pair_mask = pair_mask & (target_difference.abs() >= threshold)
    if not pair_mask.any():
        return mu.sum() * 0.0
    loss = nn.functional.softplus(-torch.sign(target_difference) * score_difference)
    return loss[pair_mask].mean()


def _soft_portfolio(
    score: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    cost: float,
    previous_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    batch = score.shape[0]
    weights = torch.zeros_like(score)
    for i in range(batch):
        valid_values = score[i][mask[i]]
        if len(valid_values) < 8:
            continue
        high = torch.quantile(valid_values.detach(), 0.8)
        low = torch.quantile(valid_values.detach(), 0.2)
        long_weight = nn.functional.relu(score[i] - high) * mask[i]
        short_weight = nn.functional.relu(low - score[i]) * mask[i]
        long_sum = long_weight.sum().clamp_min(1e-8)
        short_sum = short_weight.sum().clamp_min(1e-8)
        weights[i] = 0.5 * long_weight / long_sum - 0.5 * short_weight / short_sum
    gross = (weights * target).sum(dim=1)
    if previous_weights is None:
        previous = torch.cat(
            [torch.zeros_like(weights[:1]), weights[:-1]], dim=0
        )
    else:
        previous = torch.cat([previous_weights[None, :], weights[:-1]], dim=0)
    turnover = torch.abs(weights - previous).sum(dim=1)
    net = gross - float(cost) * turnover
    return net, weights, turnover


def predict(
    model: R2GraphOperatorTransformer,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    outputs = {
        "mu": [],
        "sigma": [],
        "prior": [],
        "got": [],
        "target": [],
        "target_mask": [],
            "trade_mask": [],
        "funding": [],
        "index": [],
        "funding_prediction": [],
    }
    with torch.inference_mode():
        for batch in loader:
            result = model(
                batch["local"].to(device),
                batch["state"].to(device),
                batch["graph"].to(device),
                batch["code1"].to(device),
                batch["code2"].to(device),
                batch["residual"].to(device),
                batch["node_mask"].to(device),
            )
            outputs["mu"].append(result["mu_scaled"].cpu().numpy())
            outputs["sigma"].append(torch.exp(0.5 * result["logvar_scaled"]).cpu().numpy())
            outputs["prior"].append(result["prior_scaled"].cpu().numpy())
            outputs["got"].append(result["got_residual"].cpu().numpy())
            outputs["target"].append(batch["target"].numpy())
            outputs["target_mask"].append(batch["target_mask"].numpy())
            outputs["trade_mask"].append(batch["trade_mask"].numpy())
            outputs["funding"].append(batch["funding"].numpy())
            outputs["index"].append(batch["index"].numpy())
            if "funding_prediction" in result:
                outputs["funding_prediction"].append(result["funding_prediction"].cpu().numpy())
    return {
        key: np.concatenate(value, axis=0)
        for key, value in outputs.items()
        if value
    }


def _economic_score(
    prediction: dict[str, np.ndarray],
    indices: np.ndarray,
    processed_dir: Path,
    primary_horizon: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    target = prediction["target"][:, :, primary_horizon]
    mask = prediction["target_mask"][:, :, primary_horizon]
    score_name = "mu"
    primary_score = prediction[score_name][:, :, primary_horizon]
    liquidity = np.load(processed_dir / "liquidity_5d.npy", mmap_mode="r")[indices]
    anchor_time = np.load(processed_dir / "anchor_time.npy", mmap_mode="r")[indices]
    portfolio = config["portfolio"]
    cost = (
        float(portfolio["fee_bps"])
        + float(portfolio["half_spread_bps"])
        + float(portfolio["impact_bps"])
    ) / 1e4
    previous = np.zeros(primary_score.shape[1])
    returns = []
    turnovers = []
    fractions = []
    dates = []
    use_lp = config["training"].get("lp_validation", False)
    if use_lp:
        pretrade = np.load(processed_dir / "pretrade_returns.npy", mmap_mode="r")[indices]
        scale = json.loads((processed_dir / "stats.json").read_text())["target_scale"][primary_horizon]
        decision_previous = previous.copy()
    for i, anchor in enumerate(indices):
        if use_lp:
            signals = {key: prediction[key][i:i+1] for key in ("mu", "funding_prediction", "trade_mask")}
            weights, _, status = lp_decide(signals, liquidity[i], decision_previous, config, scale)
            if not status["solved"]:
                raise RuntimeError(f"Validation LP failed: {status}")
            turnover = float(np.abs(weights - previous).sum())
            cash = -float(weights @ np.nan_to_num(prediction["funding"][i])) - cost * turnover
            settled = np.nan_to_num(target[i])
            net = float(weights @ settled) + cash
            marked = np.nan_to_num(pretrade[i])
            decision_previous = drift_weights(weights, marked, float(weights @ marked) + cash)
            previous = drift_weights(weights, settled, net)
            returns.append(net)
            turnovers.append(turnover)
            fractions.append(float(np.abs(weights).sum() / 2))
            dates.append(pd.Timestamp(int(anchor_time[i]), unit="ms", tz="UTC") + pd.Timedelta(minutes=10))
            continue
        # Select the diagnostic universe from decision-time liquidity only;
        # future-label availability cannot influence model selection.
        valid = prediction["trade_mask"][i] & np.isfinite(liquidity[i]) & np.isfinite(primary_score[i])
        valid_ids = np.flatnonzero(valid)
        if len(valid_ids) < 8:
            continue
        universe_size = min(int(portfolio["universe_size"]), len(valid_ids))
        universe = valid_ids[np.argsort(liquidity[i, valid_ids])[-universe_size:]]
        k = max(2, int(np.floor(len(universe) * float(portfolio["long_short_quantile"]))))
        order = universe[np.argsort(primary_score[i, universe])]
        short = order[:k]
        long = order[-k:]
        weights = np.zeros(primary_score.shape[1])
        weights[long] = 0.5 / k
        weights[short] = -0.5 / k
        turnover = float(np.abs(weights - previous).sum())
        fund_pnl = -float(weights @ np.nan_to_num(prediction["funding"][i]))
        asset_returns = np.nan_to_num(target[i])
        net = float(weights @ asset_returns) + fund_pnl - cost * turnover
        returns.append(net)
        turnovers.append(turnover)
        fractions.append(float(np.abs(weights).sum() / 2.0))
        dates.append(pd.Timestamp(int(anchor_time[i]), unit="ms", tz="UTC") + pd.Timedelta(minutes=5))
        previous = weights * (1.0 + asset_returns) / (1.0 + net)
    values = np.asarray(returns)
    if not len(values):
        return {"sharpe": 0.0, "mean_net_bp": 0.0, "coverage": 0.0}
    sharpe = float(values.mean() / max(values.std(), 1e-12) * np.sqrt(365.0))
    drawdown = np.cumprod(1.0 + values)
    drawdown = drawdown / np.maximum.accumulate(drawdown) - 1.0
    return {
        "intervals": int(len(values)),
        "mean_net_bp": float(values.mean() * 1e4),
        "net_vol_annual": float(values.std() * np.sqrt(365.0)),
        "sharpe": sharpe,
        "positive_fraction": float((values > 0).mean()),
        "mean_turnover": float(np.mean(turnovers)),
        "coverage": float((np.asarray(turnovers) > 0).mean()),
        "max_drawdown_proxy": float(drawdown.min()),
        "dates": [date.isoformat() for date in dates],
        "net_returns": values.tolist(),
    }


def _rank_ic(score: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    values = []
    for row_score, row_target, row_mask in zip(score, target, mask):
        ids = np.flatnonzero(row_mask & np.isfinite(row_score) & np.isfinite(row_target))
        if len(ids) < 8:
            continue
        score_rank = pd.Series(row_score[ids]).rank().to_numpy()
        target_rank = pd.Series(row_target[ids]).rank().to_numpy()
        if score_rank.std() < 1e-12 or target_rank.std() < 1e-12:
            continue
        values.append(float(np.corrcoef(score_rank, target_rank)[0, 1]))
    return float(np.mean(values)) if values else 0.0


def _drifted_weights(
    previous: torch.Tensor,
    asset_returns: torch.Tensor,
    period_net: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    returns = torch.nan_to_num(asset_returns, nan=0.0, posinf=0.0, neginf=0.0)
    equity_return = 1.0 + torch.as_tensor(period_net, device=previous.device)
    if not torch.isfinite(equity_return) or equity_return <= 0.0:
        raise ValueError("Invalid portfolio equity after settlement")
    return previous * (1.0 + returns) / equity_return


def _prediction_metrics(prediction: dict[str, np.ndarray]) -> dict[str, Any]:
    horizons = []
    for horizon in range(prediction["target"].shape[-1]):
        mask = prediction["target_mask"][:, :, horizon]
        score = prediction["mu"][:, :, horizon]
        target = prediction["target"][:, :, horizon]
        ic = _rank_ic(score, target, mask)
        mse = float(np.nanmean(((score - target)[mask] - 0.0) ** 2))
        horizons.append({"rank_ic": ic, "mse": mse, "valid_rows": int(mask.sum())})
    primary = horizons[len(horizons) // 2]
    return {
        "primary_rank_ic": primary["rank_ic"],
        "primary_mse": primary["mse"],
        "mean_rank_ic": float(np.mean([row["rank_ic"] for row in horizons])),
        "horizons": horizons,
    }


def _fold_metric(values: np.ndarray, reducer: str = "mean") -> float:
    if not len(values):
        return 0.0
    folds = np.array_split(values, min(3, len(values)))
    metrics = []
    for fold in folds:
        if not len(fold):
            continue
        if reducer == "mean":
            metrics.append(float(np.mean(fold)))
        else:
            metrics.append(float(np.mean(fold) / max(np.std(fold), 1e-12)))
    return float(np.median(metrics))


def train_staged_model(
    train_dataset: R2Dataset,
    validation_dataset: R2Dataset,
    indices: np.ndarray,
    model: R2GraphOperatorTransformer,
    config: dict[str, Any],
    run_dir: Path,
) -> tuple[R2GraphOperatorTransformer, dict[str, Any]]:
    seed = int(config["project"]["seed"])
    seed_everything(seed)
    device = torch.device(config["project"]["device"] if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    training = config["training"]
    primary = int(config["data"]["primary_horizon_index"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    processed_dir = Path(config["paths"]["processed_dir"])
    stats = json.loads((processed_dir / "stats.json").read_text(encoding="utf-8"))
    target_scale = torch.tensor(np.asarray(stats["target_scale"], dtype=np.float32), device=device)
    anchor_time = np.load(processed_dir / "anchor_time.npy", mmap_mode="r")
    initial_state = copy.deepcopy(model.state_dict())
    torch.save({"state_dict": initial_state, "seed": seed}, run_dir / "initial_model.pt")
    training_lp_retries = 0
    execution_cost = sum(float(config["portfolio"][key]) for key in ("fee_bps", "half_spread_bps", "impact_bps")) / 1e4
    history: list[dict[str, Any]] = []
    gradient_history: list[dict[str, Any]] = []
    component_history: list[dict[str, Any]] = []
    parameter_history: list[dict[str, Any]] = []
    global_epoch = 0
    stage_results: dict[str, Any] = {}

    stage_names = ("prediction", "economic_finetune")
    for stage_name in stage_names:
        stage_epochs = int(training[f"{stage_name}_epochs"])
        warmup = int(training.get("warmup_epochs", 3))
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(training[f"{stage_name}_learning_rate"]),
            weight_decay=float(training[f"{stage_name}_weight_decay"]),
        )
        if stage_name == "economic_finetune":
            train_indices = train_dataset.indices
            economic_indices = train_indices[
                pd.to_datetime(anchor_time[train_indices], unit="ms", utc=True).hour == 23
            ]
            if np.intersect1d(economic_indices, validation_dataset.indices).size:
                raise ValueError("Economic training overlaps validation")
            np.save(run_dir / "economic_train_indices.npy", economic_indices)
            economic_train_dataset = R2Dataset(
                processed_dir,
                economic_indices,
                primary,
                training=True,
            )
            stage_train_loader = DataLoader(
                economic_train_dataset,
                batch_size=int(training["batch_size"]),
                shuffle=False,
                num_workers=0,
            )
        else:
            stage_train_loader = train_loader
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: (
                min(1.0, (step + 1) / max(warmup, 1))
                if step < warmup
                else 0.5
                * (1.0 + np.cos(np.pi * (step - warmup) / max(stage_epochs - warmup, 1)))
            ),
        )
        horizon_weights = torch.tensor(
            training.get("horizon_loss_weights", [0.5, 0.75, 2.0, 0.75]),
            dtype=torch.float32,
            device=device,
        )
        horizon_weights = horizon_weights / horizon_weights.sum()
        rank_threshold = float(training.get("rank_threshold", 0.10))
        best_score = -float("inf")
        best_state = None
        best_stage_epoch = -1
        stale = 0
        stage_initial_state = copy.deepcopy(model.state_dict())
        torch.save(
            {"state_dict": stage_initial_state, "stage": stage_name},
            run_dir / f"{stage_name}_initial_model.pt",
        )
        for stage_epoch in range(1, stage_epochs + 1):
            global_epoch += 1
            model.train()
            losses = []
            component_epoch: dict[str, list[float]] = defaultdict(list)
            epoch_gradients: dict[str, dict[str, float]] = {}
            epoch_economic_rows = 0
            previous_weights: torch.Tensor | None = None
            last_realized_returns = torch.zeros(
                len(config["source"]["symbols"]), device=device
            )
            last_lp_net = torch.zeros((), device=device)
            execution_previous = torch.zeros_like(last_realized_returns)
            reject_epoch = False
            for batch in stage_train_loader:
                local = batch["local"].to(device)
                state = batch["state"].to(device)
                graph = batch["graph"].to(device)
                code1 = batch["code1"].to(device)
                code2 = batch["code2"].to(device)
                residual = batch["residual"].to(device)
                target = batch["target"].to(device)
                target_mask = batch["target_mask"].to(device)
                node_mask = batch["node_mask"].to(device)
                is_rebalance = batch["is_rebalance"].to(device)
                liquidity = batch["liquidity"].to(device)
                causal_trade_mask = batch["trade_mask"].to(device)
                funding = torch.nan_to_num(batch["funding"].to(device), nan=0.0)
                spo_gradient = None
                output = model(local, state, graph, code1, code2, residual, node_mask)
                normalized_target = torch.nan_to_num(target / target_scale[None, None, :])
                weighted_losses: dict[str, torch.Tensor] = {}
                horizon_values: dict[str, list[float]] = defaultdict(list)
                for component, weight_name in (
                    ("nll", f"{stage_name}_nll_weight"),
                    ("mse", f"{stage_name}_mse_weight"),
                    ("relative", f"{stage_name}_relative_weight"),
                    ("rank", f"{stage_name}_rank_weight"),
                ):
                    terms = []
                    for horizon in range(target.shape[-1]):
                        mask = target_mask[:, :, horizon]
                        mu = output["mu_scaled"][:, :, horizon]
                        normalized = normalized_target[:, :, horizon]
                        if component == "nll":
                            logvar = output["logvar_scaled"][:, :, horizon]
                            value = 0.5 * (
                                logvar + (normalized - mu).square() / torch.exp(logvar)
                            )[mask].mean()
                        elif component == "mse":
                            value = _masked_mse(mu, normalized, mask)
                        elif component == "relative":
                            mu_center = mu - (mu * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
                            target_center = normalized - (normalized * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
                            value = _masked_mse(mu_center, target_center, mask)
                        else:
                            value = _rank_loss(mu, normalized, mask, rank_threshold)
                        terms.append(value)
                        horizon_values[component].append(float(value.detach()))
                    weighted_losses[component] = torch.stack(terms) @ horizon_weights

                economic_loss = output["mu_scaled"].sum() * 0.0
                predicted_net = None
                funding_loss = output["mu_scaled"].sum() * 0.0
                if "funding_prediction" in output:
                    funding_loss = (
                        nn.functional.smooth_l1_loss(
                            output["funding_prediction"],
                            funding,
                            reduction="mean",
                        )
                        * 1e4
                    )
                    if model.conditional_fusion:
                        valid_cost = node_mask & torch.isfinite(batch["funding"].to(device))
                        funding_loss = 100 * nn.functional.smooth_l1_loss(
                            output["funding_prediction"][valid_cost], funding[valid_cost], beta=.0003
                        )
                    weighted_losses["funding"] = funding_loss
                if stage_name == "economic_finetune" and bool(is_rebalance.any()):
                    epoch_economic_rows += int(is_rebalance.sum().item())
                    economic_score_rows = []
                    economic_weights_rows = []
                    trade_masks = []
                    spo_decision_rows = []
                    spo_tradable_rows = []
                    spo_forced_zero_rows = []
                    spo_turnover_caps = []
                    universe_size = min(int(config["portfolio"]["universe_size"]), target.shape[1])
                    spo_previous_weights = (
                        previous_weights.clone()
                        if previous_weights is not None
                        else torch.zeros(target.shape[1], device=target.device)
                    )
                    for row in torch.nonzero(is_rebalance, as_tuple=False).reshape(-1):
                        # Decision-time market availability only; label_mask
                        # can never select the tradable universe.
                        base_mask = causal_trade_mask[row]
                        candidate_ids = torch.nonzero(base_mask, as_tuple=False).reshape(-1)
                        ranked_ids = candidate_ids[torch.argsort(liquidity[row, candidate_ids], descending=True)]
                        top_ids = ranked_ids[:universe_size]
                        trade_mask = torch.zeros_like(base_mask)
                        trade_mask[top_ids] = True
                        drifted_previous = _drifted_weights(
                            spo_previous_weights,
                            last_realized_returns,
                            last_lp_net,
                        )
                        prior_nonzero = drifted_previous.abs() > 1e-10
                        retained = trade_mask.clone()
                        buffer = int(config["portfolio"].get("universe_retain_buffer", 0))
                        if buffer:
                            retained[ranked_ids[:universe_size + buffer]] = True
                        spo_tradable = trade_mask | prior_nonzero
                        spo_forced_zero = prior_nonzero & ~retained
                        row_score = output["mu_scaled"][row, :, primary]
                        row_target = torch.nan_to_num(target[row, :, primary])
                        high = torch.quantile(row_score[trade_mask].detach(), 0.8)
                        low = torch.quantile(row_score[trade_mask].detach(), 0.2)
                        long_weight = nn.functional.relu(row_score - high) * trade_mask
                        short_weight = nn.functional.relu(low - row_score) * trade_mask
                        long_sum = long_weight.sum().clamp_min(1e-8)
                        short_sum = short_weight.sum().clamp_min(1e-8)
                        weights = 0.5 * long_weight / long_sum - 0.5 * short_weight / short_sum
                        gross = (weights * row_target).sum()
                        economic_score_rows.append(gross)
                        economic_weights_rows.append(weights)
                        trade_masks.append(trade_mask)
                        if "funding_prediction" in output:
                            predicted_price_row = output["mu_scaled"][row, :, primary] * target_scale[primary]
                            predicted_net_row = predicted_price_row - output["funding_prediction"][row]
                            inputs = (
                                predicted_net_row.detach().cpu().numpy(),
                                drifted_previous.detach().cpu().numpy(),
                                spo_tradable.detach().cpu().numpy(),
                                float(config["portfolio"]["max_asset_weight"]),
                                float(config["portfolio"]["max_gross"]),
                                0.0,
                                float(training["economic_cost"]),
                            )
                            forced = spo_forced_zero.detach().cpu().numpy()
                            cap = float(training.get("spo_max_turnover", 0.75))
                            decision = optimize_portfolio(*inputs, cap, forced)
                            retry_cap = float(training.get("spo_feasible_max_turnover", cap))
                            if not decision.solved and decision.status.startswith("2:") and retry_cap > cap:
                                training_lp_retries += 1
                                cap = retry_cap
                                decision = optimize_portfolio(*inputs, cap, forced)
                            if not decision.solved:
                                raise RuntimeError(f"Training LP failed: {decision.status}")
                            spo_turnover_caps.append(cap)
                            lp_weights = torch.from_numpy(decision.weights).to(device)
                        else:
                            lp_weights = drifted_previous
                        spo_decision_rows.append(drifted_previous)
                        spo_tradable_rows.append(spo_tradable)
                        spo_forced_zero_rows.append(spo_forced_zero)
                        # Carry the actual post-decision LP target weights, not
                        # the diagnostic soft long/short economic weights.
                        spo_previous_weights = lp_weights.clone().detach()
                        # Mark the old book at decision time, then settle at the later fill.
                        last_realized_returns = torch.nan_to_num(batch["pretrade"][row].to(device))
                        lp_turnover = torch.abs(lp_weights - execution_previous).sum()
                        cash = -(lp_weights * funding[row]).sum() - execution_cost * lp_turnover
                        last_lp_net = (lp_weights * last_realized_returns).sum() + cash
                        settled = torch.nan_to_num(target[row, :, primary])
                        execution_previous = _drifted_weights(
                            lp_weights, settled, (lp_weights * settled).sum() + cash
                        )
                    economic_weights = torch.stack(economic_weights_rows)
                    trade_mask = torch.stack(trade_masks)
                    entering_weights = torch.stack(spo_decision_rows)
                    previous = entering_weights
                    turnover = torch.abs(economic_weights - previous).sum(dim=1)
                    net = torch.stack(economic_score_rows) - float(training["economic_cost"]) * turnover
                    net = net - (economic_weights * funding[is_rebalance]).sum(dim=1)
                    economic_loss = (
                        -net.mean()
                        / 0.01
                        * float(training.get(f"{stage_name}_economic_weight", 1.0))
                    )
                    previous_weights = spo_previous_weights.clone().detach()
                    spo_previous_weights_for_oracle = torch.stack(spo_decision_rows)
                    spo_tradable_mask = torch.stack(spo_tradable_rows)
                    spo_forced_zero_mask = torch.stack(spo_forced_zero_rows)
                    spo_previous = spo_previous_weights_for_oracle
                    spo_loss = output["mu_scaled"].sum() * 0.0
                    spo_gradient = None
                    if "funding_prediction" in output:
                        predicted_price = output["mu_scaled"][:, :, primary] * target_scale[primary]
                        predicted_net = predicted_price - output["funding_prediction"]
                        realized_net = torch.nan_to_num(target[:, :, primary] - funding)
                        spo_loss, spo_gradient = spo_plus_value_and_gradient(
                            predicted_net[is_rebalance],
                            realized_net[is_rebalance],
                            spo_previous,
                            spo_tradable_mask,
                            float(config["portfolio"]["max_asset_weight"]),
                            float(config["portfolio"]["max_gross"]),
                            float(training["economic_cost"]),
                            spo_turnover_caps,
                            spo_forced_zero_mask,
                        )

                component_losses = {**weighted_losses, "economic": economic_loss}
                if spo_gradient is not None:
                    component_losses["spo"] = (
                        SPOPlusSurrogate.apply(predicted_net, spo_loss, spo_gradient).mean()
                        * float(training.get("spo_weight", 0.0))
                    )
                if stage_name == "prediction":
                    del component_losses["economic"]
                if stage_name == "prediction" and stage_epoch == 1 and len(component_history) < 40 and not (training.get("daily_warm_start") and run_dir.name.startswith("update_")):
                    for name, loss in component_losses.items():
                        if name == "spo":
                            continue
                        model.zero_grad(set_to_none=True)
                        loss.backward(retain_graph=True)
                        preclip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0e12))
                        module_rows = []
                        for module_name, parameter in model.named_parameters():
                            if parameter.grad is None:
                                continue
                            module_rows.append(
                                {
                                    "module": module_name,
                                    "l2": float(parameter.grad.square().sum().sqrt()),
                                }
                            )
                        module_rows.sort(key=lambda row: row["l2"], reverse=True)
                        postclip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["grad_clip"])))
                        component_history.append(
                            {
                                "stage": stage_name,
                                "loss": name,
                                "value": float(loss.detach()),
                                "preclip_global_l2": preclip,
                                "postclip_global_l2": postclip,
                                "top_module": module_rows[0]["module"] if module_rows else "",
                                "top_module_l2": module_rows[0]["l2"] if module_rows else 0.0,
                            }
                        )
                    model.zero_grad(set_to_none=True)

                loss = sum(component_losses.values())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                preclip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0e12))
                if not np.isfinite(preclip) or not torch.isfinite(loss):
                    if best_state is None:
                        raise FloatingPointError(f"No valid {stage_name} checkpoint before nonfinite step")
                    # Discard the entire partial epoch, never step on invalid gradients.
                    write_json(run_dir / "nonfinite_step.json", {
                        "stage": stage_name, "epoch": stage_epoch, "batch": len(losses) + 1,
                        "loss": str(float(loss.detach())), "gradient_norm": str(preclip),
                        "restored_epoch": best_stage_epoch,
                    })
                    reject_epoch = True
                    break
                postclip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["grad_clip"])))
                for name, parameter in model.named_parameters():
                    if parameter.grad is None:
                        continue
                    values = parameter.grad.detach()
                    entry = epoch_gradients.setdefault(name, {"l2": 0.0, "nonzero": 0.0, "elements": 0.0})
                    entry["l2"] += values.square().sum().sqrt()
                    entry["nonzero"] += (values.abs() > 1e-12).sum()
                    entry["elements"] += float(values.numel())
                optimizer.step()
                losses.append(float(loss.detach()))
                for name, value in weighted_losses.items():
                    component_epoch[name].append(float(value.detach()))
                if stage_name == "economic_finetune":
                    component_epoch["economic"].append(float(economic_loss.detach()))
                if "funding" in component_losses:
                    component_epoch["funding"].append(float(component_losses["funding"].detach()))
                if "spo" in component_losses:
                    component_epoch["spo"].append(float(component_losses["spo"].detach()))

            if reject_epoch:
                break
            validation_prediction = predict(model, validation_loader, device)
            prediction_metrics = _prediction_metrics(validation_prediction)
            primary_ics = np.asarray(
                [
                    _rank_ic(
                    validation_prediction["mu"][row : row + 1, :, primary][0],
                    validation_prediction["target"][row : row + 1, :, primary][0],
                    validation_prediction["target_mask"][row : row + 1, :, primary][0],
                    )
                    for row in range(len(validation_prediction["target"]))
                ],
                dtype=float,
            )
            prediction_score = (
                prediction_metrics["primary_rank_ic"]
                + 0.5 * prediction_metrics["mean_rank_ic"]
                + 0.25 * _fold_metric(primary_ics)
            )
            if stage_name == "prediction":
                score = 10.0 * prediction_score
            else:
                economic_score = _economic_score(
                    validation_prediction,
                    indices,
                    processed_dir,
                    primary,
                    config,
                )
                net_values = np.asarray(economic_score.get("net_returns", []), dtype=float)
                fold_sharpes = []
                for fold in np.array_split(net_values, min(3, len(net_values))):
                    if len(fold):
                        fold_sharpes.append(float(np.mean(fold) / max(np.std(fold), 1e-12) * np.sqrt(365.0)))
                economic_part = (
                    economic_score["sharpe"]
                    + 0.02 * economic_score["mean_net_bp"]
                    + 0.25 * float(np.median(fold_sharpes))
                    - 0.5 * max(0.0, -economic_score["mean_net_bp"])
                    - 0.10 * economic_score["mean_turnover"]
                )
                score = economic_part + 10.0 * prediction_score
            row = {
                "global_epoch": global_epoch,
                "stage": stage_name,
                "stage_epoch": stage_epoch,
                "train_loss": float(np.mean(losses)),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "prediction_rank_ic": prediction_metrics["primary_rank_ic"],
                "prediction_mean_rank_ic": prediction_metrics["mean_rank_ic"],
                "prediction_mse": prediction_metrics["primary_mse"],
                "selection_score": score,
                "economic_rebalance_rows": epoch_economic_rows,
                "nll_loss": float(np.mean(component_epoch["nll"])),
                "mse_loss": float(np.mean(component_epoch["mse"])),
                "relative_loss": float(np.mean(component_epoch["relative"])),
                "rank_loss": float(np.mean(component_epoch["rank"])),
                "funding_loss": float(np.mean(component_epoch["funding"])) if component_epoch["funding"] else 0.0,
                "spo_loss": float(np.mean(component_epoch["spo"]))
                if component_epoch["spo"]
                else 0.0,
                "economic_loss": float(np.mean(component_epoch["economic"])) if component_epoch["economic"] else 0.0,
                "validation_sharpe": economic_score.get("sharpe") if stage_name == "economic_finetune" else None,
                "validation_mean_net_bp": economic_score.get("mean_net_bp") if stage_name == "economic_finetune" else None,
                "validation_turnover": economic_score.get("mean_turnover") if stage_name == "economic_finetune" else None,
                "at": utc_now(),
            }
            history.append(row)
            print(row, flush=True)
            scheduler.step()
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "stage": stage_name,
                    "epoch": global_epoch,
                },
                run_dir / f"checkpoint_epoch_{global_epoch:03d}.pt",
            )
            for name, values in epoch_gradients.items():
                gradient_history.append(
                    {
                        "global_epoch": global_epoch,
                        "stage": stage_name,
                        "module": name,
                        "mean_l2": float(values["l2"]),
                        "nonzero_fraction": float(values["nonzero"]) / max(values["elements"], 1.0),
                    }
                )
            parameter_history.append(
                {
                    "global_epoch": global_epoch,
                    "stage": stage_name,
                    "max_relative_change_from_stage_start": max(
                        float((parameter.detach() - stage_initial_state[name].to(parameter.device)).abs().max())
                        / max(float(stage_initial_state[name].detach().abs().max()), 1e-8)
                        for name, parameter in model.named_parameters()
                    ),
                }
            )
            if score > best_score + 1e-6:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                best_stage_epoch = stage_epoch
                stale = 0
            else:
                stale += 1
                if stale >= int(training[f"{stage_name}_patience"]):
                    break
        if best_state is None:
            raise RuntimeError(f"Stage produced no checkpoint: {stage_name}")
        model.load_state_dict(best_state)
        suffix = "stage1" if stage_name == "prediction" else "stage2"
        torch.save({"state_dict": best_state, "best_epoch": best_stage_epoch}, run_dir / f"{suffix}_best_model.pt")
        stage_results[stage_name] = {
            "best_stage_epoch": best_stage_epoch,
            "best_selection_score": best_score,
            "epochs_ran": len([row for row in history if row["stage"] == stage_name]),
        }

    final_state = copy.deepcopy(model.state_dict())
    torch.save({"state_dict": best_state, "best_epoch": best_stage_epoch}, run_dir / "model.pt")
    torch.save({"state_dict": best_state, "best_epoch": best_stage_epoch}, run_dir / "best_model.pt")
    torch.save({"state_dict": final_state}, run_dir / "final_model.pt")
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    pd.DataFrame(gradient_history).to_csv(run_dir / "gradient_history.csv", index=False)
    pd.DataFrame(component_history).to_csv(run_dir / "component_gradient_history.csv", index=False)
    pd.DataFrame(parameter_history).to_csv(run_dir / "parameter_history.csv", index=False)
    return model, {
        "best_epoch": stage_results["economic_finetune"]["best_stage_epoch"],
        "epochs_ran": len(history),
        "training_lp_retries": training_lp_retries,
        "device": str(device),
        "history": history,
        "stage_results": stage_results,
        "seed_called_before_model_initialization": True,
        "checkpoint_files": [
            "initial_model.pt",
            "prediction_initial_model.pt",
            "stage1_best_model.pt",
            "economic_finetune_initial_model.pt",
            "stage2_best_model.pt",
            "final_model.pt",
        ],
    }


def train_model(
    train_dataset: R2Dataset,
    validation_dataset: R2Dataset,
    indices: np.ndarray,
    model: R2GraphOperatorTransformer,
    config: dict[str, Any],
    run_dir: Path,
) -> tuple[R2GraphOperatorTransformer, dict[str, Any]]:
    seed = int(config["project"]["seed"])
    seed_everything(seed)
    device = torch.device(config["project"]["device"] if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    training = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    warmup_epochs = int(training.get("warmup_epochs", 3))
    total_epochs = int(training["epochs"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / max(warmup_epochs, 1))
            if step < warmup_epochs
            else 0.5
            * (1.0 + np.cos(np.pi * (step - warmup_epochs) / max(total_epochs - warmup_epochs, 1)))
        ),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        # Preserve decision-time order so turnover is measured between actual
        # neighboring portfolio states.
        shuffle=False,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    stats = json.loads(
        (Path(config["paths"]["processed_dir"]) / "stats.json").read_text(
            encoding="utf-8"
        )
    )
    target_scale = torch.tensor(
        np.asarray(stats["target_scale"], dtype=np.float32),
        device=device,
    )
    primary = int(config["data"]["primary_horizon_index"])
    history = []
    gradient_history: list[dict[str, Any]] = []
    parameter_history: list[dict[str, Any]] = []
    initial_state = copy.deepcopy(model.state_dict())
    torch.save({"state_dict": initial_state, "seed": seed}, run_dir / "initial_model.pt")
    best_score = -float("inf")
    best_state = None
    best_epoch = -1
    stale = 0
    previous_weights: torch.Tensor | None = None
    horizon_weights = torch.tensor(
        training.get("horizon_loss_weights", [0.5, 0.75, 2.0, 0.75]),
        dtype=torch.float32,
        device=device,
    )
    horizon_weights = horizon_weights / horizon_weights.sum()
    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        losses = []
        epoch_gradients: dict[str, dict[str, float]] = {}
        previous_weights = None
        epoch_economic_rows = 0
        for batch in train_loader:
            local = batch["local"].to(device)
            state = batch["state"].to(device)
            graph = batch["graph"].to(device)
            code1 = batch["code1"].to(device)
            code2 = batch["code2"].to(device)
            residual = batch["residual"].to(device)
            target = batch["target"].to(device)
            target_mask = batch["target_mask"].to(device)
            node_mask = batch["node_mask"].to(device)
            is_rebalance = batch["is_rebalance"].to(device)
            funding = torch.nan_to_num(
                batch["funding"].to(device), nan=0.0, posinf=0.0, neginf=0.0
            )
            output = model(local, state, graph, code1, code2, residual, node_mask)
            normalized_target = torch.nan_to_num(
                target / target_scale[None, None, :],
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            nll_terms = []
            mse_terms = []
            relative_terms = []
            rank_terms = []
            for horizon in range(target.shape[-1]):
                mask = target_mask[:, :, horizon]
                mu = output["mu_scaled"][:, :, horizon]
                logvar = output["logvar_scaled"][:, :, horizon]
                normalized = normalized_target[:, :, horizon]
                nll = 0.5 * (
                    logvar
                    + (normalized - mu).square() / torch.exp(logvar)
                )
                nll_terms.append(nll[mask].mean())
                mse_terms.append(_masked_mse(mu, normalized, mask))
                relative_terms.append(
                    _masked_mse(
                        mu - (mu * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True).clamp_min(1),
                        normalized
                        - (normalized * mask).sum(dim=1, keepdim=True)
                        / mask.sum(dim=1, keepdim=True).clamp_min(1),
                        mask,
                    )
                )
                rank_terms.append(_rank_loss(mu, normalized, mask))
            nll = torch.stack(nll_terms) @ horizon_weights
            mse = torch.stack(mse_terms) @ horizon_weights
            relative = torch.stack(relative_terms) @ horizon_weights
            rank = torch.stack(rank_terms) @ horizon_weights
            if bool(is_rebalance.any()):
                epoch_economic_rows += int(is_rebalance.sum().item())
                economic, weights, turnover = _soft_portfolio(
                    output["mu_scaled"][is_rebalance, :, primary],
                    target[is_rebalance, :, primary],
                    target_mask[is_rebalance, :, primary],
                    float(training["economic_cost"]),
                    previous_weights,
                )
                economic = economic - (
                    weights * funding[is_rebalance]
                ).sum(dim=1)
                economic_loss = -economic.mean() / 0.01
                previous_weights = weights[-1].detach()
            else:
                economic_loss = output["mu_scaled"].sum() * 0.0
            funding_loss = output["mu_scaled"].sum() * 0.0
            if "funding_prediction" in output:
                funding_loss = (
                    nn.functional.smooth_l1_loss(
                        output["funding_prediction"], funding, reduction="mean"
                    )
                    * 1e4
                )
            loss = (
                float(training["nll_weight"]) * nll
                + float(training["mse_weight"]) * mse
                + float(training["relative_weight"]) * relative
                + float(training["rank_weight"]) * rank
                + float(training["economic_weight"]) * economic_loss
                + float(training.get("funding_weight", 0.0)) * funding_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue
                values = parameter.grad.detach()
                entry = epoch_gradients.setdefault(
                    name, {"l2": 0.0, "nonzero": 0.0, "elements": 0.0}
                )
                entry["l2"] += float(values.square().sum().sqrt())
                entry["nonzero"] += float((values.abs() > 1e-12).sum())
                entry["elements"] += float(values.numel())
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["grad_clip"]))
            optimizer.step()
            losses.append(float(loss.detach()))
        validation_prediction = predict(model, validation_loader, device)
        economic_score = _economic_score(
            validation_prediction,
            indices,
            Path(config["paths"]["processed_dir"]),
            primary,
            config,
        )
        net_values = np.asarray(economic_score.get("net_returns", []), dtype=float)
        folds = np.array_split(net_values, min(3, len(net_values))) if len(net_values) else []
        fold_scores = [
            float(np.mean(fold) / max(np.std(fold), 1e-12) * np.sqrt(365.0))
            for fold in folds if len(fold)
        ]
        score = (
            economic_score["sharpe"]
            + 0.02 * economic_score["mean_net_bp"]
            + 0.25 * (float(np.median(fold_scores)) if fold_scores else 0.0)
            - 0.5 * max(0.0, -economic_score["mean_net_bp"])
            - 0.10 * economic_score["mean_turnover"]
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_sharpe": economic_score["sharpe"],
            "validation_mean_net_bp": economic_score["mean_net_bp"],
            "validation_positive_fraction": economic_score["positive_fraction"],
            "validation_turnover": economic_score["mean_turnover"],
            "selection_score": score,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "economic_rebalance_rows": epoch_economic_rows,
            "validation_fold_sharpes": fold_scores,
            "at": utc_now(),
        }
        history.append(row)
        print(row, flush=True)
        scheduler.step()
        torch.save(
            {
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
            },
            run_dir / f"checkpoint_epoch_{epoch:03d}.pt",
        )
        for name, values in epoch_gradients.items():
            gradient_history.append(
                {
                    "epoch": epoch,
                    "module": name,
                    "mean_l2": values["l2"],
                    "nonzero_fraction": values["nonzero"] / max(values["elements"], 1.0),
                }
            )
        parameter_history.append(
            {
                "epoch": epoch,
                "max_relative_change": max(
                    float((parameter.detach() - initial_state[name].to(parameter.device)).abs().max())
                    / max(float(initial_state[name].detach().abs().max()), 1e-8)
                    for name, parameter in model.named_parameters()
                ),
            }
        )
        if score > best_score + 1e-6:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= int(training["patience"]):
                break
    if best_state is None:
        raise RuntimeError("Training never produced an economic checkpoint")
    final_state = copy.deepcopy(model.state_dict())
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
    torch.save({"state_dict": best_state, "best_epoch": best_epoch}, run_dir / "best_model.pt")
    torch.save({"state_dict": final_state, "final_epoch": len(history)}, run_dir / "final_model.pt")
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    pd.DataFrame(gradient_history).to_csv(run_dir / "gradient_history.csv", index=False)
    pd.DataFrame(parameter_history).to_csv(run_dir / "parameter_history.csv", index=False)
    return model, {
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "epochs_ran": len(history),
        "device": str(device),
        "history": history,
        "seed_called_before_model_initialization": True,
        "checkpoint_files": ["initial_model.pt", "best_model.pt", "final_model.pt"],
    }

