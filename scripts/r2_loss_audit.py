from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from fingot.llm_ops import load_program
from fingot.r2_model import R2GraphOperatorTransformer
from fingot.r2_training import R2Dataset, _masked_mse, _rank_loss, _soft_portfolio
from fingot.utils import load_config, read_json


def _component_grad_norms(model: nn.Module) -> list[dict[str, float]]:
    rows = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        value = parameter.grad.detach()
        rows.append(
            {
                "module": name,
                "l2": float(value.square().sum().sqrt()),
                "max_abs": float(value.abs().max()),
                "nonzero_fraction": float((value.abs() > 1e-12).float().mean()),
            }
        )
    rows.sort(key=lambda row: row["l2"], reverse=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="best_model.pt")
    parser.add_argument("--batches", type=int, default=64)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = load_config("configs/r2.yaml")
    processed = Path(config["paths"]["processed_dir"])
    stats = read_json(processed / "stats.json")
    tokenizer = read_json(processed / "tokenizer.json")
    run_dir = Path(args.run)
    program = load_program(run_dir / "operator_program.json")
    train_indices = np.load(processed / "train_indices.npy")
    anchor_time = pd.to_datetime(
        np.load(processed / "anchor_time.npy", mmap_mode="r")[train_indices],
        unit="ms",
        utc=True,
    )
    dense_ids = np.flatnonzero(anchor_time.hour != 23)
    economic_ids = np.flatnonzero(anchor_time.hour == 23)
    audit_ids = np.concatenate(
        [
            dense_ids[: max(0, args.batches * 8)],
            economic_ids[: max(0, args.batches * 2)],
        ]
    )
    dataset = R2Dataset(processed, train_indices[audit_ids], 2, training=True)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    model = R2GraphOperatorTransformer(
        node_dim=len(stats["state_features"]),
        edge_dim=len(stats["edge_features"]),
        residual_dim=len(stats["state_features"]),
        local_dim=len(stats["local_features"]),
        codebook_1=int(tokenizer["codebook_1"]),
        codebook_2=int(tokenizer["codebook_2"]),
        program=program,
        local_mean=torch.tensor(stats["local_mean"]),
        local_scale=torch.tensor(stats["local_scale"]),
        state_mean=torch.tensor(stats["state_mean"]),
        state_scale=torch.tensor(stats["state_scale"]),
        edge_mean=torch.tensor(stats["edge_mean"]),
        edge_scale=torch.tensor(stats["edge_scale"]),
        hidden_dim=int(config["model"]["hidden_dim"]),
        temporal_layers=int(config["model"]["temporal_layers"]),
        global_layers=int(config["model"]["global_layers"]),
        heads=int(config["model"]["attention_heads"]),
        dropout=0.0,
        operator_dim=int(config["model"]["operator_dim"]),
        horizons=int(config["model"]["horizon_count"]),
        residual_gate_init=float(config["model"]["residual_gate_init"]),
        residual_scale_max=float(config["model"]["residual_scale_max"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(run_dir / args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    target_scale = torch.tensor(np.asarray(stats["target_scale"], dtype=np.float32), device=device)
    horizon_weights = torch.tensor(
        config["training"]["horizon_loss_weights"], dtype=torch.float32, device=device
    )
    horizon_weights = horizon_weights / horizon_weights.sum()
    records = []
    batch_id = 0
    for batch in loader:
        local = batch["local"].to(device)
        state = batch["state"].to(device)
        graph = batch["graph"].to(device)
        code1 = batch["code1"].to(device)
        code2 = batch["code2"].to(device)
        residual = batch["residual"].to(device)
        node_mask = batch["node_mask"].to(device)
        target = batch["target"].to(device)
        target_mask = batch["target_mask"].to(device)
        is_rebalance = batch["is_rebalance"].to(device)
        funding = torch.nan_to_num(batch["funding"].to(device), nan=0.0)
        with torch.inference_mode(False):
            output = model(local, state, graph, code1, code2, residual, node_mask)
        normalized_target = torch.nan_to_num(target / target_scale[None, None, :])
        horizon_loss_values = defaultdict(dict)
        component_losses = {}
        for component in ("nll", "mse", "relative", "rank"):
            values = []
            for horizon in range(target.shape[-1]):
                mask = target_mask[:, :, horizon]
                mu = output["mu_scaled"][:, :, horizon]
                normalized = normalized_target[:, :, horizon]
                if component == "nll":
                    logvar = output["logvar_scaled"][:, :, horizon]
                    value = (
                        0.5
                        * (
                            logvar
                            + (normalized - mu).square() / torch.exp(logvar)
                        )[mask].mean()
                    )
                elif component == "mse":
                    value = _masked_mse(mu, normalized, mask)
                elif component == "relative":
                    mu_center = mu - (mu * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
                    target_center = (
                        normalized
                        - (normalized * mask).sum(1, keepdim=True)
                        / mask.sum(1, keepdim=True).clamp_min(1)
                    )
                    value = _masked_mse(mu_center, target_center, mask)
                else:
                    value = _rank_loss(mu, normalized, mask)
                values.append(value)
                horizon_loss_values[component][horizon] = float(value.detach())
            component_losses[component] = torch.stack(values) @ horizon_weights

        if bool(is_rebalance.any()):
            economic, economic_weights, turnover = _soft_portfolio(
                output["mu_scaled"][is_rebalance, :, 2],
                target[is_rebalance, :, 2],
                target_mask[is_rebalance, :, 2],
                float(config["training"]["economic_cost"]),
            )
            economic = economic - (economic_weights * funding[is_rebalance]).sum(dim=1)
            economic_loss = -economic.mean() / 0.01
            component_losses["economic"] = economic_loss

        for name, loss in component_losses.items():
            model.zero_grad(set_to_none=True)
            loss.backward(retain_graph=True)
            preclip = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0e12)
            )
            module_grads = _component_grad_norms(model)
            postclip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            records.append(
                {
                    "batch": batch_id,
                    "loss": name,
                    "value": float(loss.detach()),
                    "preclip_global_l2": preclip,
                    "postclip_global_l2": postclip,
                    "top_modules": module_grads[:8],
                }
            )
        model.zero_grad(set_to_none=True)
        batch_id += 1
        if batch_id >= args.batches:
            break

    frame = pd.DataFrame(
        [
            {key: value for key, value in row.items() if key != "top_modules"}
            for row in records
        ]
    )
    summary = frame.groupby("loss").agg(
        batches=("value", "size"),
        mean_value=("value", "mean"),
        median_value=("value", "median"),
        mean_preclip_l2=("preclip_global_l2", "mean"),
        median_preclip_l2=("preclip_global_l2", "median"),
        mean_postclip_l2=("postclip_global_l2", "mean"),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output.with_suffix(".csv"), index=False)
    payload = {
        "run": str(run_dir),
        "checkpoint": args.checkpoint,
        "batches_audited": int(batch_id),
        "loss_units": {
            "nll": "normalized target standard deviations",
            "mse": "normalized target variance",
            "relative": "normalized cross-sectional variance",
            "rank": "softplus pairwise ranking",
            "economic": "negative 24h portfolio return scaled to percent units",
        },
        "summary": json.loads(summary.to_json(orient="index")),
        "records": records,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
