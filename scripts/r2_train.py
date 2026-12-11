from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fingot.llm_ops import load_program
from fingot.r2_model import R2GraphOperatorTransformer
from fingot.r2_training import R2Dataset, _economic_score, predict, train_model, train_staged_model
from fingot.utils import load_config, read_json, seed_everything, sha256_file, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2.yaml")
    parser.add_argument("--program", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(int(config["project"]["seed"]))
    if args.epochs is not None:
        config["training"]["epochs"] = int(args.epochs)
    processed = Path(config["paths"]["processed_dir"])
    stats = read_json(processed / "stats.json")
    tokenizer = read_json(processed / "tokenizer.json")
    program = load_program(args.program)
    train_indices = np.load(processed / "train_indices.npy")
    validation_indices = np.load(processed / "validation_indices.npy")
    primary = int(config["data"]["primary_horizon_index"])
    train_dataset = R2Dataset(processed, train_indices, primary, training=True)
    validation_dataset = R2Dataset(processed, validation_indices, primary, training=False)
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
        dropout=float(config["model"]["dropout"]),
        operator_dim=int(config["model"]["operator_dim"]),
        horizons=int(config["model"]["horizon_count"]),
        residual_gate_init=float(config["model"]["residual_gate_init"]),
        residual_scale_max=float(config["model"]["residual_scale_max"]),
        state_width=int(config["model"].get("state_width", 16)),
        dynamic_iterations=int(config["model"].get("dynamic_iterations", 1)),
        predict_funding=bool(config["model"].get("predict_funding", False)),
    )
    run_dir = Path(config["paths"]["runs_dir"]) / args.run_name
    if run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    torch.save({"state_dict": model.state_dict()}, run_dir / "initial_model.pt")
    if bool(config["training"].get("staged_training", False)):
        model, training = train_staged_model(
            train_dataset,
            validation_dataset,
            validation_indices,
            model,
            config,
            run_dir,
        )
    else:
        model, training = train_model(
            train_dataset,
            validation_dataset,
            validation_indices,
            model,
            config,
            run_dir,
        )
    device = torch.device(training["device"])
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    prediction = predict(model, validation_loader, device)
    economic = _economic_score(
        prediction,
        validation_indices,
        processed,
        primary,
        config,
    )
    prior_economic = _economic_score(
        {**prediction, "mu": prediction["prior"]},
        validation_indices,
        processed,
        primary,
        config,
    )
    np.savez_compressed(
        run_dir / "validation_predictions.npz",
        indices=validation_indices,
        **prediction,
    )
    # Store a compact symbol-level frame for diagnostics.
    anchor_time = np.load(processed / "anchor_time.npy", mmap_mode="r")[validation_indices]
    rows = []
    for i, timestamp in enumerate(anchor_time):
        for j, symbol in enumerate(stats["symbols"]):
            rows.append(
                {
                    "timestamp": pd.Timestamp(int(timestamp), unit="ms", tz="UTC"),
                    "symbol": symbol,
                    "mu_24h": float(prediction["mu"][i, j, primary]),
                    "prior_24h": float(prediction["prior"][i, j, primary]),
                    "got_24h": float(prediction["got"][i, j, primary]),
                    "target_24h": float(prediction["target"][i, j, primary]),
                    "valid": bool(prediction["target_mask"][i, j, primary]),
                }
            )
    pd.DataFrame(rows).to_parquet(run_dir / "validation_predictions.parquet", index=False)
    write_json(run_dir / "validation_economics.json", economic)
    write_json(run_dir / "validation_prior_economics.json", prior_economic)
    write_json(run_dir / "training.json", training)
    write_json(
        run_dir / "metadata.json",
        {
            "created_at": utc_now(),
            "program": str(Path(args.program).resolve()),
            "program_sha256": program.sha256,
            "model_sha256": sha256_file(run_dir / "model.pt"),
            "architecture": model.architecture_summary(),
            "validation_economics": economic,
            "validation_prior_economics": prior_economic,
            "holdout_used_for_training_or_selection": False,
        },
    )
    shutil.copy2(args.program, run_dir / "operator_program.json")
    print(json.dumps({"full": economic, "prior": prior_economic}, indent=2), flush=True)


if __name__ == "__main__":
    main()

