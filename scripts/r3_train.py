from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fingot.r3_eval import FastEconomicEvaluator
from fingot.r3_model import R3JointOperatorTransformer
from fingot.r3_operators import DiscreteContinuousOperator
from fingot.r3_training import (
    R3DailyDataset,
    _actual_economics,
    predict,
    train_model,
)
from fingot.utils import (
    PROJECT_ROOT,
    load_config,
    read_json,
    seed_everything,
    sha256_file,
    utc_now,
    write_json,
)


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
        config["training"]["r3_epochs"] = int(args.epochs)
    processed = Path(config["paths"]["processed_dir"])
    stats = read_json(processed / "stats.json")
    tokenizer = read_json(processed / "tokenizer.json")
    payload = read_json(args.program)
    program = DiscreteContinuousOperator.from_dict(payload["program"])
    evaluator = FastEconomicEvaluator(processed, config)
    all_daily = evaluator.daily
    dates = evaluator.dates
    train_indices = all_daily[
        (dates >= pd.Timestamp("2024-11-01", tz="UTC"))
        & (dates < pd.Timestamp("2026-04-01", tz="UTC"))
    ]
    validation_indices = all_daily[
        (dates >= pd.Timestamp("2026-04-01", tz="UTC"))
        & (dates < pd.Timestamp("2026-07-01", tz="UTC"))
    ]
    train_dataset = R3DailyDataset(processed, train_indices)
    validation_dataset = R3DailyDataset(processed, validation_indices)
    run_dir = PROJECT_ROOT / "artifacts" / "r3" / "runs" / args.run_name
    if run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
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
    model, training = train_model(
        model,
        train_dataset,
        validation_dataset,
        validation_indices,
        evaluator,
        config,
        run_dir,
    )
    device = torch.device(training.get("device", config["project"]["device"]))
    if not torch.cuda.is_available():
        device = torch.device("cpu")
    validation_prediction = predict(
        model,
        validation_dataset,
        device,
        int(config["training"].get("r3_batch_size", 32)),
    )
    economics = _actual_economics(
        evaluator,
        validation_prediction,
        validation_indices,
        use_final=True,
    )
    operator_economics = _actual_economics(
        evaluator,
        validation_prediction,
        validation_indices,
        use_final=False,
    )
    np.savez_compressed(
        run_dir / "validation_predictions.npz",
        **validation_prediction,
    )
    anchor_time = np.load(processed / "anchor_time.npy", mmap_mode="r")[
        validation_indices
    ]
    symbols = stats["symbols"]
    rows = []
    for i, timestamp in enumerate(anchor_time):
        for j, symbol in enumerate(symbols):
            rows.append(
                {
                    "timestamp": pd.Timestamp(
                        int(timestamp),
                        unit="ms",
                        tz="UTC",
                    ),
                    "symbol": symbol,
                    "score": float(validation_prediction["score"][i, j]),
                    "operator_score": float(
                        validation_prediction["operator_score"][i, j]
                    ),
                    "transformer_residual": float(
                        validation_prediction["transformer_residual"][i, j]
                    ),
                    "existing": float(validation_prediction["existing"][i, j]),
                    "target_24h": float(validation_prediction["target"][i, j]),
                    "valid": bool(validation_prediction["target_mask"][i, j]),
                }
            )
    pd.DataFrame(rows).to_parquet(
        run_dir / "validation_predictions.parquet",
        index=False,
    )
    write_json(run_dir / "validation_economics.json", economics)
    write_json(run_dir / "validation_operator_economics.json", operator_economics)
    write_json(run_dir / "training.json", training)
    write_json(
        run_dir / "metadata.json",
        {
            "created_at": utc_now(),
            "program": str(Path(args.program).resolve()),
            "program_sha256": program.sha256,
            "model_sha256": sha256_file(run_dir / "model.pt"),
            "architecture": model.architecture_summary(),
            "validation_economics": economics,
            "validation_operator_economics": operator_economics,
            "holdout_used_for_training_or_selection": False,
            "operator_token_transformer_required": True,
            "residual_scale": float(model.residual_log_scale.exp().detach().cpu()),
        },
    )
    shutil.copy2(args.program, run_dir / "operator_program.json")
    print(
        json.dumps(
            {
                "full": economics,
                "operator_only": operator_economics,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

