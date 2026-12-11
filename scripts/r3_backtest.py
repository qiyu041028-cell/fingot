from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fingot.r3_eval import FastEconomicEvaluator
from fingot.r3_model import R3JointOperatorTransformer
from fingot.r3_operators import DiscreteContinuousOperator
from fingot.r3_training import R3DailyDataset, predict
from fingot.utils import load_config, read_json, sha256_file, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2.yaml")
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", choices=["validation", "holdout"], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    processed = Path(config["paths"]["processed_dir"])
    stats = read_json(processed / "stats.json")
    tokenizer = read_json(processed / "tokenizer.json")
    run_dir = Path(args.run)
    payload = read_json(run_dir / "operator_program.json")
    program = DiscreteContinuousOperator.from_dict(payload["program"])
    evaluator = FastEconomicEvaluator(processed, config)
    all_daily = evaluator.daily
    dates = evaluator.dates
    if args.split == "validation":
        indices = all_daily[
            (dates >= pd.Timestamp("2026-04-01", tz="UTC"))
            & (dates < pd.Timestamp("2026-07-01", tz="UTC"))
        ]
    else:
        indices = all_daily[
            (dates >= pd.Timestamp("2026-07-01", tz="UTC"))
            & (dates < pd.Timestamp("2026-10-01", tz="UTC"))
        ]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = R3DailyDataset(processed, indices)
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
        dropout=0.0,
        residual_gate_init=0.05,
        residual_gate_min=0.02,
        residual_gate_max=0.25,
    )
    device = torch.device(config["project"]["device"] if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    prediction = predict(
        model,
        dataset,
        device,
        int(config["training"].get("r3_batch_size", 32)),
    )
    panel = evaluator.panel(indices)
    full = evaluator.evaluate(prediction["score"], panel)
    operator = evaluator.evaluate(prediction["operator_score"], panel)
    residual = evaluator.evaluate(prediction["transformer_residual"], panel)
    np.savez_compressed(output / f"{args.split}_predictions.npz", **prediction)
    rows = []
    for i, timestamp in enumerate(panel.dates):
        for j, symbol in enumerate(stats["symbols"]):
            rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "score": float(prediction["score"][i, j]),
                    "operator_score": float(prediction["operator_score"][i, j]),
                    "transformer_residual": float(
                        prediction["transformer_residual"][i, j]
                    ),
                    "target_24h": float(prediction["target"][i, j]),
                    "valid": bool(prediction["target_mask"][i, j]),
                }
            )
    pd.DataFrame(rows).to_parquet(output / f"{args.split}_predictions.parquet", index=False)
    write_json(
        output / f"{args.split}_metrics.json",
        {
            "created_at": utc_now(),
            "split": args.split,
            "run": str(run_dir),
            "model_sha256": sha256_file(run_dir / "model.pt"),
            "full": full,
            "operator_only": operator,
            "transformer_residual_only": residual,
            "residual_scale": float(model.residual_log_scale.exp().detach().cpu()),
            "operator_token_transformer_used": True,
        },
    )
    print(json.dumps({"full": full, "operator_only": operator}, indent=2), flush=True)


if __name__ == "__main__":
    main()

