from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from fingot.r3_eval import FastEconomicEvaluator
from fingot.r3_model import R3JointOperatorTransformer
from fingot.r3_operators import DiscreteContinuousOperator
from fingot.r3_training import R3DailyDataset, predict
from fingot.training_audit import (
    operator_diagnostics,
    transformer_influence,
)
from fingot.utils import load_config, read_json, write_json


def main() -> None:
    config = load_config("configs/r2.yaml")
    processed = Path(config["paths"]["processed_dir"])
    stats = read_json(processed / "stats.json")
    tokenizer = read_json(processed / "tokenizer.json")
    program = DiscreteContinuousOperator.from_dict(
        read_json("artifacts/r3/llm/operator_round1.json")["program"]
    )
    evaluator = FastEconomicEvaluator(processed, config)
    dates = evaluator.dates
    validation_indices = evaluator.daily[
        (dates >= pd.Timestamp("2026-04-01", tz="UTC"))
        & (dates < pd.Timestamp("2026-07-01", tz="UTC"))
    ]
    dataset = R3DailyDataset(processed, validation_indices)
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        "artifacts/r3/runs/round1/model.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    prediction = predict(model, dataset, device, 32)
    write_json(
        "artifacts/audit/r3_training/saved_model_diagnostics.json",
        {
            "checkpoint_epoch": checkpoint["best_epoch"],
            "transformer_influence": transformer_influence(prediction),
            "operator_diagnostics": operator_diagnostics(
                model,
                dataset,
                device,
            ),
        },
    )
    print("saved-model audit complete")


if __name__ == "__main__":
    main()

