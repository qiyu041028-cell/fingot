from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fingot.r3_eval import FastEconomicEvaluator
from fingot.r3_model import R3JointOperatorTransformer
from fingot.r3_operators import DiscreteContinuousOperator
from fingot.training_audit import (
    gradient_survey,
    loss_components,
)
from fingot.utils import load_config, read_json, write_json
from fingot.r3_training import R3DailyDataset


def main() -> None:
    config = load_config("configs/r2.yaml")
    stats = read_json("artifacts/r2/processed/stats.json")
    tokenizer = read_json("artifacts/r2/processed/tokenizer.json")
    program = DiscreteContinuousOperator.from_dict(
        read_json("artifacts/r3/llm/operator_round1.json")["program"]
    )
    evaluator = FastEconomicEvaluator(
        Path(config["paths"]["processed_dir"]),
        config,
    )
    dates = evaluator.dates
    train_indices = evaluator.daily[
        (dates >= pd.Timestamp("2024-11-01", tz="UTC"))
        & (dates < pd.Timestamp("2026-04-01", tz="UTC"))
    ]
    dataset = R3DailyDataset(
        Path(config["paths"]["processed_dir"]),
        train_indices,
    )
    raw = torch.utils.data.default_collate(
        [dataset[i] for i in range(min(32, len(dataset)))]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = {key: value.to(device) for key, value in raw.items()}
    output = {}
    for label, path in (
        ("best", "artifacts/audit/r3_training/best_model.pt"),
        ("final", "artifacts/audit/r3_training/final_model.pt"),
    ):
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
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        model = model.to(device)
        model.train()
        output[label] = {}
        for component in (
            "economic_loss",
            "regression_loss",
            "rank_loss",
            "residual_norm",
        ):
            model.zero_grad(set_to_none=True)
            _, components, _ = loss_components(model, batch, config)
            components[component].backward()
            output[label][component] = {
                group: float(values["grad_l2"])
                for group, values in gradient_survey(model).items()
            }
    write_json(
        "artifacts/audit/r3_training/component_gradients_best_final.json",
        output,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

