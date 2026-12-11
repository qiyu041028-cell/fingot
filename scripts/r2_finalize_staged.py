from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from fingot.llm_ops import load_program
from fingot.r2_model import R2GraphOperatorTransformer
from fingot.utils import load_config, read_json, sha256_file, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2.yaml")
    parser.add_argument("--program", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    processed = Path(config["paths"]["processed_dir"])
    run_dir = Path(args.run)
    stats = read_json(processed / "stats.json")
    tokenizer = read_json(processed / "tokenizer.json")
    program = load_program(args.program)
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
        state_width=int(config["model"].get("state_width", 16)),
        dynamic_iterations=int(config["model"].get("dynamic_iterations", 1)),
        predict_funding=bool(config["model"].get("predict_funding", False)),
    )
    checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    economic = read_json(run_dir / "validation_economics.json")
    prior_economic = read_json(run_dir / "validation_prior_economics.json")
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
            "staged_training": True,
        },
    )
    shutil.copy2(args.program, run_dir / "operator_program.json")
    print(run_dir / "metadata.json")


if __name__ == "__main__":
    main()
