from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from fingot.llm_ops import load_program
from fingot.model import FinancialGraphOperatorTransformer
from fingot.training import (
    load_split,
    predict,
    prediction_frame,
    train_model,
    validation_feedback,
)
from fingot.utils import load_config, read_json, sha256_file, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--program", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = int(args.epochs)
    processed = Path(config["paths"]["processed_dir"])
    tokenizer = read_json(processed / "tokenizer.json")
    stats = read_json(processed / "train_stats.json")
    train = load_split(processed / "train.npz")
    validation = load_split(processed / "validation.npz")
    program = load_program(args.program)
    model = FinancialGraphOperatorTransformer(
        node_dim=train.x_seq.shape[-1],
        edge_dim=train.graph.shape[-1],
        residual_dim=train.residual.shape[-1],
        codebook_1=int(tokenizer["codebook_1"]),
        codebook_2=int(tokenizer["codebook_2"]),
        program=program,
        hidden_dim=int(config["model"]["hidden_dim"]),
        temporal_layers=int(config["model"]["temporal_layers"]),
        global_layers=int(config["model"]["global_layers"]),
        heads=int(config["model"]["attention_heads"]),
        dropout=float(config["model"]["dropout"]),
        operator_dim=int(config["model"]["operator_dim"]),
        target_scale=float(config["model"]["target_scale"]),
    )
    run_dir = Path(config["paths"]["runs_dir"]) / args.run_name
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    model, training = train_model(train, validation, model, config, run_dir)
    device = torch.device(training["device"])
    prediction = predict(model, validation, int(config["training"]["batch_size"]), device)
    frame = prediction_frame(validation, prediction, stats["symbols"])
    frame.to_parquet(run_dir / "validation_predictions.parquet", index=False)
    feedback = validation_feedback(prediction)
    write_json(run_dir / "validation_feedback.json", feedback)
    write_json(run_dir / "training.json", training)
    write_json(
        run_dir / "metadata.json",
        {
            "created_at": utc_now(),
            "program": str(Path(args.program).resolve()),
            "program_sha256": program.sha256,
            "model_sha256": sha256_file(run_dir / "model.pt"),
            "architecture": model.architecture_summary(),
            "validation_feedback": feedback,
            "test_labels_accessed": False,
        },
    )
    shutil.copy2(args.program, run_dir / "operator_program.json")
    print(feedback, flush=True)


if __name__ == "__main__":
    main()

