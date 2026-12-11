from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fingot.llm_ops import load_program
from fingot.r2_model import R2GraphOperatorTransformer
from fingot.r2_training import R2Dataset
from fingot.utils import load_config, read_json, write_json


def build_model(config: dict, processed: Path, run: Path, device: torch.device):
    stats = read_json(processed / "stats.json")
    tokenizer = read_json(processed / "tokenizer.json")
    program = load_program(run / "operator_program.json")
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
    checkpoint = torch.load(run / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device), model.architecture_summary()


def aggregate(entries: list[dict], key: str) -> list[float]:
    return [float(entry[key]) for entry in entries]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/r2_round9_dynamic.yaml")
    parser.add_argument("--processed", default="artifacts/r2/processed_extended")
    parser.add_argument("--run", default="artifacts/r2/runs/round9_dynamic_v2")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--output", default="artifacts/r2/diagnostics/round9_dynamic_audit.json")
    args = parser.parse_args()
    config = load_config(args.config)
    processed = Path(args.processed)
    run = Path(args.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, architecture = build_model(config, processed, run, device)
    model.eval()
    model.train()
    for module in model.modules():
        if hasattr(module, "dropout") and module.dropout != 0:
            module.dropout = 0.0
    indices = np.load(processed / f"{args.split}_indices.npy")
    dataset = R2Dataset(processed, indices, int(config["data"]["primary_horizon_index"]), False)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    iteration_records = []
    gradient_records = []
    for batch_index, batch in enumerate(loader):
        if batch_index >= args.batches:
            break
        model.iteration_diagnostics.clear()
        model.iteration_gradient_norms.clear()
        output = model(
            batch["local"].to(device),
            batch["state"].to(device),
            batch["graph"].to(device),
            batch["code1"].to(device),
            batch["code2"].to(device),
            batch["residual"].to(device),
            batch["node_mask"].to(device),
        )
        objective = output["mu_scaled"][:, :, 2].square().mean()
        objective.backward()
        iteration_records.extend([dict(batch=batch_index, **entry) for entry in model.iteration_diagnostics])
        gradient_records.extend([dict(batch=batch_index, **entry) for entry in model.iteration_gradient_norms])

    def by_iteration(key: str) -> dict[int, float]:
        result = {}
        for entry in iteration_records:
            result[entry["iteration"]] = float(np.mean([row[key] for row in iteration_records if row["iteration"] == entry["iteration"]]))
        return result

    gradient_summary = {}
    for tensor_name in ("relation", "node_operator", "state_update"):
        rows = [row for row in gradient_records if row["tensor"] == tensor_name]
        gradient_summary[tensor_name] = {
            str(iteration): float(np.mean([row["grad_l2"] for row in rows if row["iteration"] == iteration]))
            for iteration in sorted({row["iteration"] for row in rows})
        }
    relation_first = by_iteration("relation_rms")[0]
    relation_second = by_iteration("relation_rms")[1]
    token_first = by_iteration("relation_token_rms")[0]
    token_second = by_iteration("relation_token_rms")[1]
    payload = {
        "run": args.run,
        "architecture": architecture,
        "batches": min(args.batches, len(loader)),
        "iterations": config["model"].get("dynamic_iterations", 1),
        "mean_iteration_diagnostics": {
            "operator_state_rms": by_iteration("operator_state_rms"),
            "relation_rms": by_iteration("relation_rms"),
            "relation_token_rms": by_iteration("relation_token_rms"),
            "node_operator_rms": by_iteration("node_operator_rms"),
            "hidden_rms": by_iteration("hidden_rms"),
            "state_saturation": by_iteration("state_saturation"),
        },
        "round_output_changes": {
            "relation_rms_change": relation_second - relation_first,
            "relation_output_change_fraction": float(abs(relation_second - relation_first) / max(relation_first, 1e-12)),
            "relation_token_rms_change": token_second - token_first,
        },
        "backward_gradient_l2_by_module_and_round": gradient_summary,
        "state_update_gradient_present": bool(gradient_summary.get("state_update")),
        "records": {"iteration": iteration_records, "gradient": gradient_records},
        "interpretation": "Round 2 recomputes the same LLM relation/node operators using state transformed by round 1 hidden output.",
    }
    write_json(Path(args.output), payload)
    print(json.dumps({key: value for key, value in payload.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
