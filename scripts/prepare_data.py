from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fingot.data import build_market_panel, parse_splits, save_data_audit, split_indices
from fingot.features import EDGE_FEATURES, NODE_FEATURES, build_node_features, create_split
from fingot.tokenizer import ResidualBehaviorTokenizer
from fingot.utils import PROJECT_ROOT, load_config, seed_everything, to_local_path, utc_now, write_json


def _normalize_split(train_values: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = train_values.reshape(-1, train_values.shape[-1]).astype(np.float64)
    mean = flat.mean(axis=0)
    scale = np.maximum(flat.std(axis=0), 1e-6)
    normalized = ((values - mean) / scale).astype(np.float32)
    normalized = np.clip(normalized, -8.0, 8.0)
    return normalized, mean.astype(np.float32), scale.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(config["project"]["seed"])
    source = to_local_path(config["source"]["root"])
    symbols = list(config["source"]["symbols"])

    timestamps, symbol_array, panel, funding_bp, audit = build_market_panel(
        source,
        config["source"]["price_dir"],
        config["source"]["risk_dir"],
        symbols,
    )
    audit["built_at"] = utc_now()
    audit["source_root"] = str(source)
    save_data_audit(PROJECT_ROOT / "docs" / "DATA_AUDIT.json", audit, config)

    feature_payload = build_node_features(panel, funding_bp)
    splits = parse_splits(config)
    prepared = {}
    for name, split in splits.items():
        indices = split_indices(
            timestamps,
            split,
            int(config["data"]["context_bars"]),
            int(config["data"]["horizon_bars"]),
            int(config["data"]["anchor_bars"]),
        )
        prepared[name] = create_split(
            feature_payload["features"],
            feature_payload["returns"],
            feature_payload["residual_returns"],
            feature_payload["open"],
            timestamps,
            indices,
            int(config["data"]["context_bars"]),
            int(config["data"]["horizon_bars"]),
        )
        print(
            name,
            "anchors",
            len(indices),
            "first",
            timestamps[indices[0]],
            "last",
            timestamps[indices[-1]],
            flush=True,
        )

    train = prepared["train"]
    _, node_mean, node_scale = _normalize_split(train.x_seq, train.x_seq)
    _, edge_mean, edge_scale = _normalize_split(train.graph, train.graph)
    graph_raw = {name: item.graph.copy() for name, item in prepared.items()}
    for name in prepared:
        item = prepared[name]
        item.x_seq[:] = np.clip(
            (item.x_seq - node_mean[None, None, None, :]) / node_scale[None, None, None, :],
            -8.0,
            8.0,
        )
        item.graph[:] = np.clip(
            (item.graph - edge_mean[None, None, None, :]) / edge_scale[None, None, None, :],
            -8.0,
            8.0,
        )

    tokenizer_config = config["data"]["tokenizer"]
    tokenizer = ResidualBehaviorTokenizer(
        codebook_1=int(tokenizer_config["codebook_1"]),
        codebook_2=int(tokenizer_config["codebook_2"]),
        seed=int(config["project"]["seed"]),
        batch_size=int(tokenizer_config["batch_size"]),
    ).fit(prepared["train"].state_features)
    diagnostics = {}
    out = Path(config["paths"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, item in prepared.items():
        tokenized = tokenizer.transform(item.state_features)
        diagnostics[name] = tokenizer.diagnostics(tokenized)
        np.savez_compressed(
            out / f"{name}.npz",
            x_seq=item.x_seq,
            graph=item.graph,
            graph_raw=graph_raw[name],
            y=item.y,
            timestamps=item.timestamps,
            anchor_index=item.anchor_index,
            entry_index=item.entry_index,
            exit_index=item.exit_index,
            state_features=item.state_features,
            code1=tokenized.code1,
            code2=tokenized.code2,
            residual=tokenized.residual,
            node_mean=node_mean,
            node_scale=node_scale,
            edge_mean=edge_mean,
            edge_scale=edge_scale,
        )

    np.savez_compressed(
        out / "panel.npz",
        timestamps=timestamps,
        symbols=np.asarray(symbol_array, dtype="U"),
        bars=panel,
        funding_bp=funding_bp,
    )
    write_json(
        out / "tokenizer.json",
        {**tokenizer.to_dict(), "diagnostics": diagnostics, "fit_split": "train_only"},
    )
    target_bp = train.y * 1e4
    stats = {
        "symbols": symbols,
        "train_anchors": int(len(train.y)),
        "validation_anchors": int(len(prepared["validation"].y)),
        "test_anchors_not_used_for_design": int(len(prepared["test"].y)),
        "node_features": dict(
            zip(NODE_FEATURES, [float(x) for x in node_mean])
        ),
        "node_scale": dict(
            zip(NODE_FEATURES, [float(x) for x in node_scale])
        ),
        "edge_features": dict(
            zip(EDGE_FEATURES, [float(x) for x in edge_mean])
        ),
        "edge_scale": dict(
            zip(EDGE_FEATURES, [float(x) for x in edge_scale])
        ),
        "target_mean_bp": float(target_bp.mean()),
        "target_std_bp": float(target_bp.std()),
        "target_q05_bp": float(np.quantile(target_bp, 0.05)),
        "target_q95_bp": float(np.quantile(target_bp, 0.95)),
        "tokenizer": diagnostics["train"],
        "horizon_hours": int(config["data"]["horizon_bars"]) * int(config["data"]["bar_minutes"]) / 60,
        "clock": "decision at completed 5m close; entry next 5m open; exit 48 opens later",
    }
    write_json(out / "train_stats.json", stats)
    print("prepared", out, flush=True)


if __name__ == "__main__":
    main()

