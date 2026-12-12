from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fingot.r2_data import (
    ENTRY_OFFSET,
    EDGE_FEATURES,
    LOCAL_FEATURES,
    STATE_FEATURES,
    build_anchor_features,
    build_graphs,
    build_local_features,
    build_targets,
    load_panel,
    make_split_indices,
)
from fingot.tokenizer import ResidualBehaviorTokenizer
from fingot.utils import load_config, seed_everything, utc_now, write_json


def _accumulate(arrays: list[np.ndarray], accumulator: dict[str, np.ndarray]) -> None:
    for value in arrays:
        flat = value.reshape(-1, value.shape[-1]).astype(np.float64)
        finite = np.isfinite(flat).all(axis=1)
        flat = flat[finite]
        if not len(flat):
            continue
        accumulator["count"] += len(flat)
        accumulator["sum"] += flat.sum(axis=0)
        accumulator["sum_sq"] += (flat * flat).sum(axis=0)


def _finish(accumulator: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    count = max(int(accumulator["count"]), 1)
    mean = accumulator["sum"] / count
    variance = np.maximum(accumulator["sum_sq"] / count - mean * mean, 1e-12)
    return mean.astype(np.float32), np.sqrt(variance).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v16_r2.yaml")
    parser.add_argument("--source-root")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.source_root:
        config["source"]["root"] = args.source_root
    seed_everything(int(config["project"]["seed"]))
    processed = Path(config["paths"]["processed_dir"])
    processed.mkdir(parents=True, exist_ok=True)
    print("loading 50-asset panel", flush=True)
    panel = load_panel(config)
    timestamps = panel["timestamps"]
    symbols = panel["symbols"]
    np.save(processed / "timestamps.npy", timestamps)
    np.save(processed / "bars.npy", panel["bars"])
    np.save(processed / "present.npy", panel["present"])
    np.save(processed / "marks.npy", panel["marks"])
    np.save(processed / "funding_cumulative.npy", panel["funding_cumulative"])
    np.save(processed / "funding_last.npy", panel["funding_last"])
    write_json(
        processed / "data_audit.json",
        {**panel["audit"], "state_features": STATE_FEATURES, "edge_features": EDGE_FEATURES, "local_features": LOCAL_FEATURES},
    )

    print("building short context", flush=True)
    local = build_local_features(panel)
    context_bars = int(config["data"]["context_bars"])
    warmup_bars = int(config["data"]["warmup_days"]) * 288
    stride = int(config["data"]["anchor_stride_bars"])
    anchor_index = np.arange(warmup_bars + context_bars - 1, len(timestamps), stride, dtype=np.int64)
    np.save(processed / "anchor_bar.npy", anchor_index)
    context_offsets = np.arange(-context_bars + 1, 1, dtype=np.int64)
    context_index = anchor_index[:, None] + context_offsets[None, :]
    context_ready = panel["present"][anchor_index] & np.all(panel["present"][context_index], axis=1)
    local_seq = np.lib.format.open_memmap(
        processed / "local_seq.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(anchor_index), len(symbols), context_bars, len(LOCAL_FEATURES)),
    )
    chunk = 512
    for start in range(0, len(anchor_index), chunk):
        stop = min(start + chunk, len(anchor_index))
        windows = anchor_index[start:stop, None] + context_offsets[None, :]
        local_seq[start:stop] = local[windows].transpose(0, 2, 1, 3).astype(np.float16)
    local_seq.flush()

    print("building multi-scale state", flush=True)
    state, funding_7d, liquidity_5d, anchor_time_ms = build_anchor_features(
        panel,
        config,
        anchor_index,
    )
    np.save(processed / "state_raw.npy", state)
    np.save(processed / "funding_7d.npy", funding_7d)
    np.save(processed / "liquidity_5d.npy", liquidity_5d)
    np.save(processed / "anchor_time.npy", anchor_time_ms)

    print("building multi-horizon labels", flush=True)
    targets, target_masks = build_targets(
        panel,
        anchor_index,
        list(config["data"]["horizons_hours"]),
    )
    np.save(processed / "targets.npy", targets)
    np.save(processed / "target_masks.npy", target_masks)
    # Model visibility and decision-time tradability are causal. Future-entry /
    # future-exit availability is only a supervised label mask.
    causal_node_mask = context_ready
    causal_trade_mask = panel["present"][anchor_index]
    np.save(processed / "causal_node_mask.npy", causal_node_mask)
    np.save(processed / "causal_trade_mask.npy", causal_trade_mask)
    node_mask = np.broadcast_to(
        causal_node_mask[:, :, None], target_masks.shape
    ).copy()
    np.save(processed / "node_mask.npy", node_mask)

    print("building dynamic graphs", flush=True)
    build_graphs(
        panel,
        anchor_index,
        state,
        processed / "graph_raw.npy",
        int(config["data"]["graph_hours"]),
    )

    splits = make_split_indices(anchor_time_ms, config)
    split_payload = {}
    for name, split in splits.items():
        np.save(processed / f"{name}_indices.npy", split.indices)
        split_payload[name] = {
            "indices": int(len(split.indices)),
            "start": split.start,
            "end": split.end,
            "first_anchor": pd.Timestamp(int(anchor_time_ms[split.indices[0]]), unit="ms", tz="UTC").isoformat(),
            "last_anchor": pd.Timestamp(int(anchor_time_ms[split.indices[-1]]), unit="ms", tz="UTC").isoformat(),
        }
        print(name, split_payload[name], flush=True)

    # Fit all frozen transforms on the initial prediction training window.
    from r10_rolling_walkforward import select_splits
    train_indices, _ = select_splits(
        processed, int(pd.Timestamp("2026-06-30 23:55", tz="UTC").timestamp()*1000),
        365, 60, max(config["data"]["horizons_hours"]), 12,
    )
    np.save(processed / "fit_indices.npy", train_indices)
    entry = anchor_index + ENTRY_OFFSET
    valid = entry + 288 < len(timestamps)
    pretrade = np.full_like(targets[:, :, 2], np.nan)
    opens = panel["bars"][:, :, 0].astype(float)
    pretrade[valid] = opens[entry[valid] + 287] / opens[entry[valid]] - 1
    np.save(processed / "pretrade_returns.npy", pretrade)
    train_nodes = context_ready[train_indices]
    state_acc = {"count": 0, "sum": np.zeros(len(STATE_FEATURES)), "sum_sq": np.zeros(len(STATE_FEATURES))}
    _accumulate([state[train_indices][train_nodes]], state_acc)
    state_mean, state_scale = _finish(state_acc)

    local_acc = {
        "count": 0,
        "sum": np.zeros(len(LOCAL_FEATURES)),
        "sum_sq": np.zeros(len(LOCAL_FEATURES)),
    }
    graph_acc = {
        "count": 0,
        "sum": np.zeros(len(EDGE_FEATURES)),
        "sum_sq": np.zeros(len(EDGE_FEATURES)),
    }
    for start in range(0, len(train_indices), 128):
        ids = train_indices[start : start + 128]
        valid_nodes = context_ready[ids]
        _accumulate([local_seq[ids][valid_nodes]], local_acc)
        graph = np.load(processed / "graph_raw.npy", mmap_mode="r")[ids].astype(np.float64)
        valid_edges = valid_nodes[:, :, None] & valid_nodes[:, None, :]
        if valid_edges.any():
            selected = graph[valid_edges]
            _accumulate([selected[:, None, :]], graph_acc)
    local_mean, local_scale = _finish(local_acc)
    edge_mean, edge_scale = _finish(graph_acc)

    train_state = state[train_indices][train_nodes]
    train_state = train_state[np.isfinite(train_state).all(axis=1)]
    tokenizer_config = config["data"]["tokenizer"]
    tokenizer = ResidualBehaviorTokenizer(
        int(tokenizer_config["codebook_1"]),
        int(tokenizer_config["codebook_2"]),
        int(config["project"]["seed"]),
        int(tokenizer_config["batch_size"]),
    ).fit((train_state - state_mean) / state_scale)
    print("fitting RVQ", tokenizer.diagnostics(tokenizer.transform((train_state - state_mean) / state_scale)), flush=True)

    normalized_state = np.nan_to_num(
        (state - state_mean) / state_scale,
        nan=0.0,
        posinf=8.0,
        neginf=-8.0,
    ).clip(-8.0, 8.0)
    tokenized = tokenizer.transform(normalized_state)
    np.save(processed / "code1.npy", tokenized.code1)
    np.save(processed / "code2.npy", tokenized.code2)
    np.save(processed / "residual.npy", tokenized.residual.astype(np.float32))

    primary = int(config["data"]["primary_horizon_index"])
    train_target = targets[train_indices][train_nodes]
    train_target = train_target[np.isfinite(train_target).all(axis=1)]
    target_scale = np.maximum(train_target.std(axis=0), 1e-6)
    stats = {
        "created_at": utc_now(),
        "symbols": symbols,
        "anchors_all_hours": int(len(anchor_index)),
        "entry_offset": ENTRY_OFFSET,
        "train_anchors": int(len(train_indices)),
        "validation_anchors": int(len(splits["validation"].indices)),
        "holdout_anchors": int(len(splits["holdout"].indices)),
        "state_features": STATE_FEATURES,
        "edge_features": EDGE_FEATURES,
        "local_features": LOCAL_FEATURES,
        "state_mean": state_mean.tolist(),
        "state_scale": state_scale.tolist(),
        "local_mean": local_mean.tolist(),
        "local_scale": local_scale.tolist(),
        "edge_mean": edge_mean.tolist(),
        "edge_scale": edge_scale.tolist(),
        "target_scale": target_scale.tolist(),
        "primary_horizon_index": primary,
        "primary_horizon_hours": int(config["data"]["horizons_hours"][primary]),
        "split_summary": split_payload,
        "tokenizer": tokenizer.diagnostics(tokenized),
        "training_sample_relation": "hourly anchors subsampled every 2h; daily evaluation anchors at 23:55 UTC",
        "missing_price_policy": "missing bars remain masked; no synthetic prices",
    }
    write_json(processed / "stats.json", stats)
    write_json(processed / "tokenizer.json", {**tokenizer.to_dict(), "fit_split": "train_only"})
    print("prepared", processed, flush=True)


if __name__ == "__main__":
    main()

